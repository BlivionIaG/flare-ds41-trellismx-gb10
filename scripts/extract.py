#!/usr/bin/env python3
"""Lossless bit-exact extractor from LIL DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE (gb202)
to a standalone carrier_clean + trellismx_tp2 HF-format checkpoint for SM121 GB10 TP=2 export.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from b12x._lib.quant.csf_blocks import BlockStorageLayout, _align16
from b12x.moe._shared.p8.rates import (
    COMPANDER_SCALE_BY_ALPHABET,
    PAIR_MIX_INCREMENT,
    PAIR_MIX_MULTIPLIER,
    PER_EXPERT_SCHEMA_V2,
    RATE_CODE,
    RATE_TILE_U32,
)
from b12x.moe.fused_moe.trellismx_p8 import packed_boundary_views
from b12x.sequence import engram as b12x_engram
from hyperflare_recipes.components.embedding_partition import EmbeddingHeadPartition
from transformers import PreTrainedTokenizerFast

core_pb2 = None
CORE_DIR = Path(".")
BASE_DIR = Path(".")
OUT_DIR = Path(".")


def load_core_pb2(flare_src: Path):
    proto_dir = flare_src / "helios" / "proto"
    if not (proto_dir / "core.proto").is_file():
        raise FileNotFoundError(f"core.proto not found under {proto_dir}")
    tmp = tempfile.mkdtemp(prefix="flare-proto-")
    subprocess.run(
        ["protoc", f"-I{proto_dir}", f"--python_out={tmp}", "runtime_core.proto", "core.proto"],
        check=True,
    )
    sys.path.insert(0, tmp)
    return importlib.import_module("core_pb2"), tmp
KV_SOURCES = {2, 8, 14, 20}
IDX_SOURCES = {2, 8, 14, 20, 24, 28, 32, 36}
ENGRAM_LAYERS = {1, 14}
RATE_NAMES = ("k2", "p25", "k3", "k4")
EXPECTED_STRIDES = (4423680, 5529600, 6635520, 8847360)
EXPECTED_GLOBAL_TOTALS = [9328, 3012, 2170, 850]

_HEADER_CACHE: dict[str, int] = {}


def sf_data_base(rel_path: str) -> int:
    if rel_path not in _HEADER_CACHE:
        with open(CORE_DIR / rel_path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
        _HEADER_CACHE[rel_path] = 8 + n
    return _HEADER_CACHE[rel_path]


def read_slice(rel_path: str, offset: int, nbytes: int) -> bytes:
    base = sf_data_base(rel_path)
    with open(CORE_DIR / rel_path, "rb") as f:
        f.seek(base + offset)
        data = f.read(nbytes)
    if len(data) != nbytes:
        raise RuntimeError(f"Short read on {rel_path}:{offset}+{nbytes}: got {len(data)}")
    return data


def unswizzle_mxfp8_scales(raw: bytes, m: int, k: int, num_groups: int = 1) -> torch.Tensor:
    sf_k = k // 32
    m_tiles = (m + 127) // 128
    k_tiles = (sf_k + 3) // 4
    t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(num_groups, m_tiles, k_tiles, 32, 4, 4)
    return (
        t.permute(0, 1, 4, 3, 2, 5)
        .reshape(num_groups, m_tiles * 128, k_tiles * 4)[:, :m, :sf_k]
        .reshape(num_groups * m, sf_k)
        .contiguous()
        .view(torch.float8_e8m0fnu)
    )


def unpack_csf_block_payload(
    raw_bytes: bytes, *, experts: int, rows: int, columns: int, group_rows: int | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sec_rows = rows if group_rows is None else group_rows
    sections = rows // sec_rows
    num_sec_experts = experts * sections
    cg = columns // 4
    rg_count = sec_rows // 128
    groups = rg_count * cg
    pages = (groups + 31) // 32
    total_rows = experts * rows
    packed_cols = (columns + 7) // 8
    layout = BlockStorageLayout(sec_rows, columns, num_sec_experts, "mxfp4", group_records=True)
    buf = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
    values_offset = int(buf[:8].view(torch.int64).item())
    n_exc = (values_offset - layout.source_records) // 2
    row_base = buf[layout.bases : layout.bases + total_rows].clone()

    packed_codes = buf[layout.codes : layout.codes + layout.experts * layout.code_bytes]
    pc = packed_codes.view(num_sec_experts, rg_count, cg, 64)
    nib_grp = torch.stack((pc & 0x0F, pc >> 4), dim=-1).reshape(num_sec_experts, rg_count, cg, 128)
    nibbles = nib_grp.permute(0, 1, 3, 2).contiguous()
    if cg % 2 != 0:
        nibbles = torch.cat([nibbles, torch.zeros((num_sec_experts, rg_count, 128, 1), dtype=torch.uint8)], dim=-1)
    nib_pairs = nibbles.reshape(total_rows, packed_cols, 2)
    bitplane = (nib_pairs[..., 0] | (nib_pairs[..., 1] << 4)).contiguous()

    page_bases = (
        buf[layout.page_bases : layout.page_bases + num_sec_experts * pages * 4]
        .view(torch.uint32)
        .to(torch.int64)
        .reshape(num_sec_experts, pages)
    )
    offsets_u16 = (
        buf[layout.offsets : layout.offsets + num_sec_experts * (groups + pages) * 2]
        .view(torch.uint16)
        .to(torch.int64)
        .reshape(num_sec_experts, groups + pages)
    )
    g_ids = torch.arange(groups, dtype=torch.int64)
    g_pages = g_ids // 32
    g_src = g_ids + g_pages
    starts = page_bases[:, g_pages] + offsets_u16[:, g_src]
    ends = page_bases[:, g_pages] + offsets_u16[:, g_src + 1]
    counts = (ends - starts).reshape(-1)
    assert int(counts.sum().item()) == n_exc, f"sum(counts)={counts.sum().item()} != n_exc={n_exc}"

    if n_exc > 0:
        pos_sorted = buf[layout.source_records : layout.source_records + 2 * n_exc].view(torch.uint16).to(torch.int64)
        val_sorted = buf[values_offset : values_offset + n_exc].clone()
        grp_flat = torch.repeat_interleave(torch.arange(num_sec_experts * groups, dtype=torch.int64), counts)
        src_expert = grp_flat // groups
        grp = grp_flat % groups
        rg = grp // cg
        cg_idx = grp % cg
        e = src_expert // sections
        sec = src_expert % sections
        r_in_rg = pos_sorted // 4
        c_in_cg = pos_sorted % 4
        r_in_e = sec * sec_rows + rg * 128 + r_in_rg
        col = cg_idx * 4 + c_in_cg
        exc_index = (e * rows + r_in_e) * columns + col
        order = torch.argsort(exc_index)
        exc_index = exc_index[order].to(torch.uint32)
        exceptions = val_sorted[order]
    else:
        exc_index = torch.empty((0,), dtype=torch.uint32)
        exceptions = torch.empty((0,), dtype=torch.uint8)
    return row_base, bitplane, exceptions, exc_index


def parse_ranks():
    with open(CORE_DIR / "model.safetensors", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        f.seek(8 + n + h["flare.manifest"]["data_offsets"][0])
        pc = core_pb2.ProtectedCore()
        pc.ParseFromString(f.read(h["flare.manifest"]["data_offsets"][1] - h["flare.manifest"]["data_offsets"][0]))
        f.seek(8 + n + h["flare.locations"]["data_offsets"][0])
        ls = core_pb2.LocationSet()
        ls.ParseFromString(f.read(h["flare.locations"]["data_offsets"][1] - h["flare.locations"]["data_offsets"][0]))
    pid_to_file = {loc.payload_id: loc.file for loc in ls.locations}

    parsed = {}
    for r_env in pc.ranks:
        rb = core_pb2.RankBody()
        rb.ParseFromString(r_env.body)
        if rb.deployment_id != "gb202-tp2":
            continue
        stream = []
        for alloc in ("device-115", "device-116", "device-117"):
            inits = sorted([i for i in rb.initializers if i.allocation == alloc], key=lambda x: x.destination_offset)
            for i in inits:
                stream.append((i.source.slice.nbytes, pid_to_file[i.source.slice.payload_id], i.source.slice.offset))
        pos = 0

        def take(expected_nb, label):
            nonlocal pos
            item = stream[pos]
            if expected_nb is not None and item[0] != expected_nb:
                raise AssertionError(f"rank={rb.rank} {label} at {pos}: expected {expected_nb}, got {item}")
            pos += 1
            return item

        g = {
            "embed": take(1323827200, "embed"),
            "norm": take(10240, "norm"),
            "head": take(661913600, "head"),
        }
        layers = []
        for L in range(40):
            d = {}
            d["qkv_a.w"] = take(9175040, f"L{L}.qkv_a.w")
            d["qkv_a.s"] = take(286720, f"L{L}.qkv_a.s")
            d["wq_b.w"] = take(20971520, f"L{L}.wq_b.w")
            d["wq_b.s"] = take(655360, f"L{L}.wq_b.s")
            d["wo_a.w"] = take(16777216, f"L{L}.wo_a.w")
            d["wo_b.w"] = take(20971520, f"L{L}.wo_b.w")
            d["wo_a.s"] = take(524288, f"L{L}.wo_a.s")
            d["wo_a.w_rep"] = take(16777216, f"L{L}.wo_a.w_rep")
            d["wo_b.s"] = take(655360, f"L{L}.wo_b.s")
            d["q_norm"] = take(2560, f"L{L}.q_norm")
            d["kv_norm"] = take(1024, f"L{L}.kv_norm")
            d["attn_sink"] = take(128, f"L{L}.attn_sink")
            if L in KV_SOURCES:
                d["comp.wkv"] = take(5242880, f"L{L}.comp.wkv")
                d["comp.norm"] = take(2048, f"L{L}.comp.norm")
                if L != 20:
                    d["comp.wgate"] = take(5242880, f"L{L}.comp.wgate")
                d["idx.wk_knorm"] = take(131328, f"L{L}.idx.wk_knorm")
            if L in IDX_SOURCES:
                d["idx.wq_b.w"] = take(5242880, f"L{L}.idx.wq_b.w")
                d["idx.wq_b.s"] = take(163840, f"L{L}.idx.wq_b.s")
                d["idx.wproj"] = take(327680, f"L{L}.idx.wproj")
            d["p8.b1"] = take(16897, f"L{L}.p8.b1")
            d["p8.b2"] = take(2683136, f"L{L}.p8.b2")
            c13 = take(None, f"L{L}.p8.w13_csf")
            if c13[0] > 28_000_000:
                d["p8.csf_coalesced"] = c13
            else:
                d["p8.w13_csf"] = c13
                d["p8.w2_csf"] = take(None, f"L{L}.p8.w2_csf")
            d["p8.b3"] = take(2700033, f"L{L}.p8.b3")
            d["p8.b4"] = take(54272, f"L{L}.p8.b4")
            for j in range(4):
                take(1536, f"L{L}.p8.c{j}")
            d["sh.w2.w"] = take(5898240, f"L{L}.sh.w2.w")
            d["sh.w2.s"] = take(184320, f"L{L}.sh.w2.s")
            d["sh.w13.w"] = take(11796480, f"L{L}.sh.w13.w")
            d["sh.w13.s"] = take(368640, f"L{L}.sh.w13.s")
            d["gate.w"] = take(3932160, f"L{L}.gate.w")
            d["gate.b"] = take(1536, f"L{L}.gate.b")
            d["gate.b_vl"] = take(1536, f"L{L}.gate.b_vl")
            d["hc_attn_fn"] = take(1966080, f"L{L}.hc_attn_fn")
            d["hc_attn_base"] = take(96, f"L{L}.hc_attn_base")
            d["hc_attn_scale"] = take(12, f"L{L}.hc_attn_scale")
            d["hc_ffn_fn"] = take(1966080, f"L{L}.hc_ffn_fn")
            d["hc_ffn_base"] = take(96, f"L{L}.hc_ffn_base")
            d["hc_ffn_scale"] = take(12, f"L{L}.hc_ffn_scale")
            d["norms"] = take(20480, f"L{L}.norms")
            if L in ENGRAM_LAYERS:
                d["engram.qk"] = take(81920, f"L{L}.engram.qk")
                d["engram.wkv_r.w"] = take(78643200, f"L{L}.engram.wkv_r.w")
                d["engram.wkv_r.s"] = take(2457600, f"L{L}.engram.wkv_r.s")
                d["engram.wkv_full.w"] = take(157286400, f"L{L}.engram.wkv_full.w")
                d["engram.wkv_full.s"] = take(4915200, f"L{L}.engram.wkv_full.s")
            layers.append(d)

        # Strided initializers (160 = 40 layers x 4 rates)
        assert len(rb.strided_initializers) == 160
        strided = []
        totals = [0, 0, 0, 0]
        for L in range(40):
            layer_si = []
            for r_idx in range(4):
                si = rb.strided_initializers[L * 4 + r_idx]
                assert si.record_stride == EXPECTED_STRIDES[r_idx]
                totals[r_idx] += si.record_count
                layer_si.append(
                    (
                        RATE_NAMES[r_idx],
                        si.record_count,
                        si.record_stride,
                        pid_to_file[si.source.slice.payload_id],
                        si.source.slice.offset,
                        si.source.slice.nbytes,
                    )
                )
            strided.append(layer_si)
        assert totals == EXPECTED_GLOBAL_TOTALS, f"Rank {rb.rank} totals {totals} != {EXPECTED_GLOBAL_TOTALS}"
        parsed[rb.rank] = {"global": g, "layers": layers, "strided": strided}
    return parsed


def t_fp8(item, shape):
    return torch.frombuffer(bytearray(read_slice(item[1], item[2], item[0])), dtype=torch.uint8).view(torch.float8_e4m3fn).reshape(shape).contiguous()


def t_bf16(item, shape):
    return torch.frombuffer(bytearray(read_slice(item[1], item[2], item[0])), dtype=torch.bfloat16).reshape(shape).contiguous()


def t_f32(item, shape):
    return torch.frombuffer(bytearray(read_slice(item[1], item[2], item[0])), dtype=torch.float32).reshape(shape).contiguous()


def extract_trellis_sidecar(rank: int, L: int, layer_d: dict, layer_si: list, out_dir: Path) -> Path:
    out_path = out_dir / f"layer-{L:03d}-rank-{rank}.safetensors"
    if out_path.is_file() and out_path.stat().st_size > 1_000_000_000:
        return out_path

    # 1. b1: expert_rate_i32 + bases
    b1 = read_slice(layer_d["p8.b1"][1], layer_d["p8.b1"][2], 16897)
    expert_rate_i32 = torch.frombuffer(bytearray(b1[:1536]), dtype=torch.int32).clone()
    expert_rate_u8 = expert_rate_i32.to(torch.uint8)
    w2_base_expected = torch.frombuffer(bytearray(b1[7680:10752]), dtype=torch.int64).clone()

    # Build ascending expert_slot_u16 per rate code and verify against w2_base_expected!
    counts_by_code = [0, 0, 0, 0]
    slots = torch.empty((384,), dtype=torch.int16)
    for e in range(384):
        c = int(expert_rate_u8[e].item())
        slots[e] = counts_by_code[c]
        counts_by_code[c] += 1

    # Verify counts match strided_initializers!
    si_counts = [x[1] for x in layer_si]
    assert counts_by_code == si_counts, f"L{L} r{rank}: b1 counts {counts_by_code} != si counts {si_counts}"

    # Verify w2_base matches pack_per_expert_streams_cpu order!
    w2_bank_start = 0
    for code, rname in enumerate(RATE_NAMES):
        cnt = counts_by_code[code]
        w2_exp_words = 72 * 320 * RATE_TILE_U32[rname]
        for e in range(384):
            if int(expert_rate_u8[e].item()) == code:
                got = w2_bank_start + int(slots[e].item()) * w2_exp_words
                assert got == int(w2_base_expected[e].item()), f"L{L} r{rank} e{e}: base {got} != {w2_base_expected[e].item()}"
        w2_bank_start += cnt * w2_exp_words

    # 2. b2: boundary scales (gate_up_suh, intermediate_scales, down_svh, signs)
    b2 = read_slice(layer_d["p8.b2"][1], layer_d["p8.b2"][2], 2683136)
    packed = torch.frombuffer(bytearray(b2[:2681600]), dtype=torch.float16)
    suh, inter, svh, signs = packed_boundary_views(packed, experts=384, hidden=5120, intermediate=1152)
    assert bool(torch.all(signs == 1.0)), f"L{L} r{rank}: non-unit signs!"

    # 3. w13_csf and w2_csf
    if "p8.csf_coalesced" in layer_d:
        item = layer_d["p8.csf_coalesced"]
        raw_both = read_slice(item[1], item[2], item[0])
        l13 = BlockStorageLayout(1152, 160, 768, "mxfp4", group_records=True)
        voff13 = struct.unpack_from("<q", raw_both, 0)[0]
        n_exc13 = (voff13 - l13.source_records) // 2
        w13_len = _align16(l13.source_records + 3 * n_exc13)
        w13_csf_raw = raw_both[:w13_len]
        w2_csf_raw = raw_both[w13_len:]
    else:
        c13 = layer_d["p8.w13_csf"]
        c2 = layer_d["p8.w2_csf"]
        w13_csf_raw = read_slice(c13[1], c13[2], c13[0])
        w2_csf_raw = read_slice(c2[1], c2[2], c2[0])

    w13_rb, w13_bp, w13_ex, w13_ei = unpack_csf_block_payload(
        w13_csf_raw, experts=384, rows=2304, columns=160, group_rows=1152
    )
    w2_rb, w2_bp, w2_ex, w2_ei = unpack_csf_block_payload(
        w2_csf_raw, experts=384, rows=5120, columns=36, group_rows=None
    )

    tensors: dict[str, torch.Tensor] = {
        "expert_rate_u8": expert_rate_u8.contiguous(),
        "expert_slot_u16": slots.contiguous(),
        "gate_up_suh_fp16": suh.clone().contiguous(),
        "intermediate_scales_fp16": inter.clone().contiguous(),
        "down_svh_fp16": svh.clone().contiguous(),
        "coupled_sign_draw_u8": torch.zeros((384,), dtype=torch.uint8),
        "w13_scale_csf_base": w13_rb.contiguous(),
        "w13_scale_csf_bitplane": w13_bp.contiguous(),
        "w13_scale_csf_exceptions": w13_ex.contiguous(),
        "w13_scale_csf_exc_index": w13_ei.contiguous(),
        "w2_scale_csf_base": w2_rb.contiguous(),
        "w2_scale_csf_bitplane": w2_bp.contiguous(),
        "w2_scale_csf_exceptions": w2_ex.contiguous(),
        "w2_scale_csf_exc_index": w2_ei.contiguous(),
    }

    # 4. Strided expert weight streams (w13_trellis_{rate}, w2_trellis_{rate})
    active_rates = []
    for rname, cnt, stride, rel_file, off, nb in layer_si:
        if cnt == 0:
            continue
        active_rates.append(rname)
        tile_u32 = RATE_TILE_U32[rname]
        half_bytes = 320 * 72 * tile_u32 * 4
        assert stride == 3 * half_bytes and nb == cnt * stride
        raw = read_slice(rel_file, off, nb)
        arr = torch.frombuffer(bytearray(raw), dtype=torch.int16).view(cnt, 3, 320 * 72 * 2 * tile_u32)
        # arr[:, 0] = w13 half 0 (gate), arr[:, 1] = w13 half 1 (up), arr[:, 2] = w2
        w13_bank = torch.stack((arr[:, 0], arr[:, 1]), dim=0).reshape(2, cnt, 320, 72, 2 * tile_u32).contiguous()
        w2_bank = arr[:, 2].reshape(cnt, 72, 320, 2 * tile_u32).contiguous()
        tensors[f"w13_trellis_{rname}"] = w13_bank
        tensors[f"w2_trellis_{rname}"] = w2_bank

    meta = {
        "schema": PER_EXPERT_SCHEMA_V2,
        "law": "procedural-npk",
        "alphabet": "hybrid",
        "compander_scale": str(COMPANDER_SCALE_BY_ALPHABET["hybrid"]),
        "scale": "ue8m0-k32",
        "boundary": "coupled-h512-h128-suh-svh-v1",
        "activation": "silu-cap10",
        "rate_assignment_sha256": hashlib.sha256(expert_rate_u8.contiguous().numpy().tobytes()).hexdigest(),
        "rate_set": ",".join(active_rates),
        "pair_mix_multiplier": str(PAIR_MIX_MULTIPLIER),
        "pair_mix_increment": str(PAIR_MIX_INCREMENT),
        "experts_k2": str(counts_by_code[0]),
        "experts_p25": str(counts_by_code[1]),
        "experts_k3": str(counts_by_code[2]),
        "experts_k4": str(counts_by_code[3]),
        "csf_encoding": "ue8m0-row-base-offset1-u32-exceptions.v1",
        "tp_size": "2",
        "world_size": "2",
        "rank": str(rank),
        "layer": str(L),
        "hidden": "5120",
        "experts_start": "0",
        "experts_end": "384",
        "intermediate_per_rank": "1152",
        "global_intermediate": "2304",
        "slice_begin": str(rank * 1152),
        "slice_end": str((rank + 1) * 1152),
        "topk": "6",
    }
    tmp_path = out_path.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp_path), metadata=meta)
    os.replace(tmp_path, out_path)
    return out_path


def write_engram_safetensors(out_path: Path, layer: int, head_offsets: tuple[int, ...], total_rows: int, shard_idx: int):
    if out_path.is_file() and out_path.stat().st_size > 90_000_000_000:
        print(f"  [skip] {out_path.name} already exists ({out_path.stat().st_size/1e9:.2f} GB)")
        return
    # Interleave 24 heads: even heads from shard-00, odd heads from shard-01!
    p0_w = CORE_DIR / f"weights/shard-00/engram-{shard_idx}-weights.safetensors"
    p1_w = CORE_DIR / f"weights/shard-01/engram-{shard_idx}-weights.safetensors"
    p0_s = CORE_DIR / f"weights/shard-00/engram-{shard_idx}-scales.safetensors"
    p1_s = CORE_DIR / f"weights/shard-01/engram-{shard_idx}-scales.safetensors"

    offsets_ext = tuple(head_offsets) + (total_rows,)
    head_rows = [offsets_ext[i + 1] - offsets_ext[i] for i in range(24)]
    assert sum(head_rows) == total_rows

    w_bytes = total_rows * 256
    s_bytes = total_rows * 8
    header = {
        f"layers.{layer}.engram.embed.weight": {
            "dtype": "F8_E4M3",
            "shape": [total_rows, 256],
            "data_offsets": [0, w_bytes],
        },
        f"layers.{layer}.engram.embed.scale": {
            "dtype": "F8_E8M0",
            "shape": [total_rows, 8],
            "data_offsets": [w_bytes, w_bytes + s_bytes],
        },
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    def copy_exact(src_f, dst_f, nbytes):
        rem = nbytes
        buf_sz = 64 * 1024 * 1024
        while rem > 0:
            chunk = src_f.read(min(buf_sz, rem))
            if not chunk:
                raise RuntimeError(f"Unexpected EOF with {rem} bytes left")
            dst_f.write(chunk)
            rem -= len(chunk)

    t0 = time.time()
    tmp = out_path.with_suffix(".safetensors.tmp")
    with open(tmp, "wb") as out_f:
        out_f.write(struct.pack("<Q", len(hdr_bytes)))
        out_f.write(hdr_bytes)
        # Stream weights: head 0 (r0), head 1 (r1), head 2 (r0), ...
        for p0, p1, row_b in ((p0_w, p1_w, 256), (p0_s, p1_s, 8)):
            with open(p0, "rb") as f0, open(p1, "rb") as f1:
                n0 = struct.unpack("<Q", f0.read(8))[0]
                f0.seek(8 + n0)
                n1 = struct.unpack("<Q", f1.read(8))[0]
                f1.seek(8 + n1)
                for h_idx, nrows in enumerate(head_rows):
                    copy_exact(f0 if (h_idx % 2 == 0) else f1, out_f, nrows * row_b)
    os.replace(tmp, out_path)
    dt = time.time() - t0
    print(f"  wrote {out_path.name}: {(w_bytes + s_bytes)/1e9:.2f} GB in {dt:.1f}s ({(w_bytes+s_bytes)/1e9/dt:.2f} GB/s)")


def main():
    global core_pb2, CORE_DIR, BASE_DIR, OUT_DIR
    ap = argparse.ArgumentParser(description="Extract LIL gb202 TrellisMX 2.35bpw core into SM121 export input.")
    ap.add_argument("--core-dir", type=Path, required=True, help="Downloaded LIL gb202 core directory")
    ap.add_argument("--base-dir", type=Path, required=True, help="Base DeepSeek-V4.1-Flash-1017 metadata + shards 01,02,44-46")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for extracted checkpoint + trellismx_tp2/")
    ap.add_argument("--flare-src", type=Path, default=Path.home() / "work/flare-port/flare", help="hyperflare-inference checkout (for core.proto)")
    args = ap.parse_args()

    CORE_DIR = args.core_dir.resolve()
    BASE_DIR = args.base_dir.resolve()
    OUT_DIR = args.out_dir.resolve()
    core_pb2, proto_tmp = load_core_pb2(args.flare_src.resolve())

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trellis_dir = OUT_DIR / "trellismx_tp2"
    trellis_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Parsing gb202 manifest (ranks 0 and 1)...")
    try:
        parsed = parse_ranks()
    finally:
        shutil.rmtree(proto_tmp, ignore_errors=True)
    r0, r1 = parsed[0], parsed[1]

    print("[2/5] Copying metadata & linking untouched vision/mtp HF shards...")
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        shutil.copy2(BASE_DIR / fname, OUT_DIR / fname)
    for fname in (
        "model-00001-of-00048.safetensors",
        "model-00044-of-00048.safetensors",
        "model-00045-of-00048.safetensors",
        "model-00046-of-00048.safetensors",
    ):
        dst = OUT_DIR / fname
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(BASE_DIR / fname, dst)

    print("[3/5] Extracting global weights + all 40 layers QAD-v5 dense weights...")
    weight_map: dict[str, str] = {}
    # Register linked vision/mtp shards
    for fname in (
        "model-00001-of-00048.safetensors",
        "model-00044-of-00048.safetensors",
        "model-00045-of-00048.safetensors",
        "model-00046-of-00048.safetensors",
    ):
        with safe_open(str(OUT_DIR / fname), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                weight_map[k] = fname

    # Global weights (embed, norm, head, image_*)
    global_tensors = {
        "embed.weight": t_bf16(r0["global"]["embed"], (129280, 5120)),
        "norm.weight": t_bf16(r0["global"]["norm"], (5120,)),
        "head.weight": torch.cat(
            (
                t_bf16(r0["global"]["head"], (64640, 5120)),
                t_bf16(r1["global"]["head"], (64640, 5120)),
            ),
            dim=0,
        ).contiguous(),
    }
    with safe_open(str(BASE_DIR / "model-00002-of-00048.safetensors"), framework="pt", device="cpu") as sf:
        for k in ("image_start", "image_newline", "image_end"):
            global_tensors[k] = sf.get_tensor(k)
    if not (OUT_DIR / "global-weights.safetensors").is_file():
        save_file(global_tensors, str(OUT_DIR / "global-weights.safetensors"))
    for k in global_tensors:
        weight_map[k] = "global-weights.safetensors"
    del global_tensors

    # Inverse head permutation for engram.wkv (projection_full order -> natural 0..23 order)
    perm_heads = list(EmbeddingHeadPartition.rank_heads(24, 0, 2, lcm_shards=2)) + list(
        EmbeddingHeadPartition.rank_heads(24, 1, 2, lcm_shards=2)
    )
    inv_perm_heads = [0] * 24
    for pos_idx, h_idx in enumerate(perm_heads):
        inv_perm_heads[h_idx] = pos_idx

    # Write 4 shards of 10 layers each (~2.2 GB each)
    for group_idx in range(4):
        l_start, l_end = group_idx * 10, (group_idx + 1) * 10
        shard_name = f"layers-{l_start:02d}-to-{l_end-1:02d}.safetensors"
        if (OUT_DIR / shard_name).is_file():
            with safe_open(str(OUT_DIR / shard_name), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    weight_map[k] = shard_name
            print(f"  [skip] {shard_name} already exists")
            continue
        t_dict: dict[str, torch.Tensor] = {}
        for L in range(l_start, l_end):
            d0, d1 = r0["layers"][L], r1["layers"][L]
            pfx = f"layers.{L}"
            # qkv_a -> wq_a [1280,5120] + wkv [512,5120]
            qkv_w = t_fp8(d0["qkv_a.w"], (1792, 5120))
            qkv_s = unswizzle_mxfp8_scales(read_slice(d0["qkv_a.s"][1], d0["qkv_a.s"][2], 286720), 1792, 5120)
            t_dict[f"{pfx}.attn.wq_a.weight"] = qkv_w[:1280].contiguous()
            t_dict[f"{pfx}.attn.wq_a.scale"] = qkv_s[:1280].contiguous()
            t_dict[f"{pfx}.attn.wkv.weight"] = qkv_w[1280:].contiguous()
            t_dict[f"{pfx}.attn.wkv.scale"] = qkv_s[1280:].contiguous()

            # wq_b: concat r0 + r1 on dim=0
            t_dict[f"{pfx}.attn.wq_b.weight"] = torch.cat(
                (t_fp8(d0["wq_b.w"], (16384, 1280)), t_fp8(d1["wq_b.w"], (16384, 1280))), dim=0
            ).contiguous()
            t_dict[f"{pfx}.attn.wq_b.scale"] = torch.cat(
                (
                    unswizzle_mxfp8_scales(read_slice(d0["wq_b.s"][1], d0["wq_b.s"][2], 655360), 16384, 1280),
                    unswizzle_mxfp8_scales(read_slice(d1["wq_b.s"][1], d1["wq_b.s"][2], 655360), 16384, 1280),
                ),
                dim=0,
            ).contiguous()

            # wo_a: concat r0 + r1 on dim=0 (4 groups of 1024 each per rank)
            t_dict[f"{pfx}.attn.wo_a.weight"] = torch.cat(
                (t_fp8(d0["wo_a.w"], (4096, 4096)), t_fp8(d1["wo_a.w"], (4096, 4096))), dim=0
            ).contiguous()
            t_dict[f"{pfx}.attn.wo_a.scale"] = torch.cat(
                (
                    unswizzle_mxfp8_scales(read_slice(d0["wo_a.s"][1], d0["wo_a.s"][2], 524288), 1024, 4096, num_groups=4),
                    unswizzle_mxfp8_scales(read_slice(d1["wo_a.s"][1], d1["wo_a.s"][2], 524288), 1024, 4096, num_groups=4),
                ),
                dim=0,
            ).contiguous()

            # wo_b: concat r0 + r1 on dim=1
            t_dict[f"{pfx}.attn.wo_b.weight"] = torch.cat(
                (t_fp8(d0["wo_b.w"], (5120, 4096)), t_fp8(d1["wo_b.w"], (5120, 4096))), dim=1
            ).contiguous()
            t_dict[f"{pfx}.attn.wo_b.scale"] = torch.cat(
                (
                    unswizzle_mxfp8_scales(read_slice(d0["wo_b.s"][1], d0["wo_b.s"][2], 655360), 5120, 4096),
                    unswizzle_mxfp8_scales(read_slice(d1["wo_b.s"][1], d1["wo_b.s"][2], 655360), 5120, 4096),
                ),
                dim=1,
            ).contiguous()

            t_dict[f"{pfx}.attn.q_norm.weight"] = t_bf16(d0["q_norm"], (1280,))
            t_dict[f"{pfx}.attn.kv_norm.weight"] = t_bf16(d0["kv_norm"], (512,))
            t_dict[f"{pfx}.attn.attn_sink"] = torch.cat(
                (t_f32(d0["attn_sink"], (32,)), t_f32(d1["attn_sink"], (32,))), dim=0
            ).contiguous()

            if L in KV_SOURCES:
                t_dict[f"{pfx}.attn.compressor.wkv.weight"] = t_bf16(d0["comp.wkv"], (512, 5120))
                t_dict[f"{pfx}.attn.compressor.norm.weight"] = t_f32(d0["comp.norm"], (512,)).to(torch.bfloat16)
                if L != 20:
                    t_dict[f"{pfx}.attn.compressor.wgate.weight"] = t_bf16(d0["comp.wgate"], (512, 5120))
                wk_kn = read_slice(d0["idx.wk_knorm"][1], d0["idx.wk_knorm"][2], 131328)
                t_dict[f"{pfx}.attn.indexer.wk.weight"] = (
                    torch.frombuffer(bytearray(wk_kn[:131072]), dtype=torch.bfloat16).reshape(128, 512).clone()
                )
                t_dict[f"{pfx}.attn.indexer.k_norm.weight"] = (
                    torch.frombuffer(bytearray(wk_kn[131072:]), dtype=torch.bfloat16).reshape(128).clone()
                )
            if L in IDX_SOURCES:
                t_dict[f"{pfx}.attn.indexer.wq_b.weight"] = t_fp8(d0["idx.wq_b.w"], (4096, 1280))
                t_dict[f"{pfx}.attn.indexer.wq_b.scale"] = unswizzle_mxfp8_scales(
                    read_slice(d0["idx.wq_b.s"][1], d0["idx.wq_b.s"][2], 163840), 4096, 1280
                )
                t_dict[f"{pfx}.attn.indexer.weights_proj.weight"] = t_bf16(d0["idx.wproj"], (32, 5120))

            # shared_experts: w2 (col-sharded), w1+w3 (row-sharded)
            t_dict[f"{pfx}.ffn.shared_experts.w2.weight"] = torch.cat(
                (t_fp8(d0["sh.w2.w"], (5120, 1152)), t_fp8(d1["sh.w2.w"], (5120, 1152))), dim=1
            ).contiguous()
            t_dict[f"{pfx}.ffn.shared_experts.w2.scale"] = torch.cat(
                (
                    unswizzle_mxfp8_scales(read_slice(d0["sh.w2.s"][1], d0["sh.w2.s"][2], 184320), 5120, 1152),
                    unswizzle_mxfp8_scales(read_slice(d1["sh.w2.s"][1], d1["sh.w2.s"][2], 184320), 5120, 1152),
                ),
                dim=1,
            ).contiguous()
            w13_r0 = t_fp8(d0["sh.w13.w"], (2304, 5120))
            w13_r1 = t_fp8(d1["sh.w13.w"], (2304, 5120))
            s13_r0 = unswizzle_mxfp8_scales(read_slice(d0["sh.w13.s"][1], d0["sh.w13.s"][2], 368640), 2304, 5120)
            s13_r1 = unswizzle_mxfp8_scales(read_slice(d1["sh.w13.s"][1], d1["sh.w13.s"][2], 368640), 2304, 5120)
            t_dict[f"{pfx}.ffn.shared_experts.w1.weight"] = torch.cat((w13_r0[:1152], w13_r1[:1152]), dim=0).contiguous()
            t_dict[f"{pfx}.ffn.shared_experts.w1.scale"] = torch.cat((s13_r0[:1152], s13_r1[:1152]), dim=0).contiguous()
            t_dict[f"{pfx}.ffn.shared_experts.w3.weight"] = torch.cat((w13_r0[1152:], w13_r1[1152:]), dim=0).contiguous()
            t_dict[f"{pfx}.ffn.shared_experts.w3.scale"] = torch.cat((s13_r0[1152:], s13_r1[1152:]), dim=0).contiguous()

            t_dict[f"{pfx}.ffn.gate.weight"] = t_bf16(d0["gate.w"], (384, 5120))
            t_dict[f"{pfx}.ffn.gate.bias"] = t_f32(d0["gate.b"], (384,))
            t_dict[f"{pfx}.ffn.gate.bias_vl"] = t_f32(d0["gate.b_vl"], (384,))
            t_dict[f"{pfx}.hc_attn_fn"] = t_f32(d0["hc_attn_fn"], (24, 20480))
            t_dict[f"{pfx}.hc_attn_base"] = t_f32(d0["hc_attn_base"], (24,))
            t_dict[f"{pfx}.hc_attn_scale"] = t_f32(d0["hc_attn_scale"], (3,))
            t_dict[f"{pfx}.hc_ffn_fn"] = t_f32(d0["hc_ffn_fn"], (24, 20480))
            t_dict[f"{pfx}.hc_ffn_base"] = t_f32(d0["hc_ffn_base"], (24,))
            t_dict[f"{pfx}.hc_ffn_scale"] = t_f32(d0["hc_ffn_scale"], (3,))

            norms_raw = read_slice(d0["norms"][1], d0["norms"][2], 20480)
            t_dict[f"{pfx}.attn_norm.weight"] = (
                torch.frombuffer(bytearray(norms_raw[:10240]), dtype=torch.bfloat16).reshape(5120).clone()
            )
            t_dict[f"{pfx}.ffn_norm.weight"] = (
                torch.frombuffer(bytearray(norms_raw[10240:]), dtype=torch.bfloat16).reshape(5120).clone()
            )

            if L in ENGRAM_LAYERS:
                # Exact F32 q_weight = product, k_weight = ones -> zero rounding loss!
                t_dict[f"{pfx}.engram.q_weight"] = t_f32(d0["engram.qk"], (4, 5120))
                t_dict[f"{pfx}.engram.k_weight"] = torch.ones((4, 5120), dtype=torch.float32)
                # Un-permute 24 heads from [rank0_heads, rank1_heads] back to natural 0..23 order!
                ew_full = t_fp8(d0["engram.wkv_full.w"], (25600, 24, 256))
                es_full = unswizzle_mxfp8_scales(
                    read_slice(d0["engram.wkv_full.s"][1], d0["engram.wkv_full.s"][2], 4915200), 25600, 6144
                ).reshape(25600, 24, 8)
                idx_t = torch.tensor(inv_perm_heads, dtype=torch.long)
                t_dict[f"{pfx}.engram.wkv.weight"] = ew_full[:, idx_t, :].reshape(25600, 6144).contiguous()
                t_dict[f"{pfx}.engram.wkv.scale"] = es_full[:, idx_t, :].reshape(25600, 192).contiguous()

        save_file(t_dict, str(OUT_DIR / shard_name))
        for k in t_dict:
            weight_map[k] = shard_name
        print(f"  wrote {shard_name} ({len(t_dict)} tensors)")

    print("[4/5] Extracting all 80 TrellisMX 2.35 bpw P8 sidecars (40 layers x 2 ranks)...")
    t_tr = time.time()
    jobs = [(rank, L, parsed[rank]["layers"][L], parsed[rank]["strided"][L]) for L in range(40) for rank in (0, 1)]
    done = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(extract_trellis_sidecar, rk, L, ld, lsi, trellis_dir) for rk, L, ld, lsi in jobs]
        for fut in futs:
            p = fut.result()
            done += 1
            if done % 16 == 0 or done == 80:
                print(f"  sidecars {done}/80 ({time.time()-t_tr:.1f}s) latest={p.name}")

    print("[5/5] Streaming both Engram embedding tables in natural 24-head order (188.8 GiB)...")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(OUT_DIR / "tokenizer.json"))
    _, vocab_sz = b12x_engram.build_compressed_token_map(tok)
    geom = b12x_engram.build_geometry(layer_ids=(1, 14), base_table_size=16000000, compressed_vocab_size=vocab_sz)
    for s_idx, layer_id in enumerate((1, 14)):
        ename = f"engram-layer{layer_id}.safetensors"
        write_engram_safetensors(OUT_DIR / ename, layer_id, geom.offsets[s_idx], geom.num_embeddings[s_idx], s_idx)
        weight_map[f"layers.{layer_id}.engram.embed.weight"] = ename
        weight_map[f"layers.{layer_id}.engram.embed.scale"] = ename

    # Write final model.safetensors.index.json
    with open(OUT_DIR / "model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {"source": "local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE@gb202"}, "weight_map": weight_map}, f, indent=2)
    print(f"=== COMPLETE in {time.time()-t_start:.1f}s: {len(weight_map)} tensors + 80 TrellisMX sidecars -> {OUT_DIR} ===")


if __name__ == "__main__":
    main()
