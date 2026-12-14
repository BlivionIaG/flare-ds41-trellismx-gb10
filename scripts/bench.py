#!/usr/bin/env python3
"""Benchmark & correctness suite for DeepSeek-V4.1-Flash-1017 TrellisMX 2.35bpw on 2x DGX Spark (SM121)."""
import argparse
import base64
import concurrent.futures
import json
import statistics
import struct
import sys
import time
import urllib.request
import ssl
import zlib


def make_opener(insecure: bool):
    if insecure:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
    return urllib.request.build_opener()


def post_chat(opener, base_url, api_key, payload, stream=False):
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps({**payload, "stream": stream}).encode(),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
        },
        method="POST",
    )
    t0 = time.perf_counter()
    if not stream:
        with opener.open(req, timeout=600) as resp:
            body = json.loads(resp.read().decode())
        dt = time.perf_counter() - t0
        return body, dt, None, []

    ttft = None
    token_times = []
    content_parts = []
    reasoning_parts = []
    usage = None
    with opener.open(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            txt = delta.get("content") or ""
            rc = delta.get("reasoning_content") or ""
            if txt or rc:
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                token_times.append(now)
                if txt:
                    content_parts.append(txt)
                if rc:
                    reasoning_parts.append(rc)
    dt = time.perf_counter() - t0
    itls = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "usage": usage,
        "chunks": len(token_times),
    }, dt, ttft, itls


def run_quality_and_tools(opener, base_url, api_key, model):
    print("=== 1. Basic Sanity & Coherency ===")
    body, dt, _, _ = post_chat(
        opener, base_url, api_key,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with exactly: PARIS_42"}],
            "max_tokens": 64,
            "temperature": 0.0,
        },
    )
    msg = body["choices"][0]["message"]
    print(f"  content={msg.get('content')!r} reasoning_len={len(msg.get('reasoning_content') or '')} dt={dt:.2f}s usage={body.get('usage')}")

    print("=== 2. Tool Calling ===")
    body, dt, _, _ = post_chat(
        opener, base_url, api_key,
        {
            "model": model,
            "messages": [{"role": "user", "content": "What is the current temperature in Tokyo? Use the get_weather tool."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }],
            "tool_choice": "auto",
            "max_tokens": 256,
            "temperature": 0.0,
        },
    )
    msg = body["choices"][0]["message"]
    print(f"  tool_calls={msg.get('tool_calls')} content={msg.get('content')!r} dt={dt:.2f}s")

    print("=== 2b. Vision ===")
    raw = b"".join(b"\x00" + bytes((255, 0, 0)) * 64 for _ in range(64))
    def chunk(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    b64 = base64.b64encode(png).decode()
    body, dt, _, _ = post_chat(
        opener, base_url, api_key,
        {
            "model": model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": "What single dominant color is this solid image? Reply with one word."},
            ]}],
            "max_tokens": 128,
        },
    )
    print(f"  vision={body['choices'][0]['message'].get('content')!r} dt={dt:.2f}s usage={body.get('usage')}")


def run_decode_sweep(opener, base_url, api_key, model, concurrencies, max_tokens):
    print(f"=== 3. Decode & Concurrency Sweep (max_tokens={max_tokens}) ===")
    prompt = "Write a clear, concise technical explanation of how RoCE v2 RDMA transport works over lossless Ethernet with PFC and ECN."

    def one(idx):
        res, dt, ttft, itls = post_chat(
            opener, base_url, api_key,
            {
                "model": model,
                "messages": [{"role": "user", "content": f"[req {idx}] {prompt}"}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream_options": {"include_usage": True},
            },
            stream=True,
        )
        u = res.get("usage") or {}
        comp_tok = u.get("completion_tokens") or res["chunks"]
        decode_s = max(dt - (ttft or 0.0), 1e-6)
        return {
            "dt": dt,
            "ttft_ms": (ttft or 0.0) * 1000.0,
            "comp_tok": comp_tok,
            "tok_s": comp_tok / decode_s,
            "itl_p50": statistics.median(itls) if itls else 0.0,
            "itl_p95": sorted(itls)[int(0.95 * (len(itls) - 1))] if itls else 0.0,
        }

    for c in concurrencies:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            rows = list(ex.map(one, range(c)))
        wall = time.perf_counter() - t0
        tot_tok = sum(r["comp_tok"] for r in rows)
        avg_ttft = statistics.mean(r["ttft_ms"] for r in rows)
        avg_per_req = statistics.mean(r["tok_s"] for r in rows)
        avg_itl50 = statistics.mean(r["itl_p50"] for r in rows)
        avg_itl95 = statistics.mean(r["itl_p95"] for r in rows)
        print(
            f"  c={c:<2d} | agg={tot_tok/wall:6.1f} tok/s | per-req={avg_per_req:5.1f} tok/s "
            f"| TTFT={avg_ttft:6.1f} ms | ITL p50={avg_itl50:5.2f} ms p95={avg_itl95:5.2f} ms "
            f"| tot_tok={tot_tok} wall={wall:.2f}s"
        )


def run_prefill_and_needle(opener, base_url, api_key, model, lengths):
    print("=== 4. Prefill Speed & Needle Recall ===")
    filler_unit = "The quick brown fox jumps over the lazy dog while network packets traverse the switchless ConnectX-7 RoCE fabric. "
    for target_tok in lengths:
        # ~20 tokens per filler_unit (~120 chars)
        reps = max(1, target_tok // 22)
        needle = f"NEEDLE-KEY-{target_tok}-ALPHA-7391"
        half = reps // 2
        text = (filler_unit * half) + f"\nIMPORTANT SECRET CODE: {needle}\n" + (filler_unit * (reps - half))
        prompt = f"Read the document below and output ONLY the exact IMPORTANT SECRET CODE value.\n\n{text}\n\nWhat is the IMPORTANT SECRET CODE?"
        try:
            res, dt, ttft, _ = post_chat(
                opener, base_url, api_key,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 256,
                    "stream_options": {"include_usage": True},
                },
                stream=True,
            )
            u = res.get("usage") or {}
            ptok = u.get("prompt_tokens") or target_tok
            prefill_tps = ptok / max(ttft or dt, 1e-6)
            hit = needle in (res["content"] + res["reasoning"])
            print(
                f"  target={target_tok:<7d} actual_prompt={ptok:<7d} | TTFT={ttft:6.2f}s "
                f"| prefill={prefill_tps:7.1f} tok/s | needle_hit={hit} | reply={res['content'][:80]!r}"
            )
        except Exception as exc:
            print(f"  target={target_tok:<7d} | FAILED: {exc}")
            break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--api-key", default="")
    p.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    p.add_argument("--insecure", action="store_true")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--concurrencies", default="1,4,8,16")
    p.add_argument("--prefill-lengths", default="4096,32768,131072,262144")
    args = p.parse_args()

    opener = make_opener(args.insecure)
    run_quality_and_tools(opener, args.base_url, args.api_key, args.model)
    run_decode_sweep(opener, args.base_url, args.api_key, args.model, [int(x) for x in args.concurrencies.split(",")], args.max_tokens)
    run_prefill_and_needle(opener, args.base_url, args.api_key, args.model, [int(x) for x in args.prefill_lengths.split(",")])


if __name__ == "__main__":
    main()
