# flare-ds41-trellismx-gb10

Run LocalInferenceLab's **DeepSeek-V4.1-Flash-1017 TrellisMX 2.35 bpw (QAD-v5)** natively on **2× NVIDIA DGX Spark (GB10, SM121)** with FLARE, TP=2 over a direct ConnectX-7 cable, and 188.8 GiB disk-backed Engram tables.

## Architecture

```mermaid
flowchart LR
  subgraph Build["One-time SM121 build"]
    GB202["LIL 2.35bpw Core\n(SM120 / gb202)"] --> EXT["scripts/extract.py\nbit-exact unpack"]
    BASE["Base DeepSeek-V4.1\nmetadata + vision/MTP"] --> EXT
  EXT --> IGN["ignition export\n(TP=2 lockstep, SM121)"]
  IGN --> CORE["Native SM121 Core\n116 graphs · 7,223 kernels"]
  end

  subgraph Serve["Runtime (2x DGX Spark, 128 GB unified RAM each)"]
    R0["Spark A · Rank 0\n100.0 GiB GPU · 3.5 GiB KV\nHTTP :8000"] <-->|"Dual-rail 200GbE\nConnectX-7 RoCE"| R1["Spark B · Rank 1\n100.0 GiB GPU · 3.5 GiB KV"]
    NVME0["NVMe · 188.8 GiB Engram\n2.9 GiB RAM scales · 4 GiB cache"] -.-> R0
    NVME1["NVMe · 188.8 GiB Engram\n2.9 GiB RAM scales · 4 GiB cache"] -.-> R1
  end

  CORE --> R0
```

## Verified Hardware & Numbers (2× DGX Spark GB10, 2026-12-16)

Full benchmarks and methodology: <https://blivioniag.github.io/benchmarks/deepseek-v41-flash-flare-spark-tp2/REPORT.html>.

Optimized SM121 core (`hyperflare-recipes` PR #406 + `flashinfer` PR #497 + `--embedding-table-resident-scales` + `4 GiB` Engram row cache):

| Metric | Measured Value | Delta vs baseline SM121 core |
|---|---|---|
| Max context / concurrency | **1,048,576 tokens (1M)** / **16 requests** (`4,194,304` shared KV tokens in `3.5 GiB` / GPU) | `12.3–13.1 GiB` RAM free under load |
| BetterBench 0.6.1 combined (c=1) | **61.0 tok/s** (160/160 completed) | **+12.6%** |
| LIL Bench Prefill (32K / 128K) | **6,230 / 6,262 tok/s** (`5.26 s` / `20.93 s` TTFT) | **+4.5% / +3.8%** |
| LIL Bench Decode C=1 (0K / 64K / 128K) | **47.8 / 43.9 / 50.0 tok/s** | **+18.6% / +0.3% / +11.7%** |
| LIL Bench Decode C=8 (0K / 64K / 128K) | **169.7 / 180.4 / 175.2 tok/s** (`21.2–22.5/u`, 0K TTFT `222 ms`) | **+13.4% / +16.1% / +12.9%** (TTFT `-89.3%`) |
| LIL Bench Decode C=16 (0K / 64K / 128K) | **257.1 / 264.6 / 268.9 tok/s** (`16.1–16.8/u`, 0K TTFT `241 ms`) | **+16.3% / +13.7% / +19.0%** (TTFT `-71.0%`) |
| SpecBench MTP N=7 adaptive (32 prompts) | **59.8 tok/s** mean (Coding `57.1`, LiveCode `63.0`, Knowledge `59.1`) | **+14.4%** (Coding `+13.2%`) |
| Needle-in-a-haystack (4K → 945K) | **100% pass** through `944,757` prompt tokens (`5,539 tok/s` prefill) | Verified on baseline core |
| Modalities verified | Text + reasoning, tool calling, native vision (`text+image->text`) | — |
| Cold restart (after initial CX-7 sync) | ~45 s (`25 s` weight load + `2.9 GiB` scale load / rank) | — |

## Prerequisites

Both Sparks:
- Ubuntu 24.04 aarch64 (DGX OS, stock 4 KiB kernel), direct ConnectX-7 cable (`enp1s0f1np1`, two active RoCE rails).
- Packages: `sudo apt-get install -y ninja-build python3.12-dev libibverbs-dev liburing-dev protobuf-compiler cmake` and Rust (`cargo`).
- Shared agent token (`0600`, identical on both hosts):
  ```sh
  install -d -m700 ~/.config/flare
  head -c48 /dev/urandom | base64 > ~/.config/flare/agent.token
  chmod 600 ~/.config/flare/agent.token
  ```
- Disk: `>= 1.2 TB` free on Spark A (staging + export) and `>= 450 GB` free on Spark B.

## Run

### 1. Build stack & verify SM121 P8 kernels (both Sparks)

```sh
./scripts/spark-flare.sh preflight
./scripts/spark-flare.sh setup
./scripts/spark-flare.sh test
```

Verify both hosts print the same `source_identity:` hash from `setup`.

### 2. Download & extract LIL 2.35 bpw weights (Spark A)

Download `local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE` (`--revision gb202`, `72268d7d`) and metadata + shards `01, 02, 44, 45, 46` from `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`08c8657f`), then run:

```sh
~/work/flare-port/recipes/.venv/bin/python scripts/extract.py \
  --core-dir ~/models/lil235-gb202 \
  --base-dir ~/models/ds41-lil235-base-parts \
  --out-dir  ~/models/ds41-lil235-extracted
```

Copy `~/models/ds41-lil235-extracted/trellismx_tp2/` (`162 GB`) to the same path on Spark B over CX-7.

### 3. Export native SM121 TP=2 core (both Sparks, lockstep)

Start both ranks simultaneously so shard loading runs in parallel:

```sh
# Spark A (rank 0, e.g. 10.0.22.2)
RENDEZVOUS=10.0.22.2:29500 SNAPSHOT=~/models/ds41-lil235-extracted \
  ./scripts/spark-flare.sh export zero

# Spark B (rank 1)
RENDEZVOUS=10.0.22.2:29500 ./scripts/spark-flare.sh export peer
```

Copy `~/.config/flare/development-publisher.json` from Spark A to Spark B. Delete `~/models/ds41-lil235-extracted/trellismx_tp2` on Spark B to reclaim `162 GB`.

### 4. Serve & benchmark

```sh
# Spark A (rank 0; first start streams rank 1 core over CX-7 once)
CORE=~/.cache/flare/cores/models/ds41-lil235-extracted/<core-id> \
RENDEZVOUS=10.0.22.2:29800 ./scripts/spark-flare.sh serve zero

# Spark B (rank 1)
RENDEZVOUS=10.0.22.2:29800 ./scripts/spark-flare.sh serve peer

# Verify & benchmark
API=http://10.0.22.2:8000 ./scripts/spark-flare.sh smoke
python3 scripts/bench.py --base-url http://10.0.22.2:8000
```

First non-interactive start requires approving the local development signing key printed by `flare run` (`--dangerously-approve-key <FPR> --dangerously-accept-publisher local-development`).

## Files

| Path | Purpose |
|---|---|
| `scripts/spark-flare.sh` | Single CLI: `preflight`, `setup`, `test`, `export`, `serve`, `smoke` |
| `scripts/extract.py` | Bit-exact `gb202` → SM121 checkpoint + `trellismx_tp2/` extractor |
| `scripts/bench.py` | Sanity, tool-calling, vision, C=1..16 decode, prefill & needle recall suite |
| `patches/hyperflare-recipes-pr406.patch` | Compressed sparse MLA mode selection (`extend` verify/decode) & fused MXFP8 WO epilogue |
| `patches/flashinfer-pr497.patch` | `b12x` compressed sparse MLA prefill/extend planning (`planned_q_rows`) & split-lagged mHC norm |
| `docs/pins.md` | Exact upstream commits, patches, licenses, and memory budget |
