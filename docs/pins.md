# Pinned Sources & Resource Budget

## Upstream Pins

| Component | Repository | Pin | License |
|---|---|---|---|
| Runtime (`flare`, `ignition`) | `NVIDIA/hyperflare-inference` | `2b4676dafdd9d8b50c1fecf5287e5089c901dc6d` | Apache-2.0 / NVIDIA |
| Model recipes | `local-inference-lab/hyperflare-recipes` | `1620b075da343aa7837c760eb7b967696077f767` + `patches/hyperflare-recipes-pr406.patch` | Apache-2.0 / NVIDIA |
| SM121 P8 kernels (`b12x`) | `local-inference-lab/flashinfer` | `ea88e752856822ed8263d6981cd972798679e059` + `patches/flashinfer-pr497.patch` | Apache-2.0 |
| 2.35 bpw weights | `local-inference-lab/DeepSeek-V4.1-Flash-1017-TrellisMX-2.35bpw-FLARE` | `gb202` (`72268d7daeb4b5943e16bc135f719a4fef510662`) | MIT |
| Base metadata + vision/MTP shards | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | `08c8657f02291e11b6f6b63e0e16014f8e748518` | Upstream |

## Per-Spark Runtime Budget (128 GB Unified LPDDR5x)

| Allocation | Size / Rank | Storage |
|---|---|---|
| Resident weights + CUDA graph pool | `102.03 GiB` | GPU / unified RAM |
| Shared KV cache (`4,194,304` tokens, `32,768` pages, `992` snapshot slots) | `3.50 GiB` | GPU / unified RAM (`--kv-cache-limit 4194304`) |
| Resident Engram scales (`--embedding-table-resident-scales`) | `2.90 GiB` | Host RAM |
| Engram row cache (`--embedding-table-cache-size 4GiB`, lookahead prefetch) | `4.00 GiB` | Host RAM |
| Engram embedding tables (layers 1 & 14) | `188.8 GiB` | Local NVMe (`--embedding-table-storage disk`) |
| Remaining OS headroom (measured after full LIL Bench + SpecBench) | `10.0–13.0 GiB` | Host RAM |
