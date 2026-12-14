#!/usr/bin/env bash
set -euo pipefail

RUNTIME_PIN=${RUNTIME_PIN:-2b4676dafdd9d8b50c1fecf5287e5089c901dc6d}
RECIPES_PIN=${RECIPES_PIN:-1620b075da343aa7837c760eb7b967696077f767}
FLASHINFER_PIN=${FLASHINFER_PIN:-ea88e752856822ed8263d6981cd972798679e059}

WORK=${WORK:-$HOME/work/flare-port}
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PATCH_DIR=$REPO_DIR/patches
FLARE_SRC=$WORK/flare
RECIPES_DIR=$WORK/recipes
VENV=$RECIPES_DIR/.venv
TOKEN=${FLARE_AGENT_TOKEN:-$HOME/.config/flare/agent.token}
PUB_KEYS=${FLARE_PUBLISHER_KEYS:-$HOME/.config/flare/development-publisher.json}

die() { echo "spark-flare: $*" >&2; exit 1; }

require_pins() {
  for pin in "$RUNTIME_PIN" "$FLASHINFER_PIN"; do
    grep -q "rev = \"$pin\"" "$RECIPES_DIR/pyproject.toml" \
      || die "pyproject.toml lacks rev $pin; run '$0 setup'"
  done
}

cmd_preflight() {
  local fail=0
  note() { printf '%-20s %s\n' "$1" "$2"; }
  bad()  { note "$1" "$2"; fail=1; }

  local gpu cap avail_kb rdma_n
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
  note gpu "${gpu:-none}"
  [[ "$gpu" == *GB10* || "$gpu" == *Spark* ]] || bad gpu "expected GB10"

  cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  if [ -z "$cap" ] || [ "$cap" = "[N/A]" ]; then
    cap=$(python3 -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())' 2>/dev/null || true)
  fi
  note compute_cap "${cap:-unknown}"
  [ -z "$cap" ] || [ "$cap" = "12.1" ] || bad compute_cap "expected 12.1"

  avail_kb=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
  note mem_avail_gib "$((avail_kb / 1024 / 1024))"
  [ "$avail_kb" -ge $((4 * 1024 * 1024)) ] || bad mem_avail_gib "below 4 GiB"

  note disk_free "$(df -BG --output=avail / | tail -1 | tr -d ' ')"
  rdma_n=$(rdma link show 2>/dev/null | awk '/state ACTIVE/{n++} END{print n+0}')
  note rdma_active "$rdma_n"
  [ "$rdma_n" -ge 2 ] || bad rdma_active "expected >= 2 active CX7 links"

  for bin in git python3 ninja protoc cargo; do
    command -v "$bin" >/dev/null 2>&1 && note "$bin" "$(command -v "$bin")" || note "$bin" "missing"
  done
  command -v flare >/dev/null 2>&1 && flare doctor --plain 2>&1 | tail -5 || note flare "not installed yet"
  [ "$fail" -eq 0 ] || die "preflight failed"
}

cmd_setup() {
  mkdir -p "$WORK"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi

  [ -d "$FLARE_SRC/.git" ] || git clone --filter=blob:none https://github.com/NVIDIA/hyperflare-inference.git "$FLARE_SRC"
  git -C "$FLARE_SRC" fetch --all --tags
  git -C "$FLARE_SRC" checkout --detach "$RUNTIME_PIN"
  if ! command -v flare >/dev/null 2>&1; then
    cargo build --locked --release --manifest-path "$FLARE_SRC/flare-cli/Cargo.toml" --bin flare
    sudo install -m 0755 "$FLARE_SRC/target/release/flare" /usr/local/bin/flare
  fi

  [ -d "$RECIPES_DIR/.git" ] || git clone --filter=blob:none https://github.com/local-inference-lab/hyperflare-recipes.git "$RECIPES_DIR"
  git -C "$RECIPES_DIR" fetch --all --tags
  git -C "$RECIPES_DIR" checkout --detach "$RECIPES_PIN"

  # Pin uv git sources so both TP ranks compute identical source_identity hashes.
  sed -i -E \
    "s#ignition = \\{ git = \"https://github.com/NVIDIA/hyperflare-inference.git\", (branch|rev) = \"[^\"]+\" \\}#ignition = { git = \"https://github.com/NVIDIA/hyperflare-inference.git\", rev = \"$RUNTIME_PIN\" }#" \
    "$RECIPES_DIR/pyproject.toml"
  sed -i -E \
    "s#flashinfer-python = \\{ git = \"https://github.com/local-inference-lab/flashinfer.git\", (branch|rev) = \"[^\"]+\" \\}#flashinfer-python = { git = \"https://github.com/local-inference-lab/flashinfer.git\", rev = \"$FLASHINFER_PIN\" }#" \
    "$RECIPES_DIR/pyproject.toml"
  require_pins

  (cd "$RECIPES_DIR" && uv sync --extra test)
  if [ -f "$PATCH_DIR/hyperflare-recipes-pr406.patch" ]; then
    git -C "$RECIPES_DIR" apply --reverse --check "$PATCH_DIR/hyperflare-recipes-pr406.patch" 2>/dev/null \
      || git -C "$RECIPES_DIR" apply "$PATCH_DIR/hyperflare-recipes-pr406.patch"
  fi
  if [ -f "$PATCH_DIR/flashinfer-pr497.patch" ]; then
    local fi_site=$VENV/lib/python3.12/site-packages
    for rel in \
      flashinfer/experimental/b12x/attention/_shared/mla/compressed_api.py \
      flashinfer/experimental/b12x/attention/_shared/mla/prefill.py \
      flashinfer/experimental/b12x/attention/compressed_sparse_mla/_preparation.py \
      flashinfer/experimental/b12x/norm/mhc/_split_lagged.py; do
      [ -f "$fi_site/$rel" ] && [ "$(stat -c %h "$fi_site/$rel")" -gt 1 ] \
        && cp --remove-destination "$fi_site/$rel" "$fi_site/$rel.tmp" && mv -f "$fi_site/$rel.tmp" "$fi_site/$rel"
    done
    patch -d "$fi_site" -p1 -R --dry-run -s < "$PATCH_DIR/flashinfer-pr497.patch" >/dev/null 2>&1 \
      || patch -d "$fi_site" -p1 -s < "$PATCH_DIR/flashinfer-pr497.patch"
  fi
  "$VENV/bin/python" -c 'from ignition.preparation.host_ranks import source_identity; print("source_identity:", source_identity())'
}

cmd_test() {
  [ -x "$VENV/bin/pytest" ] || die "run '$0 setup' first"
  local fi_dir=$WORK/flashinfer-tests
  [ -d "$fi_dir/.git" ] || git clone --filter=blob:none --no-checkout https://github.com/local-inference-lab/flashinfer.git "$fi_dir"
  git -C "$fi_dir" fetch --all --tags
  git -C "$fi_dir" checkout --detach "$FLASHINFER_PIN"
  (
    cd "$fi_dir"
    "$VENV/bin/pytest" -q -p no:cacheprovider \
      tests/experimental/b12x/moe/test_trellis_npk_decode.py \
      tests/experimental/b12x/moe/test_trellismx_boundary.py \
      tests/experimental/b12x/moe/test_trellismx_boundary_fused.py \
      tests/experimental/b12x/moe/test_trellismx_boundary_geometry.py \
      tests/experimental/b12x/moe/test_trellismx_e4m3_ties.py
  )
}

cmd_export() {
  local role=${1:-}
  [ -n "$role" ] || die "usage: $0 export <zero|peer>"
  require_pins
  [ -f "$TOKEN" ] && [ "$(wc -c < "$TOKEN")" -ge 32 ] && [ "$(stat -c %a "$TOKEN")" = "600" ] \
    || die "missing 32+ byte 0600 agent token at $TOKEN"

  export PATH="/usr/local/cuda/bin:$VENV/bin:$PATH"
  export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-enp1s0f1np1}
  local rendezvous=${RENDEZVOUS:-10.0.22.2:29500}

  case "$role" in
    zero)
      local snap=${SNAPSHOT:-$HOME/models/ds41-lil235-extracted}
      [ -d "$snap/trellismx_tp2" ] || die "missing $snap/trellismx_tp2 (run scripts/extract.py first)"
      exec "$VENV/bin/ignition" export "$snap" \
        --ranks 2 --rendezvous "$rendezvous" --gpus "${GPUS:-0}" \
        --max-concurrency "${MAX_CONCURRENCY:-16}" \
        --prefill-chunk-size "${PREFILL_CHUNK:-8192}" \
        --draft-head-quantization "${DRAFT_HEAD_QUANT:-nvfp4}" \
        --markov-head-quantization "${MARKOV_HEAD_QUANT:-fp8}" \
        --vocabulary-parallel-sampling \
        --row-shard-prefill \
        --packed-prefill \
        --verbose
      ;;
    peer)
      exec "$VENV/bin/ignition" join "$rendezvous" --rank "${RANK:-1}" --ranks 2
      ;;
    *) die "role must be zero or peer" ;;
  esac
}

cmd_serve() {
  local role=${1:-}
  [ -n "$role" ] || die "usage: $0 serve <zero|peer>"
  command -v flare >/dev/null 2>&1 || die "flare binary not in PATH"

  local rendezvous=${RENDEZVOUS:-10.0.22.2:29800}
  local args=(
    --rendezvous "$rendezvous"
    --embedding-table-storage disk
    --embedding-table-workers "${EMBED_WORKERS:-8}"
    --embedding-table-resident-scales
    --embedding-table-cache-size "${EMBED_CACHE_SIZE:-4GiB}"
    --kv-cache-limit "${KV_CACHE_LIMIT:-4194304}"
  )
  [ -f "$PUB_KEYS" ] && args+=(--publisher-keys "$PUB_KEYS")

  case "$role" in
    zero)
      [ -n "${CORE:-}" ] && [ -d "$CORE" ] || die "set CORE=/path/to/exported/core"
      exec flare run "$CORE" --rank 0 \
        --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}" --no-advertise \
        --served-model-name "${SERVED_MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1017}" \
        "${args[@]}"
      ;;
    peer)
      exec flare run --rank "${RANK:-1}" "${args[@]}"
      ;;
    *) die "role must be zero or peer" ;;
  esac
}

cmd_smoke() {
  local api=${API:-http://127.0.0.1:8000}
  local model=${SERVED_MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1017}
  curl -sf "$api/health" >/dev/null || die "$api/health failed"
  curl -sf "$api/v1/models" | grep -q "$model" || die "$model not in /v1/models"
  curl -sf "$api/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with one word: OK\"}],\"max_tokens\":32}" \
    | grep -q '"choices"' || die "chat completion failed"
  echo "smoke: ok ($api, $model)"
}

case "${1:-}" in
  preflight|setup|test|export|serve|smoke) cmd="cmd_$1"; shift; "$cmd" "$@" ;;
  *) echo "usage: $0 {preflight|setup|test|export <zero|peer>|serve <zero|peer>|smoke}" >&2; exit 2 ;;
esac
