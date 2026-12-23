#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ( $1 != check && $1 != run ) ]]; then
  echo "Usage: bash $0 {check|run} [400k|256k]" >&2
  exit 2
fi

case ${2:-400k} in
  400k) context=409600; running=6 ;;
  256k) context=262144; running=8 ;;
  *) echo "Choose the 400k or 256k profile." >&2; exit 2 ;;
esac

name=sglang-inkling2-small
image=lmsysorg/sglang@sha256:121d70faa8b6c454f0b565205ca10ec1e3c12fa8e76c2f4395a13dadf21bbb11
model=thinkingmachines/Inkling-2-Small
revision=885d78bfca61a7e9a498e33cfa7ad35850533b8c
cache=${INKLING_CACHE:-/raid/advtech/cache/huggingface}
host=${INKLING_HOST:?Set INKLING_HOST to the server LAN IPv4 address}

args=(
  --model-path "$model" --revision "$revision" --served-model-name pratt-high-fast
  --tp 4 --ep 4 --attention-backend fa4 --dtype bfloat16 --kv-cache-dtype bfloat16
  --page-size 128
  --mem-fraction-static 0.90 --context-length "$context" --max-running-requests "$running"
  --chunked-prefill-size 4096
  --grammar-backend xgrammar --reasoning-parser inkling --tool-call-parser inkling2
  --enable-metrics --enable-request-time-stats-logging --enable-cache-report
  --host "$host" --port 8013
)
common=(
  --pull never --env HF_HUB_OFFLINE=1
  --volume "$cache:/root/.cache/huggingface:ro"
)

snapshot="$cache/hub/models--thinkingmachines--Inkling-2-Small/snapshots/$revision"
if [[ ! -s "$snapshot/model.safetensors.index.json" || ! -s "$snapshot/config.json" ]]; then
  echo "Pinned checkpoint metadata is missing from $snapshot." >&2
  exit 1
fi

if [[ $1 == check ]]; then
  # Resolve on Hopper without launching workers or loading model weights.
  exec docker run "${common[@]}" --rm --network none --gpus device=4 --cpus 3 --memory 8g \
    --entrypoint python3 "$image" -c '
import json
import sys

from sglang.srt.server_args import prepare_server_args

args = prepare_server_args(sys.argv[1:])
args.resolve_once()
args.check_server_args()
fields = (
    "model_path", "revision", "tp_size", "ep_size", "context_length",
    "max_running_requests", "mem_fraction_static", "kv_cache_dtype",
    "attention_backend", "speculative_algorithm", "allow_auto_truncate",
    "reasoning_parser", "tool_call_parser", "served_model_name", "host", "port",
)
print(json.dumps({key: getattr(args, key) for key in fields}, indent=2))
' "${args[@]}"
fi

python3 - "$snapshot" <<'PY'
import json
import sys
from pathlib import Path

snapshot = Path(sys.argv[1])
index = json.loads((snapshot / "model.safetensors.index.json").read_text())
shards = set(index["weight_map"].values())
try:
    sizes = [(snapshot / name).stat().st_size for name in shards]
except FileNotFoundError:
    sizes = []
if len(sizes) != 24 or sum(sizes) != 390_056_654_720:
    raise SystemExit("The pinned Inkling target weights are not fully staged.")
PY

listeners=$(ss -H -ltn '( sport = :8013 )')
gpus=$(nvidia-smi --id=4,5,6,7 --query-gpu=index,memory.used --format=csv,noheader,nounits)
if [[ -n "$listeners" ]] || ! awk -F, 'NF == 2 { count++; if ($2 + 0 != 0) busy=1 } END { exit !(count == 4 && !busy) }' <<< "$gpus"; then
  echo "Port 8013 or GPUs 4–7 are in use; refusing to launch Inkling." >&2
  exit 1
fi

exec docker run "${common[@]}" --detach --name "$name" \
  --gpus '"device=4,5,6,7"' --network host --shm-size 16g --ulimit memlock=-1:-1 \
  "$image" sglang serve "${args[@]}"
