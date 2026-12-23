#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || ( $1 != check && $1 != run ) ]]; then
  echo "Usage: bash $0 {check|run}" >&2
  exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
unit=/etc/systemd/system/sglang-dsv41.service
baseline="$root/configs/systemd/candidates/sglang-dsv41-1214-8012-pratt-high.service"
image=lmsysorg/sglang@sha256:4a5d132a06a77c8331e15845f2e925adc788b00105097ad55409afa3f4fa4860
expected_image_id=sha256:00b8215c42c516f8f4737ed2d38bd2794ef065484407ff8a637b6e251699d172

cmp "$unit" "$baseline"
test "$(docker image inspect --format '{{.Id}}' "$image")" = "$expected_image_id"

common=(
  --pull never
  --volume /raid/advtech/cache/huggingface:/root/.cache/huggingface:ro
  --env HF_HUB_OFFLINE=1
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  --env SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
  --env SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=private
)
args=(
  --model-path deepseek-ai/DeepSeek-V4.1-Flash-1214
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe
  --served-model-name pratt-high --trust-remote-code
  --tp 4 --ep-size 4 --max-running-requests 16 --min-free-slots-delay 0
  --context-length 409600 --prefill-decode-interval 16 --chunked-prefill-size 4096
  --mem-fraction-static 0.8 --attention-backend dsv4 --moe-runner-backend flashinfer_mxfp4
  --enable-decoder-swa-bounded-replay --cuda-graph-max-bs-decode 64
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5
  --enable-hierarchical-cache --hicache-io-backend direct --hicache-mem-layout page_first_direct
  --hicache-ratio 2 --hicache-write-policy write_back
  --reasoning-parser auto --tool-call-parser auto --watchdog-timeout 3600
  --enable-metrics --enable-request-time-stats-logging --enable-cache-report
  --log-requests --log-requests-level 1 --host 127.0.0.1 --port 8013
)

if [[ $1 == check ]]; then
  # Resolve the flags with H200 detection, without launching workers or loading weights.
  exec docker run "${common[@]}" --rm --network none --gpus device=0 --cpus 4 --memory 8g \
    --entrypoint python3 "$image" -c '
import json
import sys
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.parser.template_detection import resolve_auto_parsers
from sglang.srt.server_args import prepare_server_args

args = prepare_server_args(sys.argv[1:])
args.resolve_once()
args.check_server_args()
resolve_auto_parsers(args)
resolved = resolving_view(args)
fields = (
    "model_path", "revision", "tp_size", "ep_size", "dp_size", "context_length",
    "max_running_requests", "mem_fraction_static", "kv_cache_dtype",
    "attention_backend", "moe_runner_backend", "speculative_algorithm",
    "speculative_num_draft_tokens", "enable_hierarchical_cache", "hicache_ratio",
    "reasoning_parser", "tool_call_parser", "allow_auto_truncate", "host", "port",
)
print(json.dumps({field: getattr(resolved, field) for field in fields}, indent=2))
' "${args[@]}"
fi

if [[ $(systemctl show --property=ActiveState --value sglang-dsv41.service) != inactive ]]; then
  echo "The operator must stop the production service during the maintenance window." >&2
  exit 1
fi
gpu_processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
listeners=$(ss -H -ltn '( sport = :8013 )')
if [[ -n "$gpu_processes" || -n "$listeners" ]]; then
  echo "GPU compute processes remain or port 8013 is in use; refusing to launch the pilot." >&2
  exit 1
fi

exec docker run "${common[@]}" --name dsv41-flash-1214-tp4 --detach \
  --gpus '"device=0,1,2,3"' --shm-size 32g --ulimit memlock=-1:-1 --network host --ipc host \
  "$image" sglang serve "${args[@]}"
