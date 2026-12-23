#!/usr/bin/env bash
set -euo pipefail

case ${1:-400k} in
  400k) context=409600; running=6; prompt=407260 ;;
  256k) context=262144; running=8; prompt=259800 ;;
  *) echo "Usage: bash $0 [400k|256k]" >&2; exit 2 ;;
esac

base=http://${INKLING_HOST:?Set INKLING_HOST to the server LAN IPv4 address}:8013
alias=pratt-high-fast
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
temp=${TMPDIR:-/tmp/opencode}
[[ -d "$temp" ]] || temp=/tmp
report=$(mktemp -d "$temp/inkling2-small-validation.XXXXXX")
echo "Validation evidence: $report"

curl -fsS --max-time 15 "$base/server_info" > "$report/server-info.json"
curl -fsS --max-time 15 "$base/v1/models" > "$report/models.json"
docker inspect --format '{{json .HostConfig.DeviceRequests}}' sglang-inkling2-small \
  > "$report/gpu-placement.json"
jq -e 'map(.DeviceIDs) == [["4","5","6","7"]]' "$report/gpu-placement.json" >/dev/null
jq -e --arg alias "$alias" --argjson context "$context" \
  '.data | any(.id == $alias and .max_model_len == $context)' "$report/models.json" >/dev/null
jq -e --argjson context "$context" --argjson running "$running" '
  .model_path == "thinkingmachines/Inkling-2-Small" and
  .revision == "885d78bfca61a7e9a498e33cfa7ad35850533b8c" and
  .tp_size == 4 and .ep_size == 4 and .context_length == $context and
  .allow_auto_truncate == false and .enable_hierarchical_cache == false and
  .reasoning_parser == "inkling" and .tool_call_parser == "inkling2" and
  .internal_states[0].effective_max_running_requests_per_dp == $running
' "$report/server-info.json" >/dev/null
jq -e '
  .internal_states[0].memory_usage
  | {full: .token_capacity, swa: .token_capacity_swa, startup_available}
' "$report/server-info.json"

python3 -B "$root/tests/openai_probe.py" --base-url "$base" --model "$alias" \
  --mode smoke --report "$report/smoke.json" > "$report/smoke.stdout"
jq -e '.ok and .result.plain.ok and .result.reasoning.ok and .result.tools.ok' \
  "$report/smoke.json" >/dev/null
python3 -B "$root/tests/openai_probe.py" --base-url "$base" --model "$alias" \
  --mode tools --report "$report/tools.json" > "$report/tools.stdout"
jq -e '.ok and .result.ok' "$report/tools.json" >/dev/null
echo 'Chat, separated reasoning and two-turn tools passed.'

if ! jq -e --argjson target "$((running * context))" \
  '.internal_states[0].memory_usage.token_capacity > $target' \
  "$report/server-info.json" >/dev/null; then
  echo "The GPU pool is too small for $running full contexts plus overhead." >&2
  exit 2
fi

status=0
timeout 40m python3 -B "$root/tests/long_c4_warm.py" --base-url "$base" --model "$alias" \
  --concurrency "$running" --target-tokens "$prompt" --output-tokens 2048 --require-full-batch \
  --report "$report/near-limit.json" > "$report/near-limit.stdout" 2> "$report/near-limit.stderr" || status=$?
if [[ -s "$report/near-limit.json" ]]; then
  jq '{
    checks, gauges,
    cold: (.cold | {all_recalled,batch_wall_s,all_prompt_tokens}),
    warm: (.warm | {batch_wall_s,wall_tok_s,median_tok_s})
  }' "$report/near-limit.json"
else
  cat "$report/near-limit.stderr"
fi
curl -fsS --max-time 10 "$base/metrics" > "$report/post-metrics.txt"
nvidia-smi --query-gpu=index,memory.free --format=csv > "$report/post-gpu.csv"
exit "$status"
