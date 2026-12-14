# DeepSeek-V4.1-Flash-1214 upgrade

**Status (2026-12-14 UTC):** DeepSeek-V4.1-Flash-1214 is live on
`8012/pratt-high`. The operator restarted at 13:49:11 UTC; the service
logged readiness at 13:59:24 UTC, about 10 min 12 s later. Local chat,
separated reasoning, a tool round trip, a streamed two-tool round trip and
cold retrieval with a 407,959-token prompt passed. See [results](RESULTS.md)
for the runtime checks.

## What changes

- [Official 1214 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214),
  pinned at `8108c1f477ea07125394e8be834696f6f9b13cfe`. All 48 shards changed
  relative to 1017; they total 510,296,712,944 bytes. The published model config,
  precision, tokenizer files and set of indexed tensor names match 1017.
  The download completed in 7 min 46 s. All shards matched the pinned Hub
  sizes and cache object IDs, all 96,085 tensor headers matched the index and
  the 1017 shapes and dtypes, and SGLang found the complete snapshot offline.
- The unit uses the existing pinned SGLang image and starts from the staged
  Hugging Face cache (`HF_HUB_OFFLINE=1`). It preserves `8012/pratt-high`,
  409,600 tokens including output, 16 active slots, TP8/EP8, native DSpark
  block size 5 and HiCache.
- The existing SGLang build uses its bundled V4.1 encoder. A CPU comparison
  with the 1214 reference matched ordinary chat and matched a two-tool
  continuation when given the same reasoning budget. SGLang's parser decoded
  both calls from a reference response in streaming and non-streaming mode.
  The installed encoder maps `high` to 50 (the reference uses 75) and treats
  literal control-token strings in request text differently. This is a
  checkpoint upgrade with the existing API behavior. It has no claim of full
  parity with DeepSeek's new reference encoder.

## Cutover (operator runs the privileged commands)

Both models need the same eight GPUs; schedule an outage. 1017 took
9 min 26 s to start after the last rollback.
Budget roughly 10 minutes for the new start; its actual startup time is unknown.
Existing in-memory KV/HiCache prefixes are cold after a restart.

From `/home/advtech/dsv41-flash-inference`, check the pinned snapshot and that
the installed unit is still the exact 1017 rollback. The last check is the live
queue; run it immediately before the restart, during a window with no new work.

```bash
cd /home/advtech/dsv41-flash-inference
(
  set -eu
  live=/etc/systemd/system/sglang-dsv41.service
  rollback=configs/systemd/candidates/sglang-dsv41-8012-pratt-high-mr16-nodelay-ctx409600-overlap2b-production.service
  candidate=configs/systemd/candidates/sglang-dsv41-1214-8012-pratt-high.service
  cmp "$rollback" "$live"
  python3 - <<'PY'
import json
from pathlib import Path

snapshot = (
    Path("/raid/advtech/cache/huggingface/hub")
    / "models--deepseek-ai--DeepSeek-V4.1-Flash-1214"
    / "snapshots"
    / "8108c1f477ea07125394e8be834696f6f9b13cfe"
)
for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
    if (snapshot / name).stat().st_size == 0:
        raise SystemExit(f"Cache file is empty: {name}")
index = json.loads((snapshot / "model.safetensors.index.json").read_text())
files = set(index["weight_map"].values())
sizes = [(snapshot / name).stat().st_size for name in files]
if len(sizes) != 48 or min(sizes) <= 0 or sum(sizes) != 510_296_712_944:
    raise SystemExit("1214 checkpoint is incomplete; wait for staging")
print("1214 snapshot: all 48 indexed shards present; byte total verified")
PY
  sudo -v
  metrics=$(curl -fsS --max-time 10 http://127.0.0.1:8012/metrics)
  printf '%s\n' "$metrics" | awk '
    /^sglang:num_running_reqs\{/ { running++; if ($NF != 0) busy = 1 }
    /^sglang:num_queue_reqs\{/ { queued++; if ($NF != 0) busy = 1 }
    END { exit !(running && queued && !busy) }
  ' || { echo "Engine is busy or request metrics are unavailable; no restart"; exit 1; }
  sudo install -o root -g root -m 0644 "$candidate" "$live"
  sudo systemctl daemon-reload
  sudo systemctl restart sglang-dsv41.service
)
```

## Verify after readiness

Follow startup with `journalctl -fu sglang-dsv41.service`. After the ready
log, confirm `/server_info` reports the 1214 revision, `DSPARK`, HiCache,
409,600 context, 16 active slots, `deepseek-v41` reasoning and `deepseekv41`
tools, and `/v1/models` still advertises `pratt-high`.

```bash
python3 tests/openai_probe.py --base-url http://127.0.0.1:8012 --model pratt-high --mode smoke
python3 tests/openai_probe.py --base-url http://127.0.0.1:8012 --model pratt-high --mode tools
```

Check the per-probe `ok` values in the JSON; the CLI exit code only proves a
response was obtained. Before concluding the upgrade is sound for agent use,
check one streamed parallel tool-call round trip and one idle near-limit
retrieval (`--mode long --prompt-tokens 408000`), and record runtime errors,
headroom and response times.

## Rollback to the verified 1017 unit

The previous unit matches the installed 1017 unit byte-for-byte (SHA-256
`ef89ec375d118ac7aad2d5b8cb9cec2acf152a7b179e05f2e9641c1c9249bf41`).
Its image and weights remain in the original cache. If the new service is
responding, drain it before rollback.

```bash
sudo install -o root -g root -m 0644 \
  /home/advtech/dsv41-flash-inference/configs/systemd/candidates/sglang-dsv41-8012-pratt-high-mr16-nodelay-ctx409600-overlap2b-production.service \
  /etc/systemd/system/sglang-dsv41.service &&
sudo systemctl daemon-reload &&
sudo systemctl reset-failed sglang-dsv41.service &&
sudo systemctl restart sglang-dsv41.service
```
