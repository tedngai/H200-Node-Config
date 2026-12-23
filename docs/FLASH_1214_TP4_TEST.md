# Flash-1214 four-H200 trial

**2026-12-23 UTC: four H200s passed the scoped capacity test for 16
simultaneous near-limit decodes.** The pilot used GPUs 0–3 (NVLink, same NUMA
node) and listened on
`127.0.0.1:8013/pratt-high`. The installed production unit and image match the
verified eight-GPU baseline. The pilot keeps the same checkpoint, SGLang build,
FP8 KV, DSpark, HiCache, private host Engram, 0.80 static memory fraction,
409,600-token context including output, and 16 active slots. The model layout
changes from TP8/EP8 to TP4/EP4.

## Read-only capacity check

| Input | Verified value from the TP8/EP8 engine |
| --- | ---: |
| HBM per H200 | 143,771 MiB |
| Target weights per rank | 37.77 GiB |
| DSpark weights per rank | 1.15 GiB |
| Full GPU KV slots in the one shared pool | 45,075,200 |
| GPU pages | 256 full tokens |
| SWA pool | 51,712 slots |
| Engine's incremental KV budget per full slot | 1,670.75 bytes per rank |

16 × 409,600 requires **6,553,600 full slots**, plus room for speculative and
scheduler overhead. Holding the current budget formula, cache cost and SWA
reservation fixed, doubling both measured weight allocations per rank reduces
the full pool by ~25.01M slots to **~20.06M** (3.06× the requirement). An extra
10 GiB per rank would leave ~13.64M. This extrapolation does not measure TP4
load-time transients, graph capture, allocator headroom or throughput. SWA is
sized separately from admission and prefill settings. HiCache holds reusable
host prefixes and is excluded from the GPU calculation.

The pinned image accepted the TP4/EP4 flags in a parser/configuration check on
the H200 host. As on TP8, its offline tokenizer-only probe for automatic
parser selection fell back to the architecture and selected `deepseek-v41` /
`deepseekv41`. The pinned tokenizer itself loaded offline; four generated
407k test prompts calibrated to 406,961–406,967 raw tokens in a CPU check.

## Measured startup

The container started at **13:01:15 UTC**, and SGLang logged ready at
**13:10:40 UTC** (~9 min 25 s). `/server_info`, `/v1/models` and scheduler
metrics verified TP4/EP4 on GPUs 0–3, 409,600 context and 16 effective slots
with truncation disabled. The shared GPU pool has **22,085,120 full slots**
(3.37× 16 full contexts before overhead) and **51,712 SWA slots**. HiCache
reported **44,170,240** host slots. Rank 0 loaded 72.61 GiB target and 2.09 GiB
draft weights. The first post-ready sample showed at least **22,895 MiB free**
on each participating GPU and zero allocated memory on GPUs 4–7. See
[`startup evidence`](../evidence/flash-1214-tp4-startup-20261223.json).

## Measured 16-request load

| Check | Result |
| --- | --- |
| Independent cold recall | 16/16 prompts, 406,962–406,971 tokens; zero cached tokens at ingress |
| Cold batch wall time | 1,185.57 s (~19 min 46 s); completions staggered |
| Warm output | All 16 produced 2,048 tokens, for 409,010–409,019 total tokens per request |
| Warm batch wall rate | **591.1 tok/s aggregate**, **41.0 tok/s median per request** |
| Actual warm concurrency | 48 samples at 16 running / 0 queued; one transient queued during admission |
| Peak GPU KV occupancy | 6,536,704 full slots (~29.6%); SWA peaked at ~24.8% |
| Stability | 0 retractions across all 32 long requests, no OOM or CUDA/NCCL errors; ≥13,553 MiB free HBM sampled |

Fifteen replays used 406,528 GPU-cached tokens and loaded one 256-token page from
HiCache; the other used 406,784 GPU-cached tokens and zero host tokens.
The original report exited 1 solely because its optional check demanded a
strictly GPU-only replay. Logs and metrics still show all 16 decoding together
with more than 6.53M GPU slots in use. Chat, separated reasoning, tools and tool
continuation passed before and after load. The run confirms near-limit capacity;
it is one synthetic workload, without a matched TP8 performance comparison or
proof of 16 simultaneous cold prefills. See
[`C16 evidence`](../evidence/flash-1214-tp4-c16-20261223.json).

## Run during the maintenance window

The operator checks that `sglang:num_running_reqs` and `sglang:num_queue_reqs`
are zero immediately before stopping traffic and running
`sudo systemctl stop sglang-dsv41.service`. `8012` remains unavailable for
the startup, benchmark and rollback. Budget about an hour. This pilot took
~9 min 25 s to start, ~22 minutes to test and less than a minute to stop.
The earlier eight-GPU production start took ~10 minutes.

From `/home/advtech/dsv41-flash-inference`, launch the pilot:

```bash
bash scripts/run_flash_1214_tp4.sh run
docker logs -f dsv41-flash-1214-tp4
```

Once ready, record `/server_info`, `/v1/models`, memory headroom and GPU process
placement. Require world size 4, TP4/EP4, compatible parsers, the pinned
revision, 409,600 without auto-truncation, 16 effective slots and a full pool
above 6,553,600 with space for allocation overhead. Record the separate SWA
pool. Run API smoke first, then the near-limit batch, one test at a time:

```bash
base=http://127.0.0.1:8013
model=pratt-high
report=$(mktemp -d /tmp/opencode/dsv41-tp4.XXXXXX)
python3 -B tests/openai_probe.py --base-url "$base" --model "$model" --mode smoke --report "$report/smoke.json"
python3 -B tests/openai_probe.py --base-url "$base" --model "$model" --mode tools --report "$report/tools.json"
python3 -B tests/long_c4_warm.py --base-url "$base" --model "$model" \
  --concurrency 16 --target-tokens 407000 --output-tokens 2048 \
  --require-full-batch --report "$report/near-limit-c16.json"
```

Check the actual smoke/tool responses; the probe's top-level `ok` can just mean
an HTTP response was obtained. The C16 test requires cold recall from all 16
independent prefixes and 2,048 actual output tokens per warm request, near-full
GPU cache reuse, no host-cache hits on replay, at least two samples with all
16 active and none queued, and zero sampled retractions. Record client wall
time and throughput, peak full/SWA usage, and free HBM. Review logs for OOM,
CUDA faults and retractions. Cold batch latency and warmed simultaneous decode
are separate results. Run the smoke/tool probes again after load.

## Restore production

The pilot was drained and stopped at 13:33:32 UTC. The operator started the
unchanged eight-GPU production unit, and the container started with the pinned
image at 13:43:01 UTC. It was loading at the last check.

Save the pilot logs before teardown. Once the pilot is drained, stop it with
`docker stop -t 120 dsv41-flash-1214-tp4`. The operator then runs
`sudo systemctl start sglang-dsv41.service` using the already-installed TP8
unit. Verify `8012/pratt-high` and the TP8 profile after it becomes ready;
the in-memory caches start cold after restart.

## Promote the four-GPU configuration

**Live since 2026-12-23 14:02:13 UTC.** The container started at 13:53:02 UTC
and reached readiness in ~9 min 10 s, with zero automatic restarts. The
installed unit matches the candidate. `/server_info` confirmed TP4/EP4,
22,085,120 full GPU KV slots, 51,712 SWA slots, 409,600 context and 16 active
requests. HiCache reports 44,170,240 host slots. Production chat, separated
reasoning and two-turn tools passed on `8012/pratt-high`. GPUs 4–7 were free.
The long-context C16 benchmark was run on the isolated pilot.

The operator approved TP4/EP4 for production on 2026-12-23. The candidate
changes only GPU visibility and TP/EP degrees (plus the description) from the
exact TP8 production unit. It retains its boot policy, pinned checkpoint and
image, HiCache, DSpark, 409,600 context, and 16 active requests on
`8012/pratt-high`. Systemd verification confirmed that the device list is
passed to Docker as one quoted argument. Budget about 10 minutes of
unavailability for the restart and expect a cold cache.

Pause incoming traffic for the cutover. The operator runs:

```bash
(
  set -euo pipefail
  cd /home/advtech/dsv41-flash-inference
  units=configs/systemd/candidates
  unit=/etc/systemd/system/sglang-dsv41.service
  sudo -v
  cmp "$units/sglang-dsv41-1214-8012-pratt-high.service" "$unit"
  # A server that is still starting may have no listener or request gauges.
  listeners=$(ss -H -ltn '( sport = :8012 )')
  if [[ -n "$listeners" ]]; then
    curl -fsS --max-time 10 http://127.0.0.1:8012/metrics | awk '
      /^sglang:num_running_reqs\{/ { running++; if ($NF != 0) busy = 1 }
      /^sglang:num_queue_reqs\{/ { queued++; if ($NF != 0) busy = 1 }
      END { exit !(running && queued && !busy) }
    ' || { echo "Engine is busy or metrics are unavailable; no restart"; exit 1; }
  fi
  sudo install -o root -g root -m 0644 \
    "$units/sglang-dsv41-1214-tp4-8012-pratt-high.service" "$unit"
  sudo systemctl daemon-reload
  sudo systemctl restart sglang-dsv41.service
)
```

Verify the installed candidate, Docker device IDs, `/v1/models` and
`/server_info` (TP4/EP4, 409,600 context, 16 effective active slots and the
full/SWA pools). Run the local `openai_probe.py` smoke and tools checks against
`http://127.0.0.1:8012` before resuming traffic.

**Exact rollback:** after draining traffic, stop
[Inkling-2-Small](INKLING2_SMALL_TP4.md) if it is running, then reinstall the
fixed TP8 unit, reload and restart:

```bash
sudo install -o root -g root -m 0644 \
  /home/advtech/dsv41-flash-inference/configs/systemd/candidates/sglang-dsv41-1214-8012-pratt-high.service \
  /etc/systemd/system/sglang-dsv41.service &&
sudo systemctl daemon-reload &&
sudo systemctl reset-failed sglang-dsv41.service &&
sudo systemctl restart sglang-dsv41.service
```
