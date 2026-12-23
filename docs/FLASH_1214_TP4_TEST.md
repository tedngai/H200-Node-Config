# Flash-1214 four-H200 trial

**2026-12-23 UTC: the pilot is ready; concurrent inference results pending.**
The pilot uses GPUs 0–3 (NVLink, same NUMA node) and listens on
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

## Run during the maintenance window

The operator checks that `sglang:num_running_reqs` and `sglang:num_queue_reqs`
are zero immediately before stopping traffic and running
`sudo systemctl stop sglang-dsv41.service`. `8012` remains unavailable for
the startup, benchmark and rollback. The historical eight-GPU cold c16 run took
~18 minutes by itself and the production restart took ~10 minutes; budget an
hour for the trial, with four-GPU timings still unknown.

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

Save the pilot logs before teardown. Once the pilot is drained, stop it with
`docker stop -t 120 dsv41-flash-1214-tp4`. The operator then runs
`sudo systemctl start sglang-dsv41.service` using the already-installed TP8
unit. Verify `8012/pratt-high` and the TP8 profile after it becomes ready;
the in-memory caches start cold after restart.
