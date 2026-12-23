# Inkling-2-Small on four H200s alongside DeepSeek

`pratt-high-fast` serves Inkling-2-Small on GPUs **4–7**, bound to a LAN
IPv4 address on port **8013**. The active `400k` profile has **409,600 tokens
including output** and **six active slots**. DeepSeek runs independently on
GPUs **0–3** at `8012/pratt-high`, with the same context limit and 16 active
slots. The profiles use separate containers and pinned SGLang images.

Inkling was ready at 15:01:22 UTC on 2026-12-23, about 10 min 28 s after startup.
It uses TP4/EP4, native NVFP4 checkpoint weights, BF16 KV, plain decode,
FA4, 128-token pages, 4,096-token prefill chunks and static memory fraction
0.90. The service is a detached Docker container; boot still requires
starting it separately.

## Measured capacity

| Profile | Context limit / active slots | Tokens per warmed request, including output | Cold batch wall | Warm output tok/s: aggregate / median request | Peak full GPU KV usage |
| --- | --- | --- | ---: | ---: | ---: |
| `400k` (active) | 409,600 / 6 | 409,278–409,284 | 185.79 s | 446.6 / 75.7 | 96.5% |
| `256k` (rollback) | 262,144 / 8 | 261,798–261,804 | 144.25 s | 596.4 / 75.3 | 82.3% |

Both allocate **2,544,640 full GPU KV slots** and **254,464 sliding-window
slots**. Six full 409,600-token contexts require 2,457,600 slots, leaving
87,040 before overhead. All independent cold prompts recalled all three
markers. Each warmed request generated 2,048 tokens while the scheduler
observed all six or eight active together, with zero warm queueing or
retractions and no host-cache hits. Chat, separated reasoning and two-turn
tools passed. The post-test free HBM minimum was about 10.2 GiB per Inkling
rank in both profiles.

These were synthetic capacity tests on the shared host. They did not measure
both models under simultaneous benchmark load, sustained coding quality,
or the exact per-request context boundary. The LAN listener was verified from
the host itself. See the [400K evidence](../evidence/inkling2-small-tp4-c6-400k-20261223.json)
and [256K evidence](../evidence/inkling2-small-tp4-c8-256k-20261223.json).

## Stage and launch

Requirements: Linux x86-64, Docker with the NVIDIA Container Toolkit,
four free H200s at indices 4–7, a CUDA 13.0-compatible driver, Python 3 and
`jq`. The local checkpoint occupies about 394 GB. The
[SGLang Small cookbook](https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small)
uses eight H200s; the four-H200 results on this node use the launch flags below.

From the repository root, set `INKLING_HOST` to the server's LAN address.
The example reads the first IPv4 address of this node's `bond0`; adjust the
interface and cache path for the host. The checkpoint mount is read-only
during inference. The `hf` command is provided by the Hugging Face CLI.

```bash
export INKLING_HOST="$(ip -4 -o addr show dev bond0 scope global | awk 'NR==1 {split($4,a,"/"); print a[1]}')"
export INKLING_CACHE=/raid/advtech/cache/huggingface
docker pull lmsysorg/sglang@sha256:121d70faa8b6c454f0b565205ca10ec1e3c12fa8e76c2f4395a13dadf21bbb11
HF_HOME="$INKLING_CACHE" hf download thinkingmachines/Inkling-2-Small \
  --revision 885d78bfca61a7e9a498e33cfa7ad35850533b8c
bash scripts/run_inkling2_small.sh check 400k
bash scripts/run_inkling2_small.sh run 400k
```

The launcher checks the 24 target shard sizes in aggregate and refuses to
start if port 8013 is already listening or GPUs 4–7 are occupied.
Startup took about 10–11 minutes in the measured launches. Once ready:

```bash
curl -fsS "http://$INKLING_HOST:8013/v1/models"
# Run once on an idle model; this makes six large synthetic requests.
bash scripts/validate_inkling2_small.sh 400k
```

The client base URL is `http://<server-lan-ip>:8013/v1`, model `pratt-high-fast`.
For direct LAN access, allow TCP 8013 from the intended LAN subnet in the host
firewall if necessary. This endpoint listens on the chosen address and uses
plain HTTP without an engine API key. Verify `/v1/models` from a LAN client.

## Rollback

Drain Inkling before restarting it. On the measured node the exact 256K
container is stopped under `sglang-inkling2-small-256k-rollback`. If those
containers exist and the backup name is free, restore it without changing
DeepSeek:

```bash
docker stop -t 30 sglang-inkling2-small &&
docker rename sglang-inkling2-small sglang-inkling2-small-400k-stopped &&
docker rename sglang-inkling2-small-256k-rollback sglang-inkling2-small &&
docker start sglang-inkling2-small
```

For a fresh 256K rollback profile with no container already using the service
name, run `bash scripts/run_inkling2_small.sh run 256k`. After readiness,
`bash scripts/validate_inkling2_small.sh 256k` checks that profile.
Stop Inkling before starting a rollback model that needs all eight GPUs.
