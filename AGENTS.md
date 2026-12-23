# AGENTS.md — H200 inference node

This file adds project-specific instructions to the global
`$HOME/AGENTS.md`. Read the global file first.

## Scope

This repository documents DeepSeek-V4.1-Flash on the H200 node with DSpark,
Engram host tables and HiCache. The Flash-1214 production unit serves
**8012 / pratt-high** on four GPUs. The isolated Flash-1214 trial verified
409,600 context and 16 simultaneous near-limit decodes before promotion.
The eight-GPU Flash-1214 unit is the exact rollback. Verify service state before
describing it as live. See `docs/FLASH_1214_TP4_TEST.md` and `docs/HANDOFF.md`.

Inkling-2-Small runs separately on GPUs 4–7 as `8013/pratt-high-fast` with
409,600 tokens and six active slots. Its launcher, validation and 256K rollback
are documented in `docs/INKLING2_SMALL_TP4.md`. Drain and stop Inkling before
starting any engine that uses all eight GPUs.

The validated GLM-5.3 service and its rollback path must be preserved. Do not
change `/etc/systemd/system/sglang-glm53.service` or the public alias as a side
effect of work in this repository.

Flash-1017 phase 2b is the historical scheduler baseline. Flash-1214 retained
its `context_length=409600`, `--prefill-decode-interval 16`,
`--chunked-prefill-size 4096` and default tails. See `docs/RESULTS.md` and
`docs/SCHEDULER_OVERLAP_TEST.md` for the historical phase tests.

**When resuming after a restart, read `docs/HANDOFF.md` first.** It records the
live unit state, phase 2b evidence, the separate tails runbook, rollback, and
the exact constraints for the next session. The public-facing recipe is
`README.md`; keep operational chronology out of it.

## Git repository

- Remote: `https://github.com/tedngai/H200-Node-Config.git`
- Public recipe branch: **`main`**. The former GLM-5.3 `main` history is
  preserved on the `glm53-main-archive` branch.
- The `dsv41-flash-1017` branch remains as the development/history branch.
- Commit all project changes before pushing. Keep the working tree clean.
- The installed unit is `/etc/systemd/system/sglang-dsv41.service`; the
  committed source of truth is
  `configs/systemd/candidates/sglang-dsv41-1214-tp4-8012-pratt-high.service`.
  Verify they match. The exact TP8 rollback is
  `configs/systemd/candidates/sglang-dsv41-1214-8012-pratt-high.service`.
  The historical Flash-1017 rollback is
  `configs/systemd/candidates/sglang-dsv41-8012-pratt-high-mr16-nodelay-ctx409600-overlap2b-production.service`,
  and the 8013 phase 1/mr16 units are historical test endpoints. Record any
  intentional divergence.

## GitHub credentials

A GitHub personal access token for account **`tedngai`** is stored outside this
repository at:

```text
$HOME/glm53-inference/.env
```

The variable name is:

```text
GITHUB_PAT
```

The `.env` file is outside this repository, is ignored and untracked in
`glm53-inference`, and must stay that way.

**Never** print, log, copy, commit, or place the token value on a command line
or in a tracked file. Do not add it to this repository, `.git/config`, a remote
URL, shell history, or an evidence file. Read it only inside a process that
needs it for authentication.

## Push procedure

Run from this repository. This uses a temporary `GIT_ASKPASS` helper, keeps the
token out of argv and git config, and removes the helper on exit.

```bash
cd "$HOME/dsv41-flash-inference"

set -eu
set +x

ENV_FILE="$HOME/glm53-inference/.env"
[ -f "$ENV_FILE" ] || { echo "missing $ENV_FILE"; exit 1; }

set -a
. "$ENV_FILE"
set +a
[ -n "${GITHUB_PAT:-}" ] || { echo "GITHUB_PAT is empty"; exit 1; }

ASKPASS=$(mktemp /tmp/opencode/git-askpass.XXXXXX)
chmod 700 "$ASKPASS"
cat >"$ASKPASS" <<'EOF'
#!/bin/sh
case "$1" in
  Username*) printf '%s\n' "tedngai" ;;
  Password*) printf '%s\n' "$GITHUB_PAT" ;;
  *) exit 1 ;;
esac
EOF
trap 'rm -f "$ASKPASS"' EXIT

GIT_ASKPASS="$ASKPASS" GIT_TERMINAL_PROMPT=0 \
  git push origin dsv41-flash-1017
GIT_ASKPASS="$ASKPASS" GIT_TERMINAL_PROMPT=0 \
  git push origin dsv41-flash-1017:main
```

The initial promotion of the unrelated DSV4 history required a one-time
`--force-with-lease`; after that, `main` and `dsv41-flash-1017` should point at
the same commit and the command above is a fast-forward. Verify:

```bash
git status --short --branch
git ls-remote --heads origin main dsv41-flash-1017
```

If authentication fails, report the error but do not print the token. Do not
retry by putting the token in the URL or in git config.

## Validation and operational notes

- Use `python3 -m py_compile` on changed test scripts before committing.
- Keep `docs/` and `README.md` consistent with measured results.
- The production service is boot-enabled and uses bounded
  `Restart=on-failure`. The user runs privileged install, enable, stop and
  restart commands.
- Record effective flags, startup time, memory headroom, errors and the
  distinction between cold prefill, GPU-cached reuse, host-cache restoration
  and decode.
- Do not run privileged install/restart commands; the user runs those.
- Do not claim sustained production load or broad coding quality from the
  scoped tests in this repository.
