# Harbor RL Training with AReaL

Train language models on any [Harbor](https://github.com/harbor-framework/harbor) task
or dataset (e.g. Terminal-Bench 1.0/2.0, `terminal-bench-sample@2.0`, or local
`harbor-cookbook` recipes) using AReaL's proxy-based GRPO/PPO stack — with **zero edits
to core `areal/`**.

![Harbor trial with a host-side Camel agent, Docker shell, task tests and GRPO update](harbor_sandbox.svg)

For each sample in the
[Terminal-Bench 1.0 recipe](configs/tbench1_grpo_qwen35_4b_1gpu.yaml),
[`HarborAgentWorkflow.run()`](workflow.py) calls `Trial.create()` and `trial.run()`. The
[Camel agent](camel_harbor_agent.py) runs on the host. It executes shell commands in the
trial's Docker sandbox via `environment.exec()` and includes the output in the next
model request through the AReaL proxy.

After the last turn, `tests/test.sh` grades the files in the same sandbox before Harbor
removes it. AReaL pairs the reward with the token IDs and logprobs recorded by the proxy
and trains on groups with mixed rewards.

## Historical RL Training Curve (`Qwen/Qwen3.5-4B` on Terminal-Bench 1.0, 1× H100)

The plot below records a **historical 25-step Dr. GRPO run**
(`tbench1_grpo_qwen35_4b_1gpu.yaml`, run prior to the post-review grading/admission
hardening commits) trained on 41 non-core Terminal-Bench 1.0 easy tasks with pure binary
`all_passed` reward and evaluated every 5 updates on 10 strictly disjoint held-out
`terminal-bench-core==0.1.1` tasks (3 independent repeats per checkpoint = 30 eval
rollouts/checkpoint, `0` collapse warnings, `0` OOMs, `0` Docker subnet errors):

![AReaL + Harbor 25-step Dr. GRPO held-out core eval and training curve](harbor_tbench_reward.png)

- **Top panel (Held-Out Core Eval):** Fixed 10-task `terminal-bench-core==0.1.1`
  `pass@1 ± SE` (blue, across 3 repeats; verified `10 × 3 = 30/30` distinct sessions at
  every checkpoint so `equal_task_pass1 == pooled_pass1`) and diagnostic `pass_ratio`
  (orange) at RL Updates `0, 5, 10, 15, 20, 25`. Pass counts progressed as
  **`12, 11, 17, 17, 14, 16 / 30`**: held-out `pass@1` rose from `40.0% ± 10.0 pp`
  (Update 0) to a peak of **`56.7%`** (Updates 10 & 15) and finished at
  **`53.3% ± 6.7 pp`** (Update 25, **`+13.3 pp`**), while held-out tasks solved (`≥1/3`)
  rose from `6/10` to **`8/10`** and eval mean turns dropped monotonically
  (`22.80 → 19.53`).
- **Middle panel (Exported Training Rollouts):** Per-version diagnostic
  `mean pass_ratio`, effective optimizer `reward=1.0` rate, and pre-override verifier
  `all_passed=1.0` rate across all **`1,876` exported training rows** (`1,936` requested
  slots across `242` submitted groups; `60` absent slots from `56` verifier timeouts and
  `4` cancellations; `100` accepted mixed-reward groups containing `800` requested slots
  and **`778` exported rows**, with `19` updates exporting `32` rows and `6` updates
  exporting `25–31` rows; `121` all-zero and `21` all-one groups rejected by
  `filter_mixed_reward_group`). Proxy context-window warnings occurred on `128` exported
  training sessions and `2` evaluation sessions, flipping `5` training passes to
  `reward=0.0` (all inside accepted groups: total exported passes `508 → 503`,
  accepted-group passes `340 → 335`; `0` group-admission flips) and `0` evaluation
  scores.
- **Bottom panel (Rollout Health):** Mean turns per episode (~15–23 turns, healthy
  multi-step execution) and degenerate (repetitive or malformed `<tool_call>`) rollout
  rate (`0–22%`, well below collapse thresholds).
- **Historical archive caveat (single-test rows):** In the archived run prior to the
  strict `TB1PassRatioVerifier` hardening below, `38` zero-score training rows (on 6
  multi-test tasks; `7` in `4` accepted groups, all remaining mixed if excluded) and `8`
  zero-score eval rows on `grid-pattern-transform` (updates `0, 10, 15, 20, 25`)
  recorded `total_tests=1, passed=0`. Because `keep_trial_artifacts: failed` removed
  0-reward trial directories, the archive cannot distinguish pytest collection failures
  (which still write `reward.txt = 0`) from missing reward files converted by the older
  verifier. The current `TB1PassRatioVerifier` propagates missing or empty reward file
  errors. `HarborAgentWorkflow.run` rejects those samples with
  `EpisodeOutcome(status="env_error")` and preserves measured zero grades.

______________________________________________________________________

## How It Works (Implementation Details)

Rather than rewriting Harbor tasks, agents, or verifiers into a separate RL gym, this
integration runs Harbor's production `Trial` and `Verifier` directly inside AReaL's
**OpenAI/Anthropic proxy workflow** (`OpenAIProxyWorkflow`), preserving 1:1 train/eval
parity while capturing exact token IDs and behavior logprobs.

### End-to-End Architecture

```
train.py (HarborPPOConfig + fail-fast validate_harbor_runtime_config)
  ├── dataset.py: discover_local_tasks / download_registry_tasks / load_manifest_ordered_tasks
  │               + optional prebuild_docker_images ──▶ HF Dataset (train / valid)
  └── PPOTrainer (FSDP2 actor + SGLang rollout engine, shared GPU 0 via disk weight sync)
        │
  RolloutController (async + max_head_offpolicyness=0)
        │
  GroupedRolloutWorkflow (group_size = G, optional dynamic filter: filter_mixed_reward_group)
        │
  OpenAIProxyWorkflow (inline mode, per-episode session API key)
        ├──▶ ProxyRolloutServer (FastAPI) ◀──▶ SGLang (token IDs + logprobs + weight version)
        └──▶ HarborAgentWorkflow.run(data, base_url, api_key, session_id)
                  ├── loop-wide _LOOP_SEMAPHORES (caps global concurrent Docker trials)
                  └── Harbor Trial
                        ├── Agent: ProxyTerminus2 / MiniSweAgent / CamelHarborAgent
                        ├── Environment: Docker container (auto-deleted per trial)
                        └── Verifier: standard reward.txt/reward.json or TB1PassRatioVerifier
```

### 1. Entrypoint & Dataset Ingestion (`ppo_config.py`, `config.py`, `dataset.py`, `train.py`)

- **Config extension without core edits (`ppo_config.py`, `config.py`):**
  `HarborPPOConfig` subclasses `areal.api.cli_args.PPOConfig` in its own importable
  module (so AReaL's RPC workers can deserialize it cleanly when launched via
  `python3 examples/harbor/train.py`). It adds `harbor: HarborConfig` plus
  `should_accept_fn` / `should_accept_kwargs` for dynamic group filtering.
- **Task discovery (`dataset.py`):**
  - `discover_local_tasks` recursively scans any directory containing `task.toml` files
    (or a single task folder).
  - `download_registry_tasks` fetches versioned Harbor Registry datasets (e.g.
    `terminal-bench-sample@2.0`, `terminal-bench@2.0`).
  - `load_manifest_ordered_tasks` preserves exact Parquet/JSONL row ordering, canonical
    `source_task_id` before any manifest alias overwrites `task_id`, and per-task
    `parser_name` metadata. With `drop_last=true`, the training set must fill a batch.
    If a manifest is shorter, lower `train_dataset.batch_size` or set
    `harbor.min_train_items` to at least the batch size to allow cyclic padding. The
    check runs before Docker prebuilds and worker allocation.
  - `train.py` enforces canonical task-identity disjointness
    (`check_train_eval_overlap`, checking resolved paths, `source_task_id`, and
    `task_id` independently across `harbor.eval_dataset_source` and
    `valid_dataset.path`), splits on canonical task identity groups in
    `split_task_records`, rejects `filter_mixed_reward_group` with `n_samples < 2`, and
    optionally pre-builds local Docker / Compose images (`prebuild_docker_images`)
    before `PPOTrainer` starts.
- **Startup guardrails & stall watchdog (`train.py`, `workflow.py`):** Before launching
  workers, `train.py` mints an ephemeral inline `admin_api_key` if left at the default,
  runs `validate_harbor_runtime_config` (verifying `environment_type`, agent class
  resolution, rejecting reserved credentials and endpoints in `harbor.agent_env`, Tier
  2b networking, and sampling temperature forwarding), installs a `prepare_batch`-scoped
  `CollectionStallWatchdog` (polling local `staleness_manager.get_stats().accepted` with
  a monotonic clock, excluding eval and weight updates), and forwards separate
  `workflow_kwargs` (`config.gconfig`) and `eval_workflow_kwargs`
  (`config.eval_gconfig`) to `PPOTrainer.train()`.

### 2. Proxy-Isolated Rollout Execution & Credential Scoping (`workflow.py`)

AReaL automatically detects `HarborAgentWorkflow.run(self, data, **extra_kwargs)` and
wraps it in `OpenAIProxyWorkflow` (plus `GroupedRolloutWorkflow` when `n_samples > 1`):

- **Host-side credentials.** The built-in `terminus-2` recipe uses the example's
  `ProxyTerminus2` subclass. Like `CamelHarborAgent`, it passes an opaque
  `credential_ref` through Harbor's configuration. Only the host client resolves the
  per-session key. Terminus-2 copies its client options at construction so the key stays
  out of serialized options, ATIF trajectories and sandbox log uploads. The workflow
  releases each reference on return, error or cancellation. Custom host agents must
  declare and resolve a `credential_ref`. The launcher rejects conflicting credentials
  and endpoint overrides. The Terminus-2 adapter overrides Harbor's private `_init_llm`
  hook, so run the credential tests when upgrading Harbor.
- **Installed agents.** The in-container client needs the session key in
  `AgentConfig.env`. Use this mode only with trusted tasks and sandboxes. The workflow
  scrubs retained local artifacts, including files left when removal fails. Cleanup
  cannot protect files already copied elsewhere.
- **Reserved environment variables.** For both host and installed agents, omit
  `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_API_BASE`, `ANTHROPIC_API_KEY`,
  `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_BASE`, `ANTHROPIC_AUTH_TOKEN`, `CODEX_API_KEY`
  and `MSWEA_API_KEY` from `harbor.agent_env`, even when empty. The workflow supplies
  the proxy connection for each session. Other environment settings are preserved.
- **Proxy routes.** The inline worker accepts chat on `/v1/chat/completions`, OpenAI
  Responses on `/responses` and Anthropic Messages on `/v1/messages`.
  `resolve_proxy_endpoint` normalizes the base URL before each client appends its path.
  For installed agents in local Docker, the workflow rewrites loopback hosts to
  `container_proxy_host` or `gethostip()` and adds the resolved host to
  `AgentConfig.extra_allowed_hosts`. Remote installed agents require
  `harbor.proxy_public_base_url`.
- **Global Docker concurrency cap (`_LOOP_SEMAPHORES`):** Because AReaL instantiates one
  `HarborAgentWorkflow` per rollout group, an instance-local semaphore would allow
  `n_groups × max_concurrent_trials` containers at once and exhaust Docker's default
  31-bridge-network subnet pool. `HarborAgentWorkflow` stores semaphores in a
  `WeakKeyDictionary` keyed by the running event loop (`_LOOP_SEMAPHORES`), enforcing
  `harbor.max_concurrent_trials` globally across all concurrent groups and eval waves.
- **Shielded cleanup:** Wall-clock timeouts (`trial_timeout_sec`) and task cancellations
  run `asyncio.shield(trial._stop_agent_environment())` and clean up per-trial working
  directories according to `keep_trial_artifacts` (`none` / `failed` / `all`).

### 3. Multi-Turn Terminal Agent & Concat Token Export (`camel_harbor_agent.py`)

`CamelHarborAgent` subclasses Harbor's `BaseAgent` (Tier 1 host-side) to execute
multi-turn Linux tasks natively over Harbor's async `BaseEnvironment.exec()`:

- **4 persistent container shell tools:**
  - `shell_exec` (`id`, `command`, optional boolean `block` with safe string/bool
    coercion): blocking commands persist working directory across calls via
    `/tmp/.camel_harbor_sessions/<id>.cwd` and enforce `command_timeout_sec`;
    non-blocking calls (`block=false`) launch detached `tmux` (or `nohup`) sessions.
  - `shell_write_content_to_file` (`file_path`, `content`): base64-encoded atomic file
    writes inside the container (immune to shell quoting issues).
  - `shell_view` (`id`): reads the `tmux` pane or session log of a background command.
  - `shell_write_to_process` (`id`, `command`): sends input to a running `tmux` session
    or falls back to executing in that session's persisted cwd.
- **Tool timeouts.** When a blocking command exceeds `command_timeout_sec`, the agent
  can recover from the tool message. An earlier timeout raised by the environment marks
  a transport failure and invalidates the sample.
- **Clean vs. legacy prompt (`prompt_style`):** `prompt_style="clean"` (used in
  `tbench1_grpo_qwen35_4b_1gpu.yaml`) documents only the 4 real tools and their exact
  parameter schemas, avoiding Turn-1 `shell_view` wastes, `block=False` polling loops,
  and non-existent tool calls. `prompt_style="legacy_camel"` preserves byte-identical
  parity with `examples/terminal_bench/agent/prompts.py`.
- **Parse-error & context-overflow recovery:** Malformed JSON or XML `<tool_call>`
  blocks trigger up to `max_parse_errors` corrective user feedback turns; HTTP 400
  context-length errors break cleanly out of the loop so Harbor still runs the verifier
  on partial work, and full transcripts are saved to `camel_harbor_transcript.json`.
- **Prefix-monotonic `concat` export:** Pairing `enable_thinking: false` with
  `rollout.agent.export_style: concat` and `chat_template_type: concat` packs an entire
  multi-turn episode into a single sequence (with `loss_mask=1` only on assistant
  generation tokens), giving ~10× fewer training tokens per update than per-turn
  `individual` export. (For external agents that strip `reasoning_content` across turns,
  `harbor_1gpu.yaml` uses `chat_template_type: hf` and `export_style: individual`.)

### 4. Verifier, Failure Classification & Dynamic Filtering (`tb1_pass_ratio_verifier.py`, `workflow.py`)

- **TB1 grades.** The verifier clears stale files before grading. It validates JSON in
  Harbor's parsing hook before numeric coercion and uses the same parsed verdict
  throughout. Missing or empty files, JSON booleans, absent `reward` keys and nonbinary
  grades invalidate the sample. `all_passed` follows the binary grade. Test counts and
  `pass_ratio` are diagnostics unless dense shaping is explicitly enabled.
- **Which samples reach training.** The workflow returns `EpisodeOutcome(status="ok")`
  for measured grades, including zero and a valid grade after an agent timeout. It
  checks all attempted step verifications before accepting a multi-step aggregate.
  Missing step grades, invalid verifier results, infrastructure errors and
  `reward_valid=False` produce `EpisodeOutcome(status="env_error")`. The proxy can
  discard that slot even when it also reports a system error at session close. Healthy
  siblings can finish while the group still meets its minimum. Each such rejection
  contributes once to `harbor/disposition/system_failure_reject`. Cancellation and
  workflow contract errors propagate.
- **Artifact scores.** For verified `concat` episodes, the proxy's `artifact_reward`
  policy preserves the task grade when the final assistant reply has no visible text
  after tool use. A malformed final tool call still incurs a zero. Context overflow can
  also override a grade. The `individual` preset retains AReaL's standard response
  policy.
- **Fixed-batch dynamic filtering & two-layer liveness (`workflow.py`, `train.py`):**
  `tbench1_grpo_qwen35_4b_1gpu.yaml` keeps `dynamic_bs: false` (always collecting 4
  accepted mixed-reward groups per PPO update via `filter_mixed_reward_group`). To
  prevent indefinite collection loops without core `areal/` edits:
  1. Per-worker `WorkflowContractError` circuit breakers in `filter_mixed_reward_group`
     (`max_consecutive_rejections: 64`, scoped per `(run_key, pid)`) and
     `HarborAgentWorkflow.record_group_metrics` (`max_consecutive_unusable_groups: 32`,
     counting consecutive unpruned groups with too few surviving slots before
     filtering). A fresh run ID scopes counters across all workflow instances on the
     same worker. Usable groups reset the streak and evaluation is excluded.
  1. Driver-side `CollectionStallWatchdog` in `train.py`
     (`max_collection_stall_seconds: 1800.0`, armed strictly during `prepare_batch` and
     reset on every increment of local `staleness_manager.get_stats().accepted`),
     catching pruned groups, hung RPCs, and multi-worker stalls cleanly via
     `dispatcher.fail(...)`. *(Users who prefer variable batch sizes may alternatively
     pass `dynamic_bs=true` on the CLI.)*

### 5. Single-GPU 80 GB Memory Architecture (`harbor_1gpu.yaml`, `tbench1_grpo_qwen35_4b_1gpu.yaml`)

Both validated configs run `Qwen/Qwen3.5-4B` on **1× 80 GB GPU** with
`enable_offload: false` and no `colocation` scheduling strategy:

- **Static GPU 0 sharing:** SGLang and FSDP2 run as separate workers sharing GPU 0 with
  `rollout.max_head_offpolicyness: 0` (strict on-policy alternation) and
  `actor.weight_update_mode: disk` (avoiding duplicate-GPU NCCL conflicts).
- **Memory headroom (~74.2 GB peak on 80 GB H100):** `sglang.mem_fraction_static: 0.25`
  with `sglang.context_length: 24576` (> `gconfig.max_tokens: 20480` and
  `actor.mb_spec.max_tokens_per_mb: 20480`), paired with PyTorch FSDP2
  `offload_params: true` + `per_layer_optim_step: true` (per-layer streaming FP32 AdamW)
  and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Stable Dr. GRPO optimization (`tbench1_grpo_qwen35_4b_1gpu.yaml`):** `lr: 1.0e-6`,
  explicit integer `warmup_steps: 5` (avoiding `warmup_steps_proportion` ×
  `total_train_epochs` LR starvation), `weight_decay: 0.01`, `beta2: 0.95`, DAPO
  Clip-Higher (`eps_clip: 0.2`, `eps_clip_higher: 0.28`), token rejection sampling
  `[0.5, 5.0]`, group mean-only centering (`reward_norm.std_level: null`,
  `adv_norm: null`), `kl_ctl: 0.0`, and `dynamic_bs: false` collecting **4 accepted
  groups per update** (`batch_size: 4 × n_samples: 8 = 32` requested slots per update).

______________________________________________________________________

## Agent Execution Tiers & Networking

| Tier                     | Harbor Agent Type             | Examples                                          | Supported Sandboxes                 | Networking Behavior                                                                                                                    |
| :----------------------- | :---------------------------- | :------------------------------------------------ | :---------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------- |
| **Tier 1 (Recommended)** | Host-side `BaseAgent`         | `terminus-2`, `camel-harbor-agent`, custom agents | **All** (`docker`, `podman`, cloud) | Agent runs on the rollout worker and calls `ProxyRolloutServer` directly.                                                              |
| **Tier 2a**              | `BaseInstalledAgent` (local)  | `mini-swe-agent`, `claude-code`, `codex`, etc.    | Local `docker`, `podman`            | Loopback proxy URLs are rewritten to a container-reachable host IP (`harbor.container_proxy_host`) and added to `extra_allowed_hosts`. |
| **Tier 2b**              | `BaseInstalledAgent` (remote) | Same as Tier 2a                                   | Remote cloud sandboxes              | Requires `harbor.proxy_public_base_url` (externally reachable proxy/gateway); otherwise fails fast at startup.                         |

______________________________________________________________________

## Prerequisites & Runtime Notes

1. A working AReaL installation (`uv sync --extra cuda`) or the official runtime image
   (`ghcr.io/areal-project/areal-runtime:dev-sglang`).
1. Install the example-scoped Harbor dependencies into the same Python environment
   (validated with `harbor==0.27.0`, `httpx==0.28.1`, `sglang==0.5.20`,
   `transformers==5.12.1`, `torch==2.13.0+cu130`):

```bash
uv pip install -e examples/harbor
```

3. **Docker-out-of-Docker (when running AReaL inside a GPU container):**
   - Launch with
     `--privileged --runtime=nvidia --gpus all --network host --ipc=host --shm-size=64g`
     (`--privileged` prevents containerd/systemd cgroup reloads during sibling
     `docker build` from revoking `/dev/nvidia*` NVML access).
   - Bind-mount the host Docker socket and CLI plugins:
     `-v /var/run/docker.sock:/var/run/docker.sock -v /usr/bin/docker:/usr/bin/docker:ro -v /usr/libexec/docker/cli-plugins:/usr/libexec/docker/cli-plugins:ro`.
   - Ensure `cluster.fileroot` (default `/tmp/areal/experiments`) resolves to the **same
     absolute path on both the host and the AReaL container**, so Harbor's sibling
     containers mount `/logs/agent` and `/logs/verifier` cleanly.

______________________________________________________________________

## Validated Configurations & Quick Start

Only the two single-GPU configurations below were validated end-to-end on 1× H100 PCIe
80 GB; untested multi-GPU and cloud-sandbox YAML presets have been intentionally
omitted. Run all commands from the `AReaL` repository root.

### 1. General Harbor Integration (`configs/harbor_1gpu.yaml`)

Validates local tasks, multi-reward `reward.json`, Harbor Registry datasets, and Tier 2a
container-installed agents with `Qwen/Qwen3.5-4B` on 1× 80 GB GPU:

- **1A — Local task (`terminus-2` + Docker):**

```bash
python3 examples/harbor/train.py \
    --config examples/harbor/configs/harbor_1gpu.yaml \
    experiment_name=harbor-track1a-simple-task \
    harbor.dataset_source=../harbor-cookbook/harbor_cookbook/recipes/simple-task \
    total_train_steps=2
```

- **1B — Multi-reward task (`reward.json` weighted sum):**

```bash
python3 examples/harbor/train.py \
    --config examples/harbor/configs/harbor_1gpu.yaml \
    experiment_name=harbor-track1b-multi-reward \
    harbor.dataset_source=../harbor-cookbook/harbor_cookbook/recipes/multi-reward \
    +harbor.reward_weights.correctness=0.7 \
    +harbor.reward_weights.performance=0.3 \
    total_train_steps=2
```

- **1C — Harbor Registry dataset (`terminal-bench-sample@2.0`):**

```bash
python3 examples/harbor/train.py \
    --config examples/harbor/configs/harbor_1gpu.yaml \
    experiment_name=harbor-track1c-registry \
    harbor.dataset_source=terminal-bench-sample@2.0 \
    harbor.source_type=registry \
    +harbor.registry_cache_dir=/tmp/areal/harbor_registry_cache \
    total_train_steps=2
```

- **1D — Tier 2a container-installed agent (`mini-swe-agent` + Docker):**

```bash
python3 examples/harbor/train.py \
    --config examples/harbor/configs/harbor_1gpu.yaml \
    experiment_name=harbor-track1d-miniswe \
    harbor.dataset_source=../harbor-cookbook/harbor_cookbook/recipes/simple-task \
    harbor.agent_name=mini-swe-agent \
    ~harbor.agent_kwargs.max_turns \
    ~harbor.agent_kwargs.enable_summarize \
    total_train_steps=2
```

### 2. Terminal-Bench 1.0 Dr. GRPO (`configs/tbench1_grpo_qwen35_4b_1gpu.yaml`)

Trains `Qwen/Qwen3.5-4B` for 25 Dr. GRPO steps with `CamelHarborAgent`
(`prompt_style=clean`, `export_style=concat`, non-thinking mode), `TB1PassRatioVerifier`
(`reward_key=all_passed`), dynamic mixed-outcome group filtering
(`filter_mixed_reward_group`), and fixed held-out evaluation at Updates
`0, 5, 10, 15, 20, 25`:

```bash
PYTHONPATH=. python3 examples/harbor/train.py \
    --config examples/harbor/configs/tbench1_grpo_qwen35_4b_1gpu.yaml \
    harbor.dataset_source=/path/to/harbor_tb1_train_noncore \
    harbor.eval_dataset_source=/path/to/harbor_tb1_eval_core10 \
    valid_dataset.batch_size=10
```

### 3. Rollout Audit, Collapse Diagnostics & Plotting

Inspect rollout JSONL dumps, detect RL collapse signals (repetition loops, malformed
`<tool_call>` syntax, turn-floor collapse, zero-full-pass streaks, entropy anomalies, KL
spikes, gradient-norm spikes), compute held-out `pass@1 ± SE`, and regenerate
`harbor_tbench_reward.png`:

```bash
python3 examples/harbor/scripts/compare_tbench_alignment.py \
    --rollout-dir /tmp/areal/experiments/logs/<user>/<exp>/<trial>/rollout \
    --eval-rollout-dir /tmp/areal/experiments/logs/<user>/<exp>/<trial>/eval-rollout \
    --session-tracer-file /tmp/areal/experiments/logs/<user>/<exp>/<trial>/session_tracer/rollout/sessions-r0.jsonl \
    --trials-dir /tmp/areal/experiments/<exp>/<trial>/harbor_trials \
    --main-log /tmp/areal/experiments/logs/<user>/<exp>/<trial>/main.log \
    --export-style concat \
    --expected-eval-tasks-file examples/harbor/configs/eval_core10_tasks.txt \
    --expected-eval-tasks 10 \
    --expected-eval-repeats 3 \
    --expected-eval-checkpoints 0,5,10,15,20,25 \
    --output-dir /tmp/areal/experiments/audits/<name> \
    --expected-min-versions 25
```

Use the task ID file for this historical split. Supply your own one-ID-per-line file
when evaluating a different split. The audit checks for finite grades and identified
attempts. With a session trace, `concat` expects one training row per exported session
and checks submission capacity. Use `--export-style individual` for training dumps with
multiple rows per episode. In that mode row counts cannot determine the number of
missing slots. Evaluation expects one graded row per task and repeat.

### 4. Historical Terminal-Bench 1.0 Dataset Split & Migration Provenance

The historical 25-step run used migrated Terminal-Bench 1.0 tasks from
`https://github.com/ActuallyEdward/terminal-bench-seta.git`
(`train_filtered_easy.parquet`, migrated to Harbor format via `harbor tasks migrate`)
partitioned into two strictly disjoint directories (`0` shared IDs, `0` identical
trimmed instructions):

- **41 non-core training tasks (`harbor_tb1_train_noncore`):**
  `accelerate-maximal-square`, `aimo-airline-departures`, `amuse-install`,
  `analyze-access-logs`, `assign-seats`, `bank-trans-filter`, `build-stp`,
  `catch-me-if-you-can`, `cobol-modernization`, `count-call-stack`, `countdown-game`,
  `cpp-compatibility`, `cross-entropy-method`, `flood-monitoring-basic`,
  `gomoku-planner`, `hdfs-deployment`, `hydra-debug-slurm-mode`, `ilp-solver`,
  `jq-data-processing`, `jsonl-aggregator`, `log-summary`,
  `logistic-regression-divergence`, `mahjong-winninghand`, `matlab-python-conversion`,
  `mixed-integer-programming`, `mlflow-register`, `mnist-learning-fix`,
  `multistep-definite-integral`, `npm-conflict-resolution`, `overfull-hbox`,
  `pandas-etl`, `pandas-sql-query`, `png-generation`, `recover-accuracy-log`,
  `recover-obfuscated-files`, `schedule-vacation`, `setup-custom-dev-env`, `sha-puzzle`,
  `slurm-simple-node-monitoring`, `spinning-up-rl`, `vimscript-vim-quine`.
- **10 held-out `terminal-bench-core==0.1.1` evaluation tasks
  (`harbor_tb1_eval_core10`):** `blind-maze-explorer-5x5`, `csv-to-parquet`,
  `git-workflow-hack`, `grid-pattern-transform`, `hello-world`, `heterogeneous-dates`,
  `jupyter-notebook-server`, `modernize-fortran-build`, `processing-pipeline`,
  `prove-plus-comm`.

______________________________________________________________________

## Historical Validation Results (1× H100 PCIe 80 GB, Unmodified `origin/main`)

The suites below ran end-to-end inside `ghcr.io/areal-project/areal-runtime:dev-sglang`
(`torch==2.13.0+cu130`, `sglang==0.5.20`, `transformers==5.12.1`, `harbor==0.27.0`)
against unmodified `areal-project/AReaL` `main` (`792554ff`, zero edits under `areal/`)
with `Qwen/Qwen3.5-4B`, `enable_offload=false`, `weight_update_mode=disk`, and `0`
leaked Docker containers after every run. *(These results document the historical H100
runs; post-review grading, proxy-close, watchdog, and credential changes are verified by
unit tests and dedicated post-change Docker smoke checks.)*

| Suite                         | Config / Harness                                                                                    | Steps |            Exported Rows (Versions)             | Population / Scope  | Metric Highlights                                                                                                                                                           | `kl_div_dual/avg` | Peak VRAM  | Audit |
| :---------------------------- | :-------------------------------------------------------------------------------------------------- | :---: | :---------------------------------------------: | :-----------------: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------: | :--------: | :---: |
| **Gate 0**                    | `simple-task` / `terminus-2` (smoke, `offload_params=false`)                                        |   1   |                    13 (`v0`)                    |      4 trials       | `reward=1.00`, `behave_imp_weight=0.9982`, disk sync `23.5s`                                                                                                                |     `0.0263`      | `74.46 GB` | PASS  |
| **Track 1A**                  | `harbor_1gpu.yaml` / `simple-task` (`terminus-2`)                                                   |   2   |                  25 (`v0–v1`)                   |      8 trials       | `reward=1.00`, `behave_imp_weight=0.9925–0.9987`                                                                                                                            |  `0.0254–0.0257`  | `44.81 GB` | PASS  |
| **Track 1B**                  | `harbor_1gpu.yaml` / `multi-reward` (`0.7*correctness + 0.3*performance`)                           |   2   |                  42 (`v0–v1`)                   |      8 trials       | Step 0 `1.00`; Step 1 `0.75*0.7 + 1.00*0.3 = 0.8250`                                                                                                                        |  `0.0157–0.0158`  | `68.72 GB` | PASS  |
| **Track 1C**                  | `harbor_1gpu.yaml` / `terminal-bench-sample@2.0` (Harbor Registry, 10 tasks)                        |   2   |                  116 (`v0–v1`)                  |      8 trials       | Step 0 `0.25`, Step 1 `0.00`; verified verifier-reward preservation & `system_failure_reject`                                                                               |  `0.0105–0.0112`  | `68.04 GB` | PASS  |
| **Track 1D**                  | `harbor_1gpu.yaml` / `simple-task` (`mini-swe-agent`, Tier 2a Docker)                               |   2   |                  25 (`v0–v1`)                   |      8 trials       | `reward=1.00`; verified host-IP rewrite, `extra_allowed_hosts`, & startup temperature-parity warning                                                                        |  `0.0285–0.0331`  | `41.39 GB` | PASS  |
| **Track 2 (Dr. GRPO, 25-st)** | `tbench1_grpo_qwen35_4b_1gpu.yaml` (41 non-core TB 1.0 train / 10 disjoint core eval, `all_passed`) |  25   | 1,876 exported (`v0–v24`) + 180 eval (`30 × 6`) | 1,936 req / 778 acc | **0 collapse warnings**, **0 subnet errors**; held-out `pass@1` `40.0% → 56.7% (peak) → 53.3% (+13.3 pp)`; `5` train / `0` eval overflow overrides; `grad_norm=0.268–0.752` |  `0.0004–0.0051`  | `~74.2 GB` | PASS  |

### Held-Out `terminal-bench-core==0.1.1` Evaluation Progression

Evaluated across `10` strictly disjoint `terminal-bench-core==0.1.1` easy tasks × `3`
repeats per checkpoint (`30/30` distinct sessions verified at every checkpoint,
`temperature=1.0`, `top_p=1.0`, `equal_task_pass1 == pooled_pass1`):

|     RL Update      | Passes (`n=30`) | Held-Out `pass@1` (± SE) | Repeat Scores (`k=3`) | Held-Out `pass_ratio` | Eval Mean Turns | Core Tasks Solved (`≥1/3`) |
| :----------------: | :-------------: | :----------------------: | :-------------------: | :-------------------: | :-------------: | :------------------------: |
|    **0** (base)    |    `12 / 30`    |    `40.0% ± 10.0 pp`     |   `30% / 60% / 30%`   |       `0.5806`        |     `22.80`     |          `6 / 10`          |
| **5** (warmup end) |    `11 / 30`    |     `36.7% ± 3.3 pp`     |   `30% / 40% / 40%`   |       `0.5889`        |     `21.47`     |          `5 / 10`          |
|       **10**       |  **`17 / 30`**  |   **`56.7% ± 3.3 pp`**   |   `50% / 60% / 60%`   |     **`0.6935`**      |     `20.90`     |        **`8 / 10`**        |
|       **15**       |  **`17 / 30`**  |   **`56.7% ± 6.7 pp`**   |   `50% / 70% / 50%`   |       `0.6444`        |     `20.37`     |        **`8 / 10`**        |
|       **20**       |    `14 / 30`    |     `46.7% ± 6.7 pp`     |   `40% / 60% / 40%`   |       `0.6306`        |     `19.73`     |          `6 / 10`          |
|   **25** (final)   |  **`16 / 30`**  |   **`53.3% ± 6.7 pp`**   |   `60% / 40% / 60%`   |       `0.6787`        |   **`19.53`**   |        **`8 / 10`**        |

______________________________________________________________________

## Testing & Verification

Run the CPU integration tests from the repository root with AReaL and its dependencies
installed. Install the Harbor example dependencies for full coverage. If Harbor is
absent, only tests that need it are skipped. Missing dependencies of an installed Harbor
package surface as import errors. The audit tests can also run independently with
`python -m unittest discover -s tests -p test_harbor_audit.py`.

```bash
python -m unittest discover -s tests -p 'test_harbor*.py'
```

## Files

| File                                       | Description                                                                                                                               |
| :----------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------- |
| `config.py`                                | `HarborConfig` dataclass and validation (zero heavy dependencies)                                                                         |
| `ppo_config.py`                            | `HarborPPOConfig` extending AReaL `PPOConfig` with `harbor` and `should_accept_fn`                                                        |
| `dataset.py`                               | Local `task.toml` discovery, Harbor Registry downloader, manifest loader, HF Dataset builder, Docker/compose image pre-builder            |
| `workflow.py`                              | `HarborAgentWorkflow` (proxy isolation, Tier 1/2 URL resolution, loop-wide semaphore, failure dispositions, `filter_mixed_reward_group`)  |
| `train.py`                                 | `PPOTrainer` entrypoint with fail-fast runtime validation, ephemeral inline `admin_api_key`, and separate train/eval `gconfig` forwarding |
| `camel_harbor_agent.py`                    | `CamelHarborAgent` (Harbor `BaseAgent` with `clean` / `legacy_camel` prompts, persistent shell/tmux tools, and parse/overflow recovery)   |
| `tb1_pass_ratio_verifier.py`               | `TB1PassRatioVerifier` (strict binary `0`/`1` Harbor `Verifier` with pre-verify cleanup & diagnostic `pass_ratio` telemetry)              |
| `configs/harbor_1gpu.yaml`                 | Validated 1× 80 GB GPU config for Track 1 Harbor integration suites (`Qwen/Qwen3.5-4B`, `terminus-2` / `mini-swe-agent`)                  |
| `configs/tbench1_grpo_qwen35_4b_1gpu.yaml` | 1× H100 25-step Dr. GRPO + DAPO Clip-Higher TB 1.0 config (`dynamic_bs=false`, `CamelHarborAgent`, `TB1PassRatioVerifier`, stall guards)  |
| `scripts/compare_tbench_alignment.py`      | Rollout JSONL auditor, tracer reconciler, collapse detector, held-out `eval-rollout` `pass@1 ± SE` aggregator, and 2/3-panel plotter      |
| `harbor_tbench_reward.png`                 | Historical 25-step Dr. GRPO held-out `terminal-bench-core==0.1.1` `pass@1 ± SE` and exported-rollout audit curve (`Qwen/Qwen3.5-4B`)      |
| `terminus_agent.py`                        | Terminus-2 host client adapter for per-session credentials                                                                                |
| `configs/eval_core10_tasks.txt`            | Expected task identities for the historical ten-task split                                                                                |
| `tests/test_harbor*.py`                    | CPU-only unit test suite covering config, dataset, workflow, agent, verifier, liveness/watchdog, credentials, audit script, and YAMLs     |
