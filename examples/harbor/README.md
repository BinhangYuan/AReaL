# Harbor RL Training with AReaL

Train language models on any [Harbor](https://github.com/harbor-framework/harbor) task
or dataset (e.g. Terminal-Bench 1.0/2.0, `terminal-bench-sample@2.0`, or local
`harbor-cookbook` recipes) using AReaL's proxy-based GRPO/PPO stack — with **zero edits
to core `areal/`**.

## RL Training Curve (`Qwen/Qwen3.5-4B` on Terminal-Bench 1.0, 1× H100)

A leakage-free 25-step Dr. GRPO run (`tbench1_grpo_qwen35_4b_1gpu.yaml`) trained on 41
non-core Terminal-Bench 1.0 easy tasks with pure binary `all_passed` reward and
evaluated every 5 updates on 10 strictly disjoint held-out `terminal-bench-core==0.1.1`
tasks (3 independent repeats per checkpoint = 30 eval rollouts/checkpoint, `0` collapse
warnings, `0` OOMs, `0` Docker subnet errors):

![AReaL + Harbor 25-step Dr. GRPO held-out core eval and training curve](harbor_tbench_reward.png)

- **Top panel (Held-Out Core Eval):** Fixed 10-task `terminal-bench-core==0.1.1`
  `pass@1 ± SE` (blue, across 3 repeats) and dense `pass_ratio` (orange) at RL Updates
  `0, 5, 10, 15, 20, 25`. Held-out `pass@1` improved from `40.0% ± 10.0 pp` (Update 0)
  to a peak of **`56.7%`** (Updates 10 & 15) and finished at **`53.3% ± 6.7 pp`**
  (Update 25, **`+13.3 pp`**), while held-out tasks solved (`≥1/3`) rose from `6/10` to
  **`8/10`** and eval mean turns dropped monotonically (`22.80 → 19.53`).
- **Middle panel (Training Mini-Batch Reward):** Per-version training `mean pass_ratio`
  and `all_passed` full-pass solve rate across all `1,876` train rollouts (`v0–v24`).
- **Bottom panel (Rollout Health):** Mean turns per episode (~15–23 turns, healthy
  multi-step execution) and degenerate (repetitive or malformed `<tool_call>`) rollout
  rate (`0–22%`, well below collapse thresholds).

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
  OpenAIProxyWorkflow (inline mode, per-episode session API key sk-sess-*)
        ├──▶ ProxyRolloutServer (FastAPI) ◀──▶ SGLang (token IDs + logprobs + weight version)
        └──▶ HarborAgentWorkflow.run(data, base_url, api_key, session_id)
                  ├── loop-wide _LOOP_SEMAPHORES (caps global concurrent Docker trials)
                  └── Harbor Trial
                        ├── Agent: Terminus2 / MiniSweAgent / CamelHarborAgent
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
  - `load_manifest_ordered_tasks` preserves exact Parquet/JSONL row ordering and
    per-task `parser_name` metadata.
  - `train.py` supports either an explicit disjoint `harbor.eval_dataset_source` or
    deterministic splitting via `harbor.val_split_ratio`, and optionally pre-builds
    local Docker / Compose images (`prebuild_docker_images`) before `PPOTrainer` starts.
- **Startup guardrails (`train.py`, `workflow.py`):** Before launching workers,
  `train.py` mints an ephemeral inline `admin_api_key` if left at the default, runs
  `validate_harbor_runtime_config` (verifying `environment_type`, agent class
  resolution, Tier 2b networking, and sampling temperature forwarding), and forwards
  separate `workflow_kwargs` (`config.gconfig`) and `eval_workflow_kwargs`
  (`config.eval_gconfig`) to `PPOTrainer.train()`.

### 2. Proxy-Isolated Rollout Execution (`workflow.py`)

AReaL automatically detects `HarborAgentWorkflow.run(self, data, **extra_kwargs)` and
wraps it in `OpenAIProxyWorkflow` (plus `GroupedRolloutWorkflow` when `n_samples > 1`):

- **Strict per-session isolation (no `os.environ` mutation):** `build_trial_config`
  injects AReaL's per-rollout `base_url` and session API key (`sk-sess-*`) strictly
  through Harbor's `AgentConfig` (`base_url` / `model_api_format` / `model_api_key_name`
  on Harbor `main`, with automatic fallback to `AgentConfig.env` and
  `api_base`/`llm_kwargs` on Harbor `0.24.x`). Concurrent rollouts never collide on
  process-wide environment variables.
- **Protocol & Tier 1 / Tier 2 networking:** `resolve_api_format` and
  `resolve_proxy_endpoint` normalize `/v1` suffixes per protocol
  (`openai_chat_completions`, `openai_responses`, `anthropic_messages`). For
  container-installed agents running inside local Docker (Tier 2a, e.g.
  `mini-swe-agent`), loopback proxy URLs are automatically rewritten to a
  container-reachable host IP (`container_proxy_host` or `gethostip()`) and added to
  `AgentConfig.extra_allowed_hosts`. Remote cloud sandboxes with installed agents (Tier
  2b) fail fast unless `harbor.proxy_public_base_url` is configured.
- **Global Docker concurrency cap (`_LOOP_SEMAPHORES`):** Because AReaL instantiates one
  `HarborAgentWorkflow` per rollout group, an instance-local semaphore would allow
  `n_groups × max_concurrent_trials` containers at once and exhaust Docker's default
  31-bridge-network subnet pool. `HarborAgentWorkflow` stores semaphores in a
  `WeakKeyDictionary` keyed by the running event loop (`_LOOP_SEMAPHORES`), enforcing
  `harbor.max_concurrent_trials` globally across all concurrent groups and eval waves.
- **Shielded cleanup:** Wall-clock timeouts (`trial_timeout_sec`) and task cancellations
  run `asyncio.shield(trial._stop_agent_environment())` and clean up per-trial working
  directories according to `keep_trial_artifacts` (`none` / `failed` / `all`), leaving
  zero leaked containers.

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

- **Dense + binary verification (`TB1PassRatioVerifier`):** Wraps Harbor's `Verifier`,
  parses CTRF JSON, `terminal_bench.parsers.ParserFactory` (if installed), or pytest
  stdout, and persists `reward`, `pass_ratio`, `all_passed`, `binary_reward`,
  `passed_tests`, and `total_tests` into `reward.json`. Training can optimize exact
  binary `all_passed` (`harbor.reward_key: all_passed`) while logging dense `pass_ratio`
  for diagnostics, or combine multiple reward keys via `harbor.reward_weights`.
- **Typed failure disposition (`classify_proxy_failure` /
  `should_reject_failed_sample`):**
  1. If Harbor's verifier produced valid rewards (even after `AgentTimeoutError` or
     `NonZeroAgentExitCodeError`), those verifier rewards are preserved.
  1. Otherwise, model failures (`ContextLengthExceededError`,
     `OutputLengthExceededError`, `AgentSafetyRefusalError`, and optionally
     `AgentTimeoutError`) map to `model_failure_zero` (reward `0.0`) only when at least
     1 LLM turn occurred.
  1. Infrastructure/sandbox/verifier/wall-clock errors map to `system_failure_reject`
     (`None`), dropping the broken rollout cleanly without poisoning group baselines.
- **Dynamic mixed-outcome group filtering (`filter_mixed_reward_group`):** Registered
  via `should_accept_fn: examples.harbor.workflow.filter_mixed_reward_group`, this
  DAPO/TMin-style filter drops rollout groups whose rewards have zero spread (all-pass,
  all-fail, or constant score) and logs rejection counts (`harbor_filter_rejected_*`).
  Under Dr. GRPO mean-only centering, every accepted group contributes genuine
  positive/negative advantage contrast.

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
  `adv_norm: null`), `kl_ctl: 0.0`, and `batch_size: 4 × n_samples: 8 = 32` accepted
  rollouts per update.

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
    --trials-dir /tmp/areal/experiments/<exp>/<trial>/harbor_trials \
    --main-log /tmp/areal/experiments/logs/<user>/<exp>/<trial>/main.log \
    --output-dir /tmp/areal/experiments/audits/<name> \
    --expected-min-versions 25
```

______________________________________________________________________

## Validation Results (1× H100 PCIe 80 GB, Unmodified `origin/main`)

All suites below ran end-to-end inside `ghcr.io/areal-project/areal-runtime:dev-sglang`
(`torch==2.13.0+cu130`, `sglang==0.5.20`, `transformers==5.12.1`, `harbor==0.27.0`)
against unmodified `areal-project/AReaL` `main` (`792554ff`, zero edits under `areal/`)
with `Qwen/Qwen3.5-4B`, `enable_offload=false`, `weight_update_mode=disk`, and `0`
leaked Docker containers after every run:

| Suite                         | Config / Harness                                                                                    | Steps |   Rollout Rows (Versions)   | Trial Rewards | Metric Highlights                                                                                                                                                     | `kl_div_dual/avg` | Peak VRAM  | Audit |
| :---------------------------- | :-------------------------------------------------------------------------------------------------- | :---: | :-------------------------: | :-----------: | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------: | :--------: | :---: |
| **Gate 0**                    | `simple-task` / `terminus-2` (smoke, `offload_params=false`)                                        |   1   |          13 (`v0`)          |       4       | `reward=1.00`, `behave_imp_weight=0.9982`, disk sync `23.5s`                                                                                                          |     `0.0263`      | `74.46 GB` | PASS  |
| **Track 1A**                  | `harbor_1gpu.yaml` / `simple-task` (`terminus-2`)                                                   |   2   |        25 (`v0–v1`)         |       8       | `reward=1.00`, `behave_imp_weight=0.9925–0.9987`                                                                                                                      |  `0.0254–0.0257`  | `44.81 GB` | PASS  |
| **Track 1B**                  | `harbor_1gpu.yaml` / `multi-reward` (`0.7*correctness + 0.3*performance`)                           |   2   |        42 (`v0–v1`)         |       8       | Step 0 `1.00`; Step 1 `0.75*0.7 + 1.00*0.3 = 0.8250`                                                                                                                  |  `0.0157–0.0158`  | `68.72 GB` | PASS  |
| **Track 1C**                  | `harbor_1gpu.yaml` / `terminal-bench-sample@2.0` (Harbor Registry, 10 tasks)                        |   2   |        116 (`v0–v1`)        |       8       | Step 0 `0.25`, Step 1 `0.00`; verified verifier-reward preservation & `system_failure_reject`                                                                         |  `0.0105–0.0112`  | `68.04 GB` | PASS  |
| **Track 1D**                  | `harbor_1gpu.yaml` / `simple-task` (`mini-swe-agent`, Tier 2a Docker)                               |   2   |        25 (`v0–v1`)         |       8       | `reward=1.00`; verified host-IP rewrite, `extra_allowed_hosts`, & startup temperature-parity warning                                                                  |  `0.0285–0.0331`  | `41.39 GB` | PASS  |
| **Track 2 (Dr. GRPO, 25-st)** | `tbench1_grpo_qwen35_4b_1gpu.yaml` (41 non-core TB 1.0 train / 10 disjoint core eval, `all_passed`) |  25   | 1,876 (`v0–v24`) + 180 eval |     2,056     | **0 collapse warnings**, **0 subnet errors**; held-out `pass@1` `40.0% → 56.7% (peak) → 53.3% (+13.3 pp)`; `behave_imp_weight=1.0000–1.0029`, `grad_norm=0.268–0.752` |  `0.0004–0.0051`  | `~74.2 GB` | PASS  |

### Held-Out `terminal-bench-core==0.1.1` Evaluation Progression

Evaluated across `10` strictly disjoint `terminal-bench-core==0.1.1` easy tasks × `3`
repeats per checkpoint (`30` rollouts/checkpoint, `temperature=1.0`, `top_p=1.0`):

|     RL Update      | Held-Out `pass@1` (± SE) | Repeat Scores (`k=3`) | Held-Out `pass_ratio` | Eval Mean Turns | Core Tasks Solved (`≥1/3`) |
| :----------------: | :----------------------: | :-------------------: | :-------------------: | :-------------: | :------------------------: |
|    **0** (base)    |    `40.0% ± 10.0 pp`     |   `30% / 60% / 30%`   |       `0.5806`        |     `22.80`     |          `6 / 10`          |
| **5** (warmup end) |     `36.7% ± 3.3 pp`     |   `30% / 40% / 40%`   |       `0.5889`        |     `21.47`     |          `5 / 10`          |
|       **10**       |   **`56.7% ± 3.3 pp`**   |   `50% / 60% / 60%`   |     **`0.6935`**      |     `20.90`     |        **`8 / 10`**        |
|       **15**       |   **`56.7% ± 6.7 pp`**   |   `50% / 70% / 50%`   |       `0.6444`        |     `20.37`     |        **`8 / 10`**        |
|       **20**       |     `46.7% ± 6.7 pp`     |   `40% / 60% / 40%`   |       `0.6306`        |     `19.73`     |          `6 / 10`          |
|   **25** (final)   |   **`53.3% ± 6.7 pp`**   |   `60% / 40% / 60%`   |       `0.6787`        |   **`19.53`**   |        **`8 / 10`**        |

______________________________________________________________________

## Online Proxy Mode (`online_driver.py`, CPU Unit-Tested)

For decoupled `rollout.agent.mode=online` deployments where Harbor trials run on
separate CPU nodes against AReaL's proxy gateway, `online_driver.py` implements
`/rl/start_session` (with HTTP 429 backoff), `/rl/set_reward`, and `/rl/end_session`
around `HarborAgentWorkflow`. *(Note: online driver logic is verified by CPU unit tests;
end-to-end GPU validation above exercised inline proxy mode.)*

```bash
python3 examples/harbor/online_driver.py \
    --gateway-url http://<areal-gateway-host>:<port> \
    --admin-key <admin-api-key> \
    --dataset terminal-bench-sample@2.0 \
    --agent terminus-2 \
    --env docker \
    --concurrency 8 \
    --epochs 3
```

______________________________________________________________________

## Testing & Verification

Run the CPU-only unit test suite (requires no GPU or Docker; Harbor-dependent tests
automatically skip when `harbor` is not installed, and all tests run with `0` skipped
when `harbor` is installed):

```bash
pytest -vv tests/test_harbor_workflow.py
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
| `tb1_pass_ratio_verifier.py`               | `TB1PassRatioVerifier` (Harbor `Verifier` extracting both exact binary `all_passed` and dense `pass_ratio` into `reward.json`)            |
| `online_driver.py`                         | Standalone async Harbor driver for AReaL online proxy mode (CPU unit-tested)                                                              |
| `configs/harbor_1gpu.yaml`                 | Validated 1× 80 GB GPU config for Track 1 Harbor integration suites (`Qwen/Qwen3.5-4B`, `terminus-2` / `mini-swe-agent`)                  |
| `configs/tbench1_grpo_qwen35_4b_1gpu.yaml` | Validated 1× H100 25-step Dr. GRPO + DAPO Clip-Higher Terminal-Bench 1.0 config (`CamelHarborAgent` + `TB1PassRatioVerifier`)             |
| `scripts/compare_tbench_alignment.py`      | Rollout JSONL integrity auditor, RL collapse detector, held-out `eval-rollout` `pass@1 ± SE` aggregator, and 2/3-panel audit plotter      |
| `harbor_tbench_reward.png`                 | 25-step Dr. GRPO held-out `terminal-bench-core==0.1.1` `pass@1 ± SE` and training audit curve (`Qwen/Qwen3.5-4B`, 1× H100)                |
| `tests/test_harbor_workflow.py`            | CPU-only unit test suite covering config, dataset, workflow, agent, verifier, online driver, audit script, and YAML invariants            |
