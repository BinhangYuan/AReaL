# Harbor RL Training with AReaL

Train language models on any [Harbor](https://github.com/harbor-framework/harbor) task
or dataset (e.g. `terminal-bench@2.0`, `terminal-bench-sample@2.0`, `medagentbench@1.0`,
or local `harbor-cookbook` recipes) using AReaL's asynchronous GRPO/PPO stack.

## Overview

Rather than rewriting Harbor tasks, agents, or verifiers into an RL-specific gym format,
this integration runs Harbor's production `Trial` and `Verifier` inside AReaL's
**OpenAI/Anthropic proxy workflow** (`OpenAIProxyWorkflow`):

- **1:1 eval/train parity**: The same Harbor task directory (`task.toml`,
  `instruction.md`, `environment/`, `tests/test.sh`), skills, MCP servers, multi-step
  definitions, and verifier used in `harbor run` execute during RL rollouts.
- **Exact token-level tracking**: Every LLM request is routed through AReaL's
  `ProxyRolloutServer` (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`) with a
  unique per-rollout session API key (`sk-sess-*`), capturing exact token IDs, sampling
  logprobs, and policy weight versions without modifying agent code or mutating
  `os.environ`.
- **Resilient GRPO rollouts**: Harbor's typed exception hierarchy is mapped into AReaL's
  failure-disposition hooks — model failures (context overflow, output length, safety
  refusal, configurable `AgentTimeoutError`) receive reward `0.0`, while
  sandbox/verifier/wall-clock infrastructure errors are cleanly rejected (`None`) so
  they never corrupt group baselines.

## Architecture

```
load_harbor_task_records / build_hf_dataset (dataset.py)
  ──▶ PPOTrainer (FSDP2 / Megatron / Archon)
           │
     RolloutController (async + staleness control)
           │
     GroupedRolloutWorkflow (group_size = G)
           │
     OpenAIProxyWorkflow (inline mode)
       ├──▶ ProxyRolloutServer (FastAPI) ◀──▶ SGLang / vLLM
       └──▶ HarborAgentWorkflow.run(base_url, api_key)
                 └──▶ Harbor Trial
                        ├── Agent (Terminus2 / MiniSweAgent / ClaudeCode / CamelHarborAgent)
                        ├── BaseEnvironment (Docker / Daytona / Modal / E2B)
                        └── Verifier (reward.txt / reward.json / TB1PassRatioVerifier)
```

## Agent Execution Tiers & Networking

| Tier                     | Harbor Agent Type             | Examples                                                              | Supported Sandboxes                                          | Notes                                                                                                                                  |
| :----------------------- | :---------------------------- | :-------------------------------------------------------------------- | :----------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------- |
| **Tier 1 (Recommended)** | Host-side `BaseAgent`         | `terminus-2`, `camel-harbor-agent`, custom `BaseAgent`                | **All** (`docker`, `daytona`, `modal`, `e2b`, `podman`, ...) | Agent runs on the rollout worker and calls `ProxyRolloutServer` directly.                                                              |
| **Tier 2a**              | `BaseInstalledAgent` (local)  | `mini-swe-agent`, `claude-code`, `codex`, `openhands-sdk`, `opencode` | Local `docker`, `podman`, `apple-container`                  | Loopback proxy URLs are rewritten to a container-reachable host IP (`harbor.container_proxy_host`) and added to `extra_allowed_hosts`. |
| **Tier 2b**              | `BaseInstalledAgent` (remote) | Same as Tier 2a                                                       | Remote cloud sandboxes (`daytona`, `modal`, `e2b`)           | Requires setting `harbor.proxy_public_base_url` to an externally reachable proxy/gateway; otherwise fails fast.                        |

## Prerequisites & Runtime Notes

1. A working AReaL installation (`uv sync --extra cuda`) or the official runtime image
   (`ghcr.io/areal-project/areal-runtime:dev-sglang`).
1. Install Harbor into the same Python environment (tested with `harbor==0.27.0` and
   `httpx==0.28.1` alongside SGLang `0.5.20` / `transformers==5.12.1` /
   `areal-runtime:dev-sglang` without `openai`/`litellm` dependency conflicts):

```bash
uv pip install -e examples/harbor
```

3. **Docker-out-of-Docker (when running AReaL inside a GPU container)**:
   - Launch the AReaL container with
     `--privileged --runtime=nvidia --gpus all --network host --ipc=host --shm-size=64g`.
     (`--privileged` prevents containerd/systemd cgroup reloads during sibling
     `docker build` from revoking `/dev/nvidia*` NVML access.)
   - Bind-mount the host Docker socket and CLI plugins:
     `-v /var/run/docker.sock:/var/run/docker.sock -v /usr/bin/docker:/usr/bin/docker:ro -v /usr/libexec/docker/cli-plugins:/usr/libexec/docker/cli-plugins:ro`.
   - Ensure `cluster.fileroot` (default `/tmp/areal/experiments`) resolves to the **same
     absolute path on both the host and the AReaL container** (e.g. symlink `/tmp/areal`
     on the host to `/ephemeral/areal_experiments` and bind-mount
     `/ephemeral/areal_experiments:/tmp/areal`), so Harbor's sibling containers mount
     `/logs/agent` and `/logs/verifier` cleanly.
   - Setting `harbor.prebuild_images: true` builds compose environments and warms the
     local Docker build cache for Dockerfile-only tasks before `PPOTrainer` starts.
1. **SGLang & Single-GPU Settings**:
   - Keep `sglang.context_length` strictly greater than `gconfig.max_tokens` (e.g.
     `24576` vs `20480` on 1 GPU, or `40960` vs `32768` on multi-GPU), and keep
     `actor.mb_spec.max_tokens_per_mb >= gconfig.max_tokens` so long trajectories pack
     into micro-batches cleanly.
   - For single-GPU runs (`harbor_1gpu.yaml`, defaulting to `Qwen/Qwen3.5-4B`),
     `enable_offload: false` is kept off and SGLang + FSDP2 share GPU 0 statically with
     `sglang.mem_fraction_static: 0.25`, `actor.weight_update_mode: disk`, PyTorch FSDP2
     `actor.fsdp.offload_params: true` + `actor.fsdp.per_layer_optim_step: true` (FP32
     `adam` streamed per layer), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on
     the actor worker, and `rollout.max_head_offpolicyness: 0`.
   - External Harbor agents strip `reasoning_content` across turns, so Track 1 configs
     use `rollout.agent.chat_template_type: hf` and
     `rollout.agent.export_style: individual`. When thinking is disabled via
     `+rollout.agent.chat_template_kwargs.enable_thinking=false` (e.g. Track 2 with
     `CamelHarborAgent`), `export_style=concat` and `chat_template_type=concat` pack
     multi-turn episodes into single sequences for ~10× fewer training tokens per step.
     For `Qwen/Qwen3.5-4B`, `harbor_1gpu.yaml` uses
     `rollout.agent.tool_call_parser: qwen3_coder` and
     `rollout.agent.reasoning_parser: qwen3`.

## Quick Start (Track 1 Integration Suites)

Run all commands from the `AReaL` repository root (assuming a sibling `harbor-cookbook`
checkout at `../harbor-cookbook` for local recipe examples).

### 1A. Single-GPU Local Task (`Qwen/Qwen3.5-4B` + `terminus-2` + Docker)

```bash
python3 examples/harbor/train.py \
    --config examples/harbor/configs/harbor_1gpu.yaml \
    experiment_name=harbor-track1a-simple-task \
    harbor.dataset_source=../harbor-cookbook/harbor_cookbook/recipes/simple-task \
    total_train_steps=2
```

For 2-GPU disaggregated training (dedicated SGLang GPU + dedicated FSDP2 GPU with XCCL
weight sync), use `examples/harbor/configs/harbor_2gpu_disagg.yaml`:

```bash
python3 examples/harbor/train.py \
    --config examples/harbor/configs/harbor_2gpu_disagg.yaml \
    harbor.dataset_source=../harbor-cookbook/harbor_cookbook/recipes/simple-task \
    actor.path=Qwen/Qwen3-8B
```

### 1B. Multi-Reward Tasks (`reward.json`)

For Harbor tasks producing multi-key `reward.json` (such as
`harbor_cookbook/recipes/multi-reward`), pass linear weights with Hydra's `+` override
syntax so new keys are added to the empty `reward_weights: {}` dict:

```bash
python3 examples/harbor/train.py \
    --config examples/harbor/configs/harbor_1gpu.yaml \
    experiment_name=harbor-track1b-multi-reward \
    harbor.dataset_source=../harbor-cookbook/harbor_cookbook/recipes/multi-reward \
    +harbor.reward_weights.correctness=0.7 \
    +harbor.reward_weights.performance=0.3 \
    total_train_steps=2
```

All individual reward dimensions are logged to `stats_tracker` under
`harbor/reward/<key>` (e.g. `harbor/reward/correctness`, `harbor/reward/performance`,
`harbor/reward_final`).

### 1C. Harbor Registry Dataset (`terminal-bench-sample@2.0` / `terminal-bench@2.0`)

```bash
python3 examples/harbor/train.py \
    --config examples/harbor/configs/harbor_1gpu.yaml \
    experiment_name=harbor-track1c-registry \
    harbor.dataset_source=terminal-bench-sample@2.0 \
    harbor.source_type=registry \
    +harbor.registry_cache_dir=/tmp/areal/harbor_registry_cache \
    total_train_steps=2
```

For multi-GPU Docker or cloud sandboxes (Daytona / Modal / E2B):

```bash
export DAYTONA_API_KEY=...
python3 examples/harbor/train.py \
    --config examples/harbor/configs/terminus2_daytona_grpo.yaml \
    harbor.dataset_source=terminal-bench@2.0 \
    harbor.environment_type=daytona \
    actor.path=Qwen/Qwen3-8B
```

### 1D. Tier 2 Container-Installed Agents (`mini-swe-agent`, `claude-code`, `codex`)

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

For multi-GPU `claude-code` or `codex` runs, use
`examples/harbor/configs/installed_agent_docker.yaml`:

```bash
python3 examples/harbor/train.py \
    --config examples/harbor/configs/installed_agent_docker.yaml \
    harbor.agent_name=claude-code \
    harbor.dataset_source=terminal-bench@2.0 \
    actor.path=Qwen/Qwen3-8B
```

The workflow automatically aligns the proxy protocol and `/v1` path suffix:

- `claude-code` → `anthropic_messages` (`ANTHROPIC_API_KEY`, `/v1/messages`)
- `codex` → `openai_responses` (`OPENAI_API_KEY`, `/v1/responses`)
- `terminus-2`, `mini-swe-agent`, `openhands-sdk`, `opencode` →
  `openai_chat_completions` (`OPENAI_API_KEY`, `/v1/chat/completions`)

## Track 2: Terminal-Bench 1.0 RL (`CamelHarborAgent` + `TB1PassRatioVerifier`)

### Recommended 1× H100 Dr. GRPO Recipe (`Qwen/Qwen3.5-4B`)

`examples/harbor/configs/tbench1_grpo_qwen35_4b_1gpu.yaml` pairs `CamelHarborAgent`
(`prompt_style=clean`, 4 persistent shell tools, `export_style=concat`, non-thinking
mode) and `TB1PassRatioVerifier` (training on exact binary `all_passed` while also
logging dense `pass_ratio`) with literature-aligned agentic RL settings for
`Qwen/Qwen3.5-4B` on a single 80 GB GPU without `torch_memory_saver`
(`enable_offload: false`):

- **Optimizer & schedule**: `lr: 1.0e-6`, explicit integer `warmup_steps: 5`,
  `weight_decay: 0.01`, `beta1: 0.9`, `beta2: 0.95`, `gradient_clipping: 1.0`, FP32
  FSDP2 `adam` with `offload_params: true` and `per_layer_optim_step: true`.
- **Dynamic mixed-outcome sampling + Dr. GRPO + DAPO Clip-Higher**:
  `should_accept_fn: examples.harbor.workflow.filter_mixed_reward_group` (skips all-pass
  / all-fail / zero-variance groups), `batch_size: 4 × n_samples: 8 = 32` accepted
  rollouts/update, `eps_clip: 0.2`, `eps_clip_higher: 0.28`, token rejection sampling
  (`[0.5, 5.0]`), group mean-only centering
  (`reward_norm: {mean_level: group, std_level: null}`), `adv_norm: null`,
  `reward_scaling: 1.0`, `kl_ctl: 0.0`.
- **Multi-turn serving & fixed held-out eval**: `prompt_style: clean`,
  `max_iteration: 30`, `command_timeout_sec: 60.0`, `max_new_tokens: 4096`,
  `max_tokens: 20480`, `sglang.context_length: 24576`,
  `sglang.disable_radix_cache: false`, `sglang.mem_fraction_static: 0.25`,
  `max_concurrent_trials: 12` (enforced loop-wide across concurrent groups), plus
  `evaluator.eval_before_train: true` and `eval_gconfig.n_samples: 3` for repeated
  `pass@1 ± SE` evaluation.

```bash
PYTHONPATH=. python3 examples/harbor/train.py \
    --config examples/harbor/configs/tbench1_grpo_qwen35_4b_1gpu.yaml \
    harbor.dataset_source=/path/to/harbor_tb1_train_noncore \
    harbor.eval_dataset_source=/path/to/harbor_tb1_eval_core10 \
    valid_dataset.batch_size=10 \
    total_train_steps=25 \
    evaluator.freq_steps=5
```

### 2× H100/H200 Legacy Alignment Config (`tbench1_align_h100.yaml`)

`examples/harbor/configs/tbench1_align_h100.yaml` reproduces the legacy
[`examples/terminal_bench/`](../terminal_bench/) PPO/GRPO settings (`lr: 1.7e-5`,
`eps_clip: 0.4`, batch advantage normalization, `reward_scaling: 10.0`) adapted to 2×
H100/H200 GPUs for systems parity checks. Note that those legacy hyperparameters are
aggressive for smaller dense models like `Qwen/Qwen3.5-4B` and can trigger policy
collapse after a few steps; use `tbench1_grpo_qwen35_4b_1gpu.yaml` above for actual RL
training.

```bash
python3 examples/harbor/train.py \
    --config examples/harbor/configs/tbench1_align_h100.yaml \
    harbor.dataset_source=/path/to/harbor_tb1_easy \
    harbor.manifest_parquet=/path/to/tbench-selected-tasks-easy.parquet
```

### Rollout Integrity Audit & RL Collapse Diagnostics

Audit any run, detect RL collapse signals (repetition loops, malformed `<tool_call>`
syntax, turn-floor collapse, zero-full-pass streaks, entropy anomalies, KL spikes, and
gradient-norm spikes), optionally aggregate held-out `eval-rollout/` checkpoints into
`pass@1 ± SE`, and generate `rollout_audit_summary.json`, `per_step_metrics.csv`,
`eval_metrics.csv`, and `harbor_tbench_reward.png`:

```bash
python3 examples/harbor/scripts/compare_tbench_alignment.py \
    --rollout-dir /tmp/areal/experiments/logs/<user>/<exp>/<trial>/rollout \
    --eval-rollout-dir /tmp/areal/experiments/logs/<user>/<exp>/<trial>/eval-rollout \
    --trials-dir /tmp/areal/experiments/<exp>/<trial>/harbor_trials \
    --main-log /tmp/areal/experiments/logs/<user>/<exp>/<trial>/main.log \
    --output-dir /tmp/areal/experiments/audits/<name> \
    --expected-min-versions 25
```

## Validation Results (1× H100 80 GB, Unmodified `origin/main`)

All suites below were validated end-to-end on 1× NVIDIA H100 PCIe 80 GB inside
`ghcr.io/areal-project/areal-runtime:dev-sglang` (`torch==2.13.0+cu130`,
`sglang==0.5.20`, `transformers==5.12.1`, `harbor==0.27.0`) against unmodified
`areal-project/AReaL` `main` (`792554ff`, zero edits under `areal/`) with
`Qwen/Qwen3.5-4B`, `enable_offload=false`, `weight_update_mode=disk`, and 0 leaked
Docker containers after every run:

| Suite                         | Dataset / Harness                                                                                                           | Steps |   Rollout Rows (Versions)   | Trial Rewards | Mean Reward / Metric Highlights                                                                                                                                                                                                                                            | `kl_div_dual/avg` | Peak VRAM  | Audit  |
| :---------------------------- | :-------------------------------------------------------------------------------------------------------------------------- | :---: | :-------------------------: | :-----------: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------: | :--------: | :----: |
| **Gate 0**                    | `simple-task` / `terminus-2` (smoke, `offload_params=false`)                                                                |   1   |          13 (`v0`)          |       4       | `reward=1.00`, `behave_imp_weight=0.9982`, disk sync `23.5s`                                                                                                                                                                                                               |     `0.0263`      | `74.46 GB` |  PASS  |
| **Track 1A**                  | `simple-task` / `terminus-2` (`harbor_1gpu.yaml`)                                                                           |   2   |        25 (`v0–v1`)         |       8       | `reward=1.00`, `behave_imp_weight=0.9925–0.9987`                                                                                                                                                                                                                           |  `0.0254–0.0257`  | `44.81 GB` |  PASS  |
| **Track 1B**                  | `multi-reward` (`0.7*correctness + 0.3*performance`)                                                                        |   2   |        42 (`v0–v1`)         |       8       | Step 0 `1.00`; Step 1 `0.75*0.7 + 1.00*0.3 = 0.8250`                                                                                                                                                                                                                       |  `0.0157–0.0158`  | `68.72 GB` |  PASS  |
| **Track 1C**                  | `terminal-bench-sample@2.0` (Harbor Registry, 10 tasks)                                                                     |   2   |        116 (`v0–v1`)        |       8       | Step 0 `0.25`, Step 1 `0.00`; verified P1-1 reward preservation & `system_failure_reject`                                                                                                                                                                                  |  `0.0105–0.0112`  | `68.04 GB` |  PASS  |
| **Track 1D**                  | `simple-task` / `mini-swe-agent` (Tier 2a Docker)                                                                           |   2   |        25 (`v0–v1`)         |       8       | `reward=1.00`; verified host-IP rewrite, `extra_allowed_hosts`, & P1-2 temp warning                                                                                                                                                                                        |  `0.0285–0.0331`  | `41.39 GB` |  PASS  |
| **Track 2 (Dr. GRPO, 25-st)** | Disjoint 41 non-core TB 1.0 train / 10 `terminal-bench-core==0.1.1` eval (`tbench1_grpo_qwen35_4b_1gpu.yaml`, `all_passed`) |  25   | 1,876 (`v0–v24`) + 180 eval |     2,056     | **0 collapse warnings**, **0 subnet errors**; held-out core `pass@1` rose `40.0% ± 10.0 pp` (Update 0) → **`56.7%`** (Updates 10 & 15) → **`53.3% ± 6.7 pp`** (Update 25, `+13.3 pp`); eval turns dropped monotonically `22.80 → 19.53`; `behave_imp_weight=1.0000–1.0029` |  `0.0004–0.0051`  | `~74.2 GB` |  PASS  |
| **Track 2 (legacy HPs)**      | 58 TB 1.0 tasks (`tbench1_align_h100.yaml`, `lr=1.7e-5`, `eps_clip=0.4`, `adv_norm=batch`, `reward_scaling=10`)             |  10   |        160 (`v0–v9`)        |      160      | Systems audit PASS, but **24 collapse warnings** (`v4–v9` gibberish `<tool_call>` loops, `0/96` full passes, mean `pass_ratio=0.1280` on `v4–v9`)                                                                                                                          |  `0.0014–0.0181`  | `63.73 GB` | PASS\* |

\*Held-out `terminal-bench-core==0.1.1` evaluation (`10` disjoint core tasks × `3`
repeats per checkpoint = `30` rollouts/checkpoint, fixed `temperature=1.0`,
`top_p=1.0`):

|     RL Update      | Held-Out `pass@1` (± SE) | Repeat Scores (`k=3`) | Held-Out `pass_ratio` | Eval Mean Turns | Core Tasks Solved (`≥1/3`) |
| :----------------: | :----------------------: | :-------------------: | :-------------------: | :-------------: | :------------------------: |
|    **0** (base)    |    `40.0% ± 10.0 pp`     |   `30% / 60% / 30%`   |       `0.5806`        |     `22.80`     |          `6 / 10`          |
| **5** (warmup end) |     `36.7% ± 3.3 pp`     |   `30% / 40% / 40%`   |       `0.5889`        |     `21.47`     |          `5 / 10`          |
|       **10**       |   **`56.7% ± 3.3 pp`**   |   `50% / 60% / 60%`   |     **`0.6935`**      |     `20.90`     |        **`8 / 10`**        |
|       **15**       |   **`56.7% ± 6.7 pp`**   |   `50% / 70% / 50%`   |       `0.6444`        |     `20.37`     |        **`8 / 10`**        |
|       **20**       |     `46.7% ± 6.7 pp`     |   `40% / 60% / 40%`   |       `0.6306`        |     `19.73`     |          `6 / 10`          |
|   **25** (final)   |   **`53.3% ± 6.7 pp`**   |   `60% / 40% / 60%`   |       `0.6787`        |   **`19.53`**   |        **`8 / 10`**        |

![Track 2 Terminal-Bench 1.0 25-step Dr. GRPO held-out core eval and training audit](harbor_tbench_reward.png)

## Online Proxy Mode (Decoupled Harbor Driver)

When running AReaL in `rollout.agent.mode=online`, launch the trainer first and then
drive Harbor trials from any CPU node:

```bash
python3 examples/harbor/online_driver.py \
    --gateway-url http://<areal-gateway-host>:<port> \
    --admin-key <admin-api-key> \
    --dataset terminal-bench@2.0 \
    --agent terminus-2 \
    --env docker \
    --concurrency 8 \
    --epochs 3
```

## Testing & Verification

Run the CPU-only unit test suite (requires no GPU or Docker; Harbor-dependent tests
automatically skip if `harbor` is not installed):

```bash
pytest -v tests/test_harbor_workflow.py
```

## Files

| File                                       | Description                                                                                                                                   |
| :----------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------- |
| `config.py`                                | `HarborConfig` dataclass with validation (zero heavy dependencies)                                                                            |
| `ppo_config.py`                            | `HarborPPOConfig` extending AReaL `PPOConfig`                                                                                                 |
| `dataset.py`                               | Local `task.toml` scanner, Harbor Registry downloader, manifest loader, HF Dataset builder, Docker/compose image pre-builder                  |
| `workflow.py`                              | `HarborAgentWorkflow` (proxy URL/protocol resolution, concurrency semaphore, failure classification, cleanup)                                 |
| `train.py`                                 | `PPOTrainer` entrypoint for Harbor tasks (fail-fast config validation and ephemeral `admin_api_key` in inline mode)                           |
| `camel_harbor_agent.py`                    | `CamelHarborAgent` (Harbor `BaseAgent` matching `examples/terminal_bench` prompt, persistent shell/tmux tools, and parse recovery)            |
| `tb1_pass_ratio_verifier.py`               | `TB1PassRatioVerifier` (dense `pass_ratio` + `all_passed` Harbor verifier)                                                                    |
| `online_driver.py`                         | Standalone async Harbor driver for AReaL online proxy mode                                                                                    |
| `configs/harbor_1gpu.yaml`                 | 1× GPU GRPO config for `Qwen/Qwen3.5-4B` without offloading (`enable_offload: false`, `weight_update_mode: disk`)                             |
| `configs/harbor_2gpu_disagg.yaml`          | 2× GPU disaggregated GRPO config (dedicated SGLang + FSDP2 with XCCL sync)                                                                    |
| `configs/terminus2_docker_grpo.yaml`       | Multi-GPU `terminus-2` + Docker GRPO config                                                                                                   |
| `configs/terminus2_daytona_grpo.yaml`      | Multi-GPU `terminus-2` + Daytona/cloud sandbox GRPO config                                                                                    |
| `configs/installed_agent_docker.yaml`      | Tier 2 container-installed agent (`mini-swe-agent`, `claude-code`, `codex`) config                                                            |
| `configs/tbench1_grpo_qwen35_4b_1gpu.yaml` | Recommended 1× H100 Dr. GRPO + DAPO Clip-Higher Terminal-Bench 1.0 config for `Qwen/Qwen3.5-4B` (`CamelHarborAgent` + `TB1PassRatioVerifier`) |
| `configs/tbench1_align_h100.yaml`          | 2× H100/H200 legacy Terminal-Bench 1.0 alignment config (`CamelHarborAgent` + `TB1PassRatioVerifier`)                                         |
| `scripts/compare_tbench_alignment.py`      | Rollout JSONL integrity auditor, RL collapse detector, held-out `eval-rollout` `pass@1 ± SE` aggregator, and 2/3-panel audit plotter          |
| `harbor_tbench_reward.png`                 | 25-step Track 2 Dr. GRPO held-out core `pass@1 ± SE` and training audit figure on 1× H100 (`Qwen/Qwen3.5-4B`)                                 |
| `tests/test_harbor_workflow.py`            | CPU-only unit test suite (pure-Python tests run without `harbor`; full suite runs with `harbor`)                                              |
