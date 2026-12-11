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
   `httpx==0.28.1` alongside SGLang `0.5.10` / `areal-runtime:dev-sglang` without
   `openai`/`litellm` dependency conflicts):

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
     `sglang.mem_fraction_static: 0.35`, `actor.weight_update_mode: disk`,
     `actor.optimizer_dtype: bfloat16`, `actor.optimizer.type: adam_bf16`, and
     `rollout.max_head_offpolicyness: 0`. On 48 GB GPUs, pass
     `actor.fsdp.offload_params=true` to reduce FSDP2 parameter VRAM.
   - External Harbor agents strip `reasoning_content` across turns, so configs use
     `rollout.agent.chat_template_type: hf` and
     `rollout.agent.export_style: individual`. For `Qwen/Qwen3.5-4B`, `harbor_1gpu.yaml`
     uses `rollout.agent.tool_call_parser: qwen3_coder` and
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

## Track 2: Terminal-Bench 1.0 Alignment (`CamelHarborAgent` + `TB1PassRatioVerifier`)

`examples/harbor/configs/tbench1_align_h100.yaml` uses the same PPO/GRPO loss
hyperparameters, developer prompt framing, 4 shell tools, dense `pass_ratio` reward, and
Parquet manifest prompt ordering as [`examples/terminal_bench/`](../terminal_bench/)
adapted to 2× H100/H200 GPUs (whereas `examples/terminal_bench/config_tb_sglang.yaml`
targets 8 GPUs with `n_samples=2` / `n_trajs=4`):

```bash
python3 examples/harbor/train.py \
    --config examples/harbor/configs/tbench1_align_h100.yaml \
    harbor.dataset_source=/path/to/harbor_tb1_easy \
    harbor.manifest_parquet=/path/to/tbench-selected-tasks-easy.parquet
```

To run Track 2 on a **single 80 GB GPU without offloading** using `Qwen/Qwen3.5-4B`
(`batch_size=4`, `n_samples=4`):

```bash
python3 examples/harbor/train.py \
    --config examples/harbor/configs/tbench1_align_h100.yaml \
    experiment_name=harbor-track2-tb1-qwen3-5-4b \
    harbor.dataset_source=/path/to/harbor_tb1_easy \
    harbor.manifest_parquet=/path/to/tbench-selected-tasks-easy.parquet \
    cluster.n_gpus_per_node=1 \
    enable_offload=false \
    actor.path=Qwen/Qwen3.5-4B \
    actor.weight_update_mode=disk \
    +actor.optimizer_dtype=bfloat16 \
    actor.optimizer.type=adam_bf16 \
    actor.fsdp.per_layer_optim_step=false \
    rollout.max_head_offpolicyness=0 \
    rollout.agent.tool_call_parser=qwen3_coder \
    +rollout.agent.chat_template_type=hf \
    gconfig.max_tokens=20480 \
    actor.mb_spec.max_tokens_per_mb=20480 \
    harbor.agent_kwargs.max_total_tokens=19000 \
    harbor.agent_kwargs.max_iteration=25 \
    +sglang.attention_backend=null \
    sglang.context_length=24576 \
    sglang.mem_fraction_static=0.35 \
    train_dataset.batch_size=4 \
    gconfig.n_samples=4 \
    total_train_steps=10 \
    harbor.max_concurrent_trials=8
```

Audit any run and generate `rollout_audit_summary.json`, `per_step_metrics.csv`, and
`harbor_tbench_reward.png`:

```bash
python3 examples/harbor/scripts/compare_tbench_alignment.py \
    --rollout-dir /tmp/areal/experiments/logs/<user>/<exp>/<trial>/rollout \
    --trials-dir /tmp/areal/experiments/<exp>/<trial>/harbor_trials \
    --output-dir /tmp/areal/experiments/audits/<name> \
    --expected-min-versions 10
```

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

| File                                  | Description                                                                                                                        |
| :------------------------------------ | :--------------------------------------------------------------------------------------------------------------------------------- |
| `config.py`                           | `HarborConfig` dataclass with validation (zero heavy dependencies)                                                                 |
| `ppo_config.py`                       | `HarborPPOConfig` extending AReaL `PPOConfig`                                                                                      |
| `dataset.py`                          | Local `task.toml` scanner, Harbor Registry downloader, manifest loader, HF Dataset builder, Docker/compose image pre-builder       |
| `workflow.py`                         | `HarborAgentWorkflow` (proxy URL/protocol resolution, concurrency semaphore, failure classification, cleanup)                      |
| `train.py`                            | `PPOTrainer` entrypoint for Harbor tasks (fail-fast config validation and ephemeral `admin_api_key` in inline mode)                |
| `camel_harbor_agent.py`               | `CamelHarborAgent` (Harbor `BaseAgent` matching `examples/terminal_bench` prompt, persistent shell/tmux tools, and parse recovery) |
| `tb1_pass_ratio_verifier.py`          | `TB1PassRatioVerifier` (dense `pass_ratio` + `all_passed` Harbor verifier)                                                         |
| `online_driver.py`                    | Standalone async Harbor driver for AReaL online proxy mode                                                                         |
| `configs/harbor_1gpu.yaml`            | 1× GPU GRPO config for `Qwen/Qwen3.5-4B` without offloading (`enable_offload: false`, `weight_update_mode: disk`)                  |
| `configs/harbor_2gpu_disagg.yaml`     | 2× GPU disaggregated GRPO config (dedicated SGLang + FSDP2 with XCCL sync)                                                         |
| `configs/terminus2_docker_grpo.yaml`  | Multi-GPU `terminus-2` + Docker GRPO config                                                                                        |
| `configs/terminus2_daytona_grpo.yaml` | Multi-GPU `terminus-2` + Daytona/cloud sandbox GRPO config                                                                         |
| `configs/installed_agent_docker.yaml` | Tier 2 container-installed agent (`mini-swe-agent`, `claude-code`, `codex`) config                                                 |
| `configs/tbench1_align_h100.yaml`     | 2× H100/H200 Terminal-Bench 1.0 alignment config (`CamelHarborAgent` + `TB1PassRatioVerifier`)                                     |
| `scripts/compare_tbench_alignment.py` | Rollout JSONL integrity auditor, per-step CSV exporter, and reward curve plotter                                                   |
| `tests/test_harbor_workflow.py`       | CPU-only unit test suite (pure-Python tests run without `harbor`; full suite runs with `harbor`)                                   |
