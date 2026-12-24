# StarRUA Benchmarks

Each directory here contains the simulator-specific adapter, low-level controller, and environment setup for one robot benchmark. The benchmark-agnostic VLM client and turn-level evaluation loop live in [starRUA/agent/](../starRUA/agent/client.py) and [starRUA/eval/robot/](../starRUA/eval/robot/runner.py).

## Supported benchmarks

| Benchmark | Directory | Action space | Entry |
| --- | --- | --- | --- |
| LIBERO / LIBERO-Pro | [LIBERO/](LIBERO/) | Panda 7-DoF OSC (`arm` + `gripper`) | `bash starRUA/eval/robot/eval_robot_tasks.sh libero` / `libero_pro` |
| LIBERO-Plus | [LIBERO-plus/](LIBERO-plus/) | Panda 7-DoF OSC + 7 perturbation categories | `bash starRUA/eval/robot/eval_robot_tasks.sh libero_plus` |
| VLA-Arena | [VLA-Arena/](VLA-Arena/) | Panda 7-DoF OSC | `bash starRUA/eval/robot/eval_robot_tasks.sh vla_arena` |
| MetaWorld MT50 | [MetaWorld/](MetaWorld/) | Sawyer 4-DoF (`arm.xyz` + `gripper`) | `bash starRUA/eval/robot/eval_robot_tasks.sh metaworld` |
| SimplerEnv | [SimplerEnv/](SimplerEnv/) | WidowX / Google Robot 7-DoF EEF | `bash starRUA/eval/robot/eval_robot_tasks.sh simpler_env` |
| CALVIN | [calvin/](calvin/) | Panda 7-DoF EEF (1–5 task chains) | `bash starRUA/eval/robot/eval_robot_tasks.sh calvin` |
| RoboCasa365 | [Robocasa_365/](Robocasa_365/) | PandaOmron 12-DoF (`arm` + `gripper` + `base` + `control_mode`) | `bash starRUA/eval/robot/eval_robot_tasks.sh robocasa365` |

## Quick start with vLLM / SGLang

```bash
# 1) Serve a RUA checkpoint on your GPU host
bash scripts/serve_vlm.sh vllm /path/to/checkpoint

# 2) Run any benchmark from its simulator environment
export VLM_BASE_URL=http://127.0.0.1:8000/v1
export MODEL=Qwen3.5-9B
RUN=./results/libero bash starRUA/eval/robot/eval_robot_tasks.sh libero --suite libero_goal --task-ids 0 --trial-ids 0
```

## Evaluate across 14 isolated benchmarks via starRoboEval

For the full 14-benchmark suite (adding RoboTwin, RoboDojo, BEHAVIOR, RoboCasa Tabletop, SIMPLE, DOMINO, and VLN-CE behind isolated benchmark services), connect StarRUA to [starVLA/starRoboEval](https://github.com/starVLA/starRoboEval) via [starRUA/eval/robot/starroboeval.py](../starRUA/eval/robot/starroboeval.py):

```bash
# Terminal 1 (starRoboEval): start any of the 14 benchmark services
rsi-bench serve --benchmark robocasa365 --port 8765 ...

# Terminal 2 (GPU host): serve your StarRUA VLM checkpoint
bash scripts/serve_vlm.sh vllm /path/to/checkpoint

# Terminal 3 (driver): evaluate StarRUA against the starRoboEval service
export RSI_SIM_SERVER_TOKEN=<token>
export VLM_BASE_URL=http://127.0.0.1:8000/v1
export MODEL=Qwen3.5-9B
bash starRUA/eval/robot/eval_robot_tasks.sh starroboeval \
  --sim-server http://127.0.0.1:8765 --benchmark robocasa365 \
  --seed 7 --episodes 5 --output-dir ./results/starroboeval --run-id starrua-rc365
```

## Adding a new standalone benchmark

1. Create `benchmarks/<Name>/rua_adapter.py` subclassing `RUABenchmarkAdapter` from [starRUA/eval/robot/runner.py](../starRUA/eval/robot/runner.py).
2. Implement `camera_descriptions()`, `observe()`, `validate_action()`, and `execute()` (keep simulator imports lazy inside methods).
3. Register the adapter path in `BENCHMARK_ADAPTERS` inside [starRUA/eval/robot/cli.py](../starRUA/eval/robot/cli.py).
