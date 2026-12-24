# StarRUA Benchmarks

Each directory contains the simulator-specific RUA adapter, action/observation schema, and evaluation instructions for one benchmark. The benchmark-agnostic VLM client and turn-level runner live in [starRUA/agent/](../starRUA/agent/client.py) and [starRUA/eval/robot/](../starRUA/eval/robot/runner.py).

## Supported benchmarks (16)

| Benchmark | Directory | Embodiment / Action space | Entry (`eval_robot_tasks.sh`) |
| --- | --- | --- | --- |
| LIBERO & LIBERO-Pro | [LIBERO/](LIBERO/README.md) | Franka Panda 7-DoF OSC (`arm` + `gripper`) | `libero` / `libero_pro` |
| LIBERO-Plus | [LIBERO-plus/](LIBERO-plus/README.md) | Franka Panda 7-DoF OSC + 7 OOD perturbations | `libero_plus` |
| VLA-Arena | [VLA-Arena/](VLA-Arena/README.md) | Franka Panda 7-DoF OSC (11 suites, L0–L2) | `vla_arena` |
| MetaWorld MT50 | [MetaWorld/](MetaWorld/README.md) | Sawyer 4-DoF (`arm.xyz` + `gripper`) | `metaworld` |
| SimplerEnv | [SimplerEnv/](SimplerEnv/README.md) | WidowX / Google Robot 7-DoF EEF | `simpler_env` |
| CALVIN | [calvin/](calvin/README.md) | Franka Panda 7-DoF EEF (1–5 task chains) | `calvin` |
| RoboCasa365 | [Robocasa_365/](Robocasa_365/README.md) | PandaOmron 12-DoF mobile single-arm | `robocasa365` |
| RoboCasa Tabletop | [Robocasa_tabletop/](Robocasa_tabletop/README.md) | GR1 29-DoF bimanual tabletop | `robocasa_tabletop` |
| RoboTwin 2.0 | [Robotwin/](Robotwin/README.md) | Bimanual 14-DoF joints + grippers | `robotwin` |
| DOMINO | [DOMINO/](DOMINO/README.md) | Dynamic-object bimanual 14-DoF | `domino` |
| RoboDojo | [RoboDojo/](RoboDojo/README.md) | ARX X5 bimanual 14-DoF | `robodojo` |
| BEHAVIOR-1K | [Behavior/](Behavior/README.md) | R1Pro 23-DoF mobile bimanual | `behavior` |
| SIMPLE | [SIMPLE/](SIMPLE/README.md) | Unitree G1 whole-body humanoid | `simple` |
| HUMANO | [HUMANO/](HUMANO/README.md) | Whole-body humanoid (8 ID/OOD suites) | `humano` |
| EvoDexBench | [EvoDexBench/](EvoDexBench/README.md) | Dexterous wrist + 6-synergy hand | `evodexbench` |
| VLN-CE | [VLN-CE/](VLN-CE/README.md) | Habitat indoor discrete navigation | `vln_ce` |

## Quick start with vLLM / SGLang

```bash
# 1) Serve a RUA checkpoint on your GPU host
bash scripts/serve_vlm.sh vllm /path/to/checkpoint

# 2) Run any benchmark from its simulator environment (or pass --dry-run-dummy without a simulator)
export VLM_BASE_URL=http://127.0.0.1:8000/v1
export MODEL=Qwen3.5-9B
RUN=./results/libero bash starRUA/eval/robot/eval_robot_tasks.sh libero --suite libero_goal --task-ids 0 --trial-ids 0
```

## Evaluate across 14 isolated benchmarks via starRoboEval

Connect StarRUA directly to any isolated benchmark service in [starVLA/starRoboEval](https://github.com/starVLA/starRoboEval) via [starRUA/eval/robot/starroboeval.py](../starRUA/eval/robot/starroboeval.py):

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
