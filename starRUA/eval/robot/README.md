# Robot task evaluation

Robot task evaluation runs a closed loop. The model observes the simulator, generates an action, and receives the next observation. The benchmark scores whether the task succeeds. To evaluate math, knowledge and visual question answering, use the [general capabilities evaluation](../general/README.md).

## Evaluate a StarRUA checkpoint on LIBERO

The default `libero` command runs locally with the StarVLA LIBERO environment and a Hugging Face checkpoint. It restores the official initial state, waits ten simulation steps, and supplies the task, measured robot state and two oriented 512×512 camera frames (agent view, then wrist) to the example Qwen3.5 policy. The policy retains the previous turns and generates a JSON arm and gripper command. A controller converts that command into native seven-dimensional LIBERO actions, checks the environment for success, and returns the observed result for the next decision. [Evaluation loop](../../../benchmarks/LIBERO/eval_libero.py) · [Dialogue and action parser](../../../benchmarks/LIBERO/starrua_libero_policy.py) · [Motion controller](../../../benchmarks/LIBERO/starrua_libero_control.py) · [Shared environment setup](../../../benchmarks/LIBERO/libero_env.py)

Install the standard StarVLA LIBERO simulator and its rendering dependencies, and use a model environment with the Qwen3.5 Transformers, PyTorch and Accelerate versions from the [StarRUA training guide](../../../README.md). The policy runs in a local subprocess. If the simulator and model use different environments, set `LIBERO_PYTHON` to the simulator's Python executable and `POLICY_PYTHON` to the model's. The launcher uses `python` on your path by default. If you omit `POLICY_PYTHON`, the model uses the simulator’s interpreter. The native entry needs the exported model, upstream LIBERO assets and a working headless renderer. [LIBERO installation](../../../benchmarks/LIBERO/README.md)

Run one complete trial with a hosted OpenAI-compatible VLM service (`vLLM`, `SGLang`, or any OpenAI chat-completions endpoint):

```bash
export VLM_BASE_URL=http://127.0.0.1:8000/v1
export MODEL=Qwen3.5-9B
export RUN=./results/starrua-libero-goal-0
bash starRUA/eval/robot/eval_robot_tasks.sh libero \
    --suite libero_goal --task-ids 0 --trial-ids 0 --sample --seed 7
```

Or run locally with a Hugging Face checkpoint from the repository root (`MODEL=./checkpoints/final_model`, leaving `VLM_BASE_URL` unset). [VLM service client](../../agent/client.py)

To evaluate the historical 100 Goal initial states, select `--suite libero_goal --task-ids 0-9 --trial-ids 40-49`. With no selectors the evaluator covers Goal, Spatial, Object and Long (2,000 trials). To use an existing standard LIBERO manifest, pass `--episodes path/to/episodes.json` or set `EPISODES`. The manifest supplies the suite, task and trial IDs for that run. The native policy uses greedy generation and allows 8,192 new tokens per decision by default. For a smoke test, `--max-turns 2` or `--max-steps 10` caps the trial. A capped trial is scored by whether it actually completes the task within its cap.

Use a fresh results directory. `episodes.jsonl` records each completed trial, including generated responses, parsed actions, observed state, native step counts and stop reason. `summary.json` reports successes, trials and success rates overall and per suite. Generation stops at Qwen’s assistant message terminator (`<|im_end|>`) or the checkpoint’s EOS token. The next user turn is built from the simulator. Invalid or incomplete actions end a trial without executing the proposed action. With `--sample --seed 7`, the evaluator samples at temperature 1.0 and top-p 0.95. Each trial resets the sampling seed so running a single trial gives it the same random stream as selecting it in a panel. The native summary records the decoding mode and seed. Use the archived backend, episode manifest and decoding settings below when reproducing the historical scores.

## LIBERO-Plus and LIBERO-Pro

`libero_plus` and `libero_pro` use the native StarRUA evaluator by default. Each adapter loads its own tasks and initial states. They share the Qwen dialogue, JSON action parser, motion controller and success accounting with standard LIBERO. [Plus adapter](../../../benchmarks/LIBERO-plus/libero_plus.py) · [Pro adapter](../../../benchmarks/LIBERO/libero_pro.py) · [Episode selection](../../../benchmarks/LIBERO/libero_episodes.py)

For StarVLA policies that return numeric action chunks via the policy server, the repository also includes the [LIBERO-Plus benchmark driver](../../../benchmarks/LIBERO-plus/README.md).

All three upstream simulators install a package named `libero`. Use a separate simulator Python and LIBERO configuration directory for each fork. Point `LIBERO_CONFIG_PATH` to the directory containing its `config.yaml` and configure that file to use the same fork's tasks and assets. The Plus simulator requires its variant catalog, assets and ImageMagick with Wand. The Pro simulator requires the perturbed BDDL and initial-state files as well as the source checkout. The native Pro adapter was tested with PyTorch 2.5.1 in the simulator environment. The policy Python can use a newer PyTorch. [LIBERO-Plus source](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) · [LIBERO-Pro source](https://github.com/Zxy-MLlab/LIBERO-PRO/tree/eafdb809426b13153aa1e4c42d6601844217dfec) · [Pro task assets](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/tree/c86fc3b8293185a6f373677018ff3e37f8391602)

Set `MODEL` and `POLICY_PYTHON` as above. In these examples `PLUS_PYTHON` and `PRO_PYTHON` are your simulator executables, and `PLUS_CONFIG` and `PRO_CONFIG` are their respective configuration directories. Each command evaluates one complete trial.

```bash
launcher=starRUA/eval/robot/eval_robot_tasks.sh
LIBERO_PYTHON="$PLUS_PYTHON" LIBERO_CONFIG_PATH="$PLUS_CONFIG" RUN=./results/starrua-plus \
    bash "$launcher" libero_plus --suite libero_goal --category background --task-ids 0 --trial-ids 0 --sample
LIBERO_PYTHON="$PRO_PYTHON" LIBERO_CONFIG_PATH="$PRO_CONFIG" RUN=./results/starrua-pro \
    bash "$launcher" libero_pro --suite libero_goal --perturbation lan --task-ids 0 --trial-ids 0 --sample
```

- **Plus.** Each task ID identifies a variant in the installed catalog. Select `background`, `robot`, `camera`, `language`, `noise`, `layout` or `light` with `--category`. Explicit task IDs must belong to the selected categories. The default panel uses trial 0 for all 10,030 variants. Layout variants have a single initial state. The adapter applies seeded sensor noise to the agent view and omits the default camera-axis description when the viewpoint changes the axes shown.
- **Pro.** A case is identified by suite, perturbation, task and trial. Select `none`, `lan`, `object`, `swap` or `task` with `--perturbation`. Language and task variants use the instruction from their perturbed BDDL. The full selection has 10,000 trials, including 2,000 original tasks. Use `--perturbation lan,object,swap,task` to select the 8,000 perturbed trials.
- **Outputs.** Each episode records its benchmark, suite, category or perturbation, task ID and trial ID. The summary also breaks down success by `by_category` for Plus and `by_perturbation` for Pro. Both accept matching JSON manifests via `--episodes`. Use a fresh `RUN` for each evaluation.

## Multi-benchmark evaluation with a VLM service

Serve any RUA checkpoint with vLLM or SGLang using [serve_vlm.sh](../../../scripts/serve_vlm.sh):

```bash
# GPU host (supports vllm or sglang)
TP_SIZE=1 MAX_MODEL_LEN=65536 MAX_IMAGES=128 \
    bash scripts/serve_vlm.sh vllm ./checkpoints/final_model
```

The launcher passes the server the chat template used in training, which keeps the reasoning of earlier turns. With another launcher, pass the output of `python -m starRUA.data.chat_template MODEL` as `--chat-template`. [Chat template](../../data/chat_template.py)

Then run any benchmark adapter from its simulator environment against `VLM_BASE_URL` via [cli.py](cli.py) and [runner.py](runner.py). All 16 benchmarks keep their own adapters under [benchmarks/](../../../benchmarks/README.md) (`libero`, `libero_plus`, `libero_pro`, `vla_arena`, `metaworld`, `simpler_env`, `calvin`, `robocasa365`, `robocasa_tabletop`, `robotwin`, `domino`, `robodojo`, `behavior`, `simple`, `humano`, `evodexbench`, `vln_ce`).

```bash
export VLM_BASE_URL=http://127.0.0.1:8000/v1
export MODEL=Qwen3.5-9B

# Real simulator evaluation (run inside the benchmark's simulator environment)
RUN=./results/metaworld bash starRUA/eval/robot/eval_robot_tasks.sh metaworld --suite easy --episodes-per-task 2
RUN=./results/vla_arena bash starRUA/eval/robot/eval_robot_tasks.sh vla_arena --suite safety_static_obstacles --level 0
RUN=./results/simpler   bash starRUA/eval/robot/eval_robot_tasks.sh simpler_env --suite widowx_spoon_on_towel --policy-setup widowx_bridge
RUN=./results/robocasa  bash starRUA/eval/robot/eval_robot_tasks.sh robocasa365 --suite robocasa/OpenDrawer

# Verify VLM service + prompt/JSON parsing without installing a simulator
RUN=./results/dryrun bash starRUA/eval/robot/eval_robot_tasks.sh metaworld --dry-run-dummy --check-service
```

[VLM server launcher](../../../scripts/serve_vlm.sh) · [Generic runner](runner.py) · [CLI dispatcher](cli.py) · [starRoboEval bridge](starroboeval.py)

## Connect to starRoboEval (14 isolated benchmark services)

To evaluate a StarRUA VLM service across all 14 isolated simulation benchmarks maintained in [starVLA/starRoboEval](https://github.com/starVLA/starRoboEval) (including RoboTwin, RoboDojo, BEHAVIOR, SIMPLE, DOMINO, and VLN-CE), use [starroboeval.py](starroboeval.py):

```bash
export RSI_SIM_SERVER_TOKEN=<token>
export VLM_BASE_URL=http://127.0.0.1:8000/v1
export MODEL=Qwen3.5-9B

bash starRUA/eval/robot/eval_robot_tasks.sh starroboeval \
    --sim-server http://127.0.0.1:8765 --benchmark libero \
    --seed 7 --episodes 5 --output-dir ./results/starroboeval --run-id starrua-libero
```

## Replay an archived evaluation

To reproduce a historical LIBERO score in its archived Ray environment, use the run's model, episode manifest and decoding settings. Pass `--backend pear` immediately after `libero`, `libero_plus` or `libero_pro` to select the historical rollout protocol. For RoboDojo and RoboLab this is the default protocol. The launcher reads `PEAR_ROOT`, `WORK_DIR`, `MODEL` and `RUN` from that environment and accepts `EPISODES` for an explicit manifest. [Launcher](eval_robot_tasks.sh) · [Archived 9B model profile](../../../benchmarks/LIBERO/qwen35_9b.sh)

## Recorded LIBERO results

| Checkpoint and evaluation protocol | Standard LIBERO-Long | LIBERO-Plus | LIBERO-Pro |
| --- | --- | --- | --- |
| StarRUA Qwen3.5-9B, compact LIBERO, step 580 | 27.0% | 64% (fixed subset) | 56% (fixed subset) |
| StarRUA Qwen3.5-9B, expanded LIBERO, step 873 | 25.2% | — | — |
| StarRUA Qwen3.5-9B, mixed trajectories, step 965 | 137/500 (27.4%), archived rollout protocol | No verified score for this checkpoint | No verified score for this checkpoint |
| ShareRUA Qwen3.5-9B, step 480, archived paired camera panel | — | Original view 15/40 (37.5%), perturbed camera 8/40 (20.0%) | No verified score for this checkpoint |
| PEAR Qwen3.8-27B LIBERO-only, step 225, xhigh, fixed stratified subsets | — | 15/28 (53.6%) | 10/16 (62.5%) |

The 580-, 873- and 965-step Qwen3.5 runs each evaluated LIBERO-Long on 500 initial states. All three training indices exclude LIBERO-Long trajectories. Some expanded training examples came from a policy that had previously trained on Long. [Epoch results and general capabilities](../../../README.md#standard-libero-results)

The step-480 Plus panel runs the same 40 tasks and initial states under two camera views. The step-225 subsets cover four suites with one episode per suite and perturbation category (seven categories for Plus and four for Pro). The panels and checkpoints differ. With the native evaluator, the step-965 checkpoint generated and executed actions on standard LIBERO (two decisions), on a Plus Goal background variant and on a Pro Goal language variant (one simulator step each). These capped checks verify model-to-simulator execution. Full-panel success rates for the step-965 checkpoint on Plus and Pro are still unmeasured.

## RoboCasa365

The archived RoboCasa evaluation used a text policy from the StarVLA-RSI experiment source snapshot. It consumes three camera views and State16 and parses an Action12 response. The snapshot's `run.py` covers the fixed 16-scenario unseen panel. The 340 seen and 160 unseen panels use separate archived drivers. Reproducing those results requires the matching policy, simulator and episode panel from that run.

For closed-loop evaluation against an OpenAI-compatible VLM service, use the [RoboCasa365 RUA adapter](../../../benchmarks/Robocasa_365/rua_adapter.py).
