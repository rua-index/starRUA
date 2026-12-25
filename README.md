<p align="center">
  <img src="assets/logo.svg" alt="StarRUA Logo" width="11%">
</p>
<h1 align="center">StarRUA: A Minimal, Scalable SFT Baseline for Open-Source Robot-Use Agents</h1>

<p align="center">
  <a href="https://github.com/rua-index/starRUA"><img src="https://img.shields.io/badge/GitHub-rua--index%2FstarRUA-2563EB?style=for-the-badge&logo=github" alt="GitHub"></a>
  <a href="https://huggingface.co/shareRUA"><img src="https://img.shields.io/badge/HuggingFace-shareRUA-F97316?style=for-the-badge&logo=huggingface" alt="shareRUA on Hugging Face"></a>
  <a href="https://github.com/starVLA/starVLA"><img src="https://img.shields.io/badge/Spun%20out%20from-StarVLA-0D9488?style=for-the-badge" alt="StarVLA"></a>
</p>

StarRUA trains open-source VLMs directly as multi-turn robot-use agents—scaling long-horizon trajectory SFT on `verl` and evaluating through OpenAI-compatible VLM serving (`vLLM` / `SGLang`) across standalone benchmarks and [starRoboEval](https://github.com/starVLA/starRoboEval).

<a name="training-and-evaluation-workflow"></a>

## 1. From Toy Quick Start to RUA Scaling

Click any step below to view its animation:

<details>
<summary><strong>01 · Teach an Open VLM</strong> — closed-loop visual control with multi-turn trajectory SFT, without adding a custom action head</summary>
<p align="center"><img src="assets/starrua-01-overview.gif" alt="Step 01: Multi-turn SFT teaches an open VLM to control a robot arm."></p>
</details>

<details>
<summary><strong>02 · Toy Quick Start (Train)</strong> — compact 3-suite LIBERO (<code>4,147</code> trajectories) trained end-to-end with <code>verl FSDP2 + Ulysses SP</code>, scaling up to <code>152K</code> tokens / <code>66</code> frames</summary>
<p align="center"><img src="assets/starrua-02-quickstart.gif" alt="Step 02: Compact LIBERO toy set trains a baseline agent in 5 GPU-hours."></p>
</details>

<details>
<summary><strong>03 · Multi-Axis Eval &amp; Model Scaling</strong> — in-domain control (<code>56%–97%</code>), <strong>5-way zero-shot OOD extrapolation</strong> (<code>LIBERO-Long/Plus/Pro</code>, <code>VLA-Arena</code>, <code>RoboLab-120</code>), and general VLM QA retention across <code>0.8B–35B</code></summary>
<p align="center"><img src="assets/starrua-03-eval.gif" alt="Step 03: Multi-axis evaluation across in-domain suites, 5 OOD benchmarks, and general VLM QA."></p>
</details>

<details>
<summary><strong>04 · Scale Diverse RUA Data</strong> — keep the SFT loop fixed and mix diverse RUA datasets (<code>4.1K → 55.8K → 61.7K → 113.7K+</code> across <code>ShareRUA</code>, <code>RoboCasa365</code>, <code>CaPtain</code>, <code>EmbodiedBench</code>, <code>Guava</code>, <code>YAM</code>, or your own rollouts)</summary>
<p align="center"><img src="assets/starrua-04-scaling.gif" alt="Step 04: The same SFT recipe scales from 4.1K to 113.7K+ RUA trajectories."></p>
</details>

<a name="2-quick-start-trajectory-sft-on-libero"></a>

## 2. Quick start

<a name="sft-dataset"></a>

### Supervised fine-tuning dataset

This quick start uses LIBERO trajectories from [`shareRUA/starrua-libero-4k`](https://huggingface.co/datasets/shareRUA/starrua-libero-4k) to illustrate SFT. Each sample covers one interaction from the task instruction to the final action. Each turn pairs two camera views and the robot state with the recorded rationale and arm and gripper command. Both models train on the same three LIBERO suites. The fourth suite, LIBERO-Long, tests whether the policy can use these skills on held-out tasks.

| Training suite | Tasks | Trajectories | Share of trajectories | Action turns | Camera images |
| --- | ---: | ---: | ---: | ---: | ---: |
| Goal | 10 | 1,091 | 26.3% | 10,547 | 21,094 |
| Spatial | 10 | 1,602 | 38.6% | 16,165 | 32,330 |
| Object | 10 | 1,454 | 35.1% | 14,845 | 29,690 |
| **Total** | **30** | **4,147** | **100%** | **41,557** | **83,114** |

<a name="standard-libero-results"></a>

### LIBERO and general capability results

Base denotes the model before trajectory SFT. Numbered epochs show checkpoints trained on the trajectories above. Robot scores report success on completed trials, and question-answering scores report accuracy.

<table>
  <thead>
    <tr>
      <th rowspan="2" scope="col">Model</th>
      <th rowspan="2" scope="col" align="center"><div align="center">Epoch</div></th>
      <th rowspan="2" scope="col" align="center"><div align="center">Global batch size</div></th>
      <th rowspan="2" scope="col" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)" align="center"><div align="center">GPUs × training time</div></th>
      <th colspan="3" scope="colgroup" align="center"><div align="center">LIBERO training suites</div></th>
      <th colspan="5" scope="colgroup" align="center" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><div align="center">Robot generalization</div></th>
      <th colspan="4" scope="colgroup" align="center"><div align="center">General capabilities</div></th>
    </tr>
    <tr>
      <th scope="col">Goal</th><th scope="col">Spatial</th><th scope="col">Object</th>
      <th scope="col" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">LIBERO-Long</th><th scope="col" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">LIBERO-Plus</th><th scope="col" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">LIBERO-Pro</th><th scope="col" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">VLA-Arena</th><th scope="col" bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">RoboLab-120</th>
      <th scope="col">GSM8K</th><th scope="col">MMLU-Pro</th><th scope="col">RealWorldQA</th><th scope="col">ERQA</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Qwen3.5-9B</strong></td><td align="center"><div align="center"><strong>Base</strong></div></td><td align="center"><div align="center"><strong>N/A</strong></div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>N/A</strong></td>
      <td><strong>1%</strong></td><td><strong>0%</strong></td><td><strong>0%</strong></td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td>
      <td><strong>94.31%</strong></td><td><strong>72.40%</strong></td><td><strong>71.63%</strong></td><td><strong>43.75%</strong></td>
    </tr>
    <tr>
      <td>Qwen3.5-9B</td><td align="center"><div align="center">1</div></td><td align="center"><div align="center">8</div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">2 × 2 h 40 min ≈ 5 GPU-h</td>
      <td>56%</td><td>76%</td><td>76%</td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">12%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">39%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">63%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">16%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">2%</td>
      <td>95.83%</td><td>72.64%</td><td>64.31%</td><td>28.00%</td>
    </tr>
    <tr>
      <td><strong>Qwen4-35B-A3B</strong></td><td align="center"><div align="center"><strong>Base</strong></div></td><td align="center"><div align="center"><strong>N/A</strong></div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>N/A</strong></td>
      <td><strong>2%</strong></td><td><strong>0%</strong></td><td><strong>1%</strong></td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>1%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>0%</strong></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)"><strong>4%</strong></td>
      <td><strong>97.04%</strong></td><td><strong>83.09%</strong></td><td><strong>81.96%</strong></td><td><strong>65.25%</strong></td>
    </tr>
    <tr>
      <td>Qwen4-35B-A3B</td><td align="center"><div align="center">1</div></td><td align="center"><div align="center">8</div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">8 × 7 h 44 min ≈ 62 GPU-h</td>
      <td>68%</td><td>81%</td><td>92%</td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">49%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">64%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">63%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">29%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">17%</td>
      <td>96.89%</td><td>82.72%</td><td>77.65%</td><td>50.75%</td>
    </tr>
    <tr>
      <td>Qwen4-35B-A3B</td><td align="center"><div align="center">2</div></td><td align="center"><div align="center">8</div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">8 × 15 h 19 min ≈ 123 GPU-h</td>
      <td>62%</td><td>87%</td><td>97%</td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">46%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">54%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">56%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">22%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">17%</td>
      <td>97.04%</td><td>82.98%</td><td>79.48%</td><td>53.50%</td>
    </tr>
    <tr>
      <td>Qwen4-35B-A3B</td><td align="center"><div align="center">3</div></td><td align="center"><div align="center">8</div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">8 × 22 h 53 min ≈ 183 GPU-h</td>
      <td>66%</td><td>84%</td><td>96%</td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">43%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">57%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">63%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">18%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">16%</td>
      <td>96.82%</td><td>83.23%</td><td>79.74%</td><td>56.25%</td>
    </tr>
    <tr>
      <td colspan="16"><hr /></td>
    </tr>
    <tr>
      <td>Qwen3.5-0.8B</td><td align="center"><div align="center">1</div></td><td align="center"><div align="center">8</div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">2 × 1 h 44 min ≈ 3.5 GPU-h</td>
      <td>39%</td><td>55%</td><td>64%</td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">0%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">32%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">44%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">4%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">1%</td>
      <td>1.21%</td><td>16.59%</td><td>37.25%</td><td>9.75%</td>
    </tr>
    <tr>
      <td>Qwen3.5-4B</td><td align="center"><div align="center">1</div></td><td align="center"><div align="center">8</div></td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">2 × 2 h 14 min ≈ 4.5 GPU-h</td>
      <td>66%</td><td>83%</td><td>87%</td>
      <td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">13%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">43%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">44%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">16%</td><td bgcolor="#f7f7f7" style="background-color: rgba(128, 128, 128, 0.07)">4%</td>
      <td>91.21%</td><td>63.17%</td><td>53.59%</td><td>19.00%</td>
    </tr>
  </tbody>
</table>

**Model scaling in RUA.** Comparing checkpoints across backbone sizes (`Qwen3.5-0.8B` → `4B` → `9B` → `Qwen4-35B-A3B`) demonstrates clear model-scaling behavior: larger VLM backbones substantially improve zero-shot robot generalization (`LIBERO-Long` `0% → 49%`, `VLA-Arena` `4% → 29%`, `RoboLab-120` `1% → 17%`) while preserving general reasoning and visual QA capabilities.

## 3. Train on your own rollouts

Start with trajectories from your robot and choose evaluation tasks that reflect what you want the policy to do. The commands below illustrate the workflow with LIBERO.

<details>
<summary><strong>1. Collect SFT data</strong></summary>

Export each demonstration or policy interaction as one chronological JSONL record. Use the action format accepted by your deployment controller. User turns carry camera views, robot state and execution feedback. Assistant turns record the next action and any available reasoning.

> #### Rollout format

Write one JSON object per line. This shortened LIBERO record is expanded for readability. Each observation has two camera views and each assistant turn contains the complete arm and gripper command.

```json
{
  "uid": "ketchup-001",
  "messages": [
    {"role": "system", "content": "Pick up the ketchup and place it in the basket."},
    {"role": "user", "content": [
      {"type": "text", "text": "The gripper is open."},
      {"type": "image", "image": "frames/agent-000.jpg"},
      {"type": "image", "image": "frames/wrist-000.jpg"}
    ]},
    {"role": "assistant", "content": "<think>\nMove toward the bottle.\n</think>\n\n```json\n{\"arm\":{\"x\":0,\"y\":-15,\"z\":0,\"roll\":0,\"pitch\":0,\"yaw\":0},\"gripper\":{\"width\":0}}\n```"},
    {"role": "user", "content": [
      {"type": "text", "text": "The arm reached its target. The bottle is still to the left."},
      {"type": "image", "image": "frames/agent-001.jpg"},
      {"type": "image", "image": "frames/wrist-001.jpg"}
    ]},
    {"role": "assistant", "content": "```json\n{\"arm\":{\"x\":1,\"y\":-10,\"z\":0,\"roll\":0,\"pitch\":0,\"yaw\":0},\"gripper\":{\"width\":0}}\n```"}
  ]
}
```

The dataset accepts `system`, `user` and `assistant` messages. Put images, robot state and execution feedback in the corresponding user turn. The processor reads images in message order. Relative image paths resolve against the JSONL file's directory, and absolute paths also work. For LIBERO, put the agent view before the wrist view and use the full arm and gripper command.

End every assistant reply with exactly one fenced `json` block that contains the action. The evaluators reject any other ending as an invalid response and stop the trial. The system and user text above is shortened. For a policy you will evaluate on LIBERO, use the evaluator's own text: `build_system_prompt(instruction)` for the system message, and the robot state as JSON followed by `REMINDER` in each user turn. [Prompt and action protocol](starRUA/agent/protocol.py)

By default, all assistant replies and their end-of-message tokens are supervised. Add `"supervise": [4]` at the record level to select only the final reply in this example. The indices are zero-based within `messages`. Earlier turns, including recorded reasoning, remain available as context. If a rollout exceeds the configured length, the loader reports its UID. [Dataset and collator](starRUA/data/agentic_rollout.py)

<a name="train-from-a-larger-frozen-index"></a>

For repeated runs, a frozen index can reference token IDs and supervision masks cached for the model's processor, along with the corresponding images. [Cached input and frozen indexes](docs/SEQUENCE_PARALLEL.md#reuse-a-frozen-holdout-index) · [Qwen4 data preparation](docs/QWEN4.md#data)

> #### Rollout dataset sources

Browse public robot datasets in the [ShareRUA dataset collection](https://huggingface.co/collections/shareRUA/opensource-data). Larger StarRUA datasets are planned for release on Hugging Face.

<details open>
<summary>Dataset sizes and sources used in earlier runs</summary>

| Dataset | Distinct training examples | Contents |
| --- | ---: | --- |
| Compact LIBERO | 4,147 complete rollouts | 30 Goal, Spatial and Object tasks, with 41,557 assistant turns and 83,114 images. [Source dataset](https://huggingface.co/datasets/shareRUA/starrua-libero-4k) |
| Expanded LIBERO | 55,857 trajectory records | Successful LIBERO trajectories from a broader collection. |
| Multi-source embodied mix | 61,726 records | Expanded LIBERO plus 5,869 windows from CaPtain (5,129), EmbodiedBench (624), Guava (72) and YAM (44). |
| ShareRUA LIBERO subset | 6,133 complete rollouts | Successful Goal, Spatial, Object and LIBERO-90 rollouts. [Source dataset](https://huggingface.co/datasets/shareRUA/libero-pear-10k-trajectories) |
| RoboCasa365 demonstrations | 16,371 action events | 876 demonstrations with three camera views and State16 as input, and an explanation and Action12 as the target. |
| Larger multi-source mix | 113,696 samples | Combines the 61,726-record mix, 35,599 filtered ShareRUA records and 16,371 RoboCasa365 action events. Padding fills the index to 113,728 rows. |

[LIBERO evaluation results](starRUA/eval/robot/README.md#recorded-libero-results) · [Frozen-index preparation](docs/SEQUENCE_PARALLEL.md#reuse-a-frozen-holdout-index)

</details>

</details>

<details>
<summary><strong>2. Train with SFT</strong></summary>

Use the task, observations and earlier turns as context. Apply the training loss to the selected assistant replies, including the reasoning and structured action in those replies.

> #### Train with verl and Qwen3.5-9B

StarRUA uses `verl` (FSDP2 + Ulysses sequence parallelism) as its unified SFT backend. Use Python 3.11 or later. [requirements.txt](requirements.txt) pins PyTorch 2.14.0, Transformers 5.22.2 and Accelerate 1.15.0. If your driver needs a different CUDA build of PyTorch 2.14.0, install that build first. Then install the backend once into the same environment:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash starRUA/train/verl/install.sh
```

The Qwen3.5 recipe also uses FlashAttention and flash-linear-attention, which are built for your CUDA version. [Tested CUDA library versions](docs/SEQUENCE_PARALLEL.md#launch-a-training-job)

From the repository root, set `MODEL_PATH`, `DATA_INDEX` (raw JSONL rollouts or cached tokens), and `RUN_DIR`:

```bash
export MODEL_PATH="$PWD/models/Qwen3.5-9B"
export DATA_INDEX="$PWD/data/libero/rollouts.jsonl"
mkdir -p results
export RUN_DIR=$(mktemp -d "$PWD/results/starrua-libero-XXXXXXXX")

DATA_FORMAT=rollout GPUS=1 SP_SIZE=1 BATCH=2 MAX_LENGTH=32768 STEPS=1 \
  bash starRUA/train/train_sequence_parallel.sh
```

Scale `GPUS`, `SP_SIZE`, `NNODES`, and `BATCH` with the same launcher for multi-GPU and multi-node runs. [Qwen3.5 recipe](configs/sft_qwen35.yaml) · [Qwen4 MoE recipe](configs/sft_qwen4.yaml) · [Training entry point](starRUA/train/cli.py)

Use the exported checkpoint in the evaluation step below. For multi-GPU scaling and memory measurements, see [Training efficiency](#4-training-efficiency).

</details>

<details>
<summary><strong>3. Evaluate the trained policy</strong></summary>

<a name="evaluation"></a>
<a name="5-evaluation"></a>

> #### Evaluation approach

Define what counts as success for your task, then run the policy in closed loop so each action affects what it observes next. Measure success on familiar tasks and repeat the evaluation on held-out tasks or under changes you expect at deployment. Compare the base model and the fine-tuned policy on the same language and vision questions to see how robot training affects their other capabilities.

> #### Evaluation in the LIBERO quick start

The quick start compares the base model with checkpoints from successive SFT epochs. For robot tasks, it reports successful trials divided by completed trials. [LIBERO and general capability results](#standard-libero-results)

- **Training suites.** LIBERO Goal, Spatial and Object measure success on the three suites used for SFT.
- **Robot generalization.** LIBERO-Long covers held-out tasks. LIBERO-Plus and LIBERO-Pro introduce perturbations, while VLA-Arena and RoboLab evaluate the policy on additional robot tasks. [Robot task evaluation](starRUA/eval/robot/README.md)
- **General capabilities.** GSM8K measures mathematical reasoning, and MMLU-Pro tests knowledge and reasoning across subjects. RealWorldQA and ERQA measure visual and embodied reasoning. [General capabilities evaluation](starRUA/eval/general/README.md)

> #### Inspect one LIBERO action

To inspect one decision, run the following command from the repository root after the single-GPU example above. It uses the exported checkpoint, executes one action in LIBERO and writes the model response and parsed command to `$run_dir/libero-smoke/episodes.jsonl`. [Simulator and renderer setup](starRUA/eval/robot/README.md#evaluate-a-starrua-checkpoint-on-libero)

```bash
# Serve a checkpoint with vLLM or SGLang (run on your GPU host)
bash scripts/serve_vlm.sh vllm "$run_dir/agentic_rollout_sft/final_model"

# Option A: evaluate against the OpenAI-compatible VLM service (LIBERO or other RUA adapters)
VLM_BASE_URL="http://127.0.0.1:8000/v1" MODEL="Qwen3.5-9B" RUN="$run_dir/libero-smoke" \
  bash starRUA/eval/robot/eval_robot_tasks.sh libero \
  --suite libero_goal --task-ids 0 --trial-ids 0 --max-turns 1 --sample --seed 7

# Option B: evaluate a local Hugging Face checkpoint directly
MODEL="$run_dir/agentic_rollout_sft/final_model" RUN="$run_dir/libero-smoke" \
  bash starRUA/eval/robot/eval_robot_tasks.sh libero \
  --suite libero_goal --task-ids 0 --trial-ids 0 --max-turns 1 --sample --seed 7
```

The stock Qwen3.5 chat template drops the reasoning of earlier turns, so a server that uses it shows the policy a different history than training did. `serve_vlm.sh` passes the training template to the server. To start a server another way, write that template to a file and pass it yourself:

```bash
python -m starRUA.data.chat_template /path/to/checkpoint > template.jinja
vllm serve /path/to/checkpoint --chat-template template.jinja
```

[VLM server launcher](scripts/serve_vlm.sh) · [Chat template](starRUA/data/chat_template.py) · [OpenAI VLM service client](starRUA/agent/client.py) · [Prompt & action protocol](starRUA/agent/protocol.py) · [Standalone benchmarks](benchmarks/README.md) · [starRoboEval 14-benchmark bridge](starRUA/eval/robot/starroboeval.py)

</details>




> **Contribute rollout data to ShareRUA:** We welcome the community to open-source and contribute multi-turn robot rollout datasets (simulation or real-world) to [rua-index/shareRUA](https://github.com/rua-index/shareRUA) and the [ShareRUA Hugging Face hub](https://huggingface.co/shareRUA).


## 4. Training efficiency

### Training recipes

StarRUA uses `verl` (FSDP2 + Ulysses SP) as its single training backend via [starRUA/train/cli.py](starRUA/train/cli.py).

| Recipe | Model & parallelism | Guide |
| --- | --- | --- |
| [configs/sft_qwen35.yaml](configs/sft_qwen35.yaml) | Qwen3.5 dense VLM — FSDP2 + Ulysses sequence parallelism (single-GPU to multi-node) | [Long-trajectory SFT guide](docs/SEQUENCE_PARALLEL.md) |
| [configs/sft_qwen4.yaml](configs/sft_qwen4.yaml) | Qwen4-35B-A3B MoE — FSDP2 + CPU offload + sparse attention & N-gram adapter | [Qwen4 MoE SFT guide](docs/QWEN4.md) |

### Two-GPU throughput on LIBERO rollouts

On two H200 GPUs (Qwen3.5-9B, global batch 2, 8 LIBERO rollouts of 7,286–10,002 tokens), `verl` FSDP2 + Ulysses SP2 ran at **3,419 input tokens/s** (**1,860 supervised tokens/s**) with **93.5 GiB** peak GPU memory per card (optimizer and activation offload enabled).

<a name="eight-gpu-throughput-and-batch-limits"></a>

### Eight-GPU throughput

On eight H200 GPUs, Qwen3.5-9B with `verl` FSDP2 + Ulysses SP2 processed 512 LIBERO trajectories (7,286–12,288 tokens each):

| Recipe | Global batch | Supervised tokens/s | Peak per GPU (GiB) | Peak host memory (GiB) |
| --- | ---: | ---: | ---: | ---: |
| verl FSDP2 + Ulysses SP2 | 64 | 10,236 | 63.9 | 540.0 |
| verl FSDP2 + Ulysses SP2 | 128 | 10,413 | 101.2 | 919.5 |

Doubling the batch from 64 to 128 increased throughput by 1.7% and used an additional 379.5 GiB of host memory. [Full throughput report and launch settings](docs/THROUGHPUT.md#throughput-on-the-same-512-trajectories)

### Long-trajectory SFT with StarRUA

With verl FSDP2 and Ulysses SP2, two H200 GPUs share each trajectory along the sequence dimension. Each row shows one Qwen3.5-9B training step. Input tokens are summed over the trajectories in that update.

| Trajectories in the update | Input tokens | Peak allocated GPU memory (GiB) | Peak reserved GPU memory (GiB) |
| --- | ---: | ---: | ---: |
| Two cached trajectories | 18,397 | 87.70 | 90.86 |
| Two raw JSONL rollouts, 28 camera frames | 29,629 | 87.70 | 90.94 |
| One complete trajectory, 66 camera frames | 152,696 | 87.70 | 92.46 |

[Long-trajectory validation](docs/SEQUENCE_PARALLEL.md#two-gpu-validation-on-h200-gpus) · [Launch on multiple nodes](docs/SEQUENCE_PARALLEL.md#run-sequence-parallel-sft-on-multiple-nodes)
