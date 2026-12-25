#!/usr/bin/env bash
# Launch an OpenAI-compatible VLM service (vLLM or SGLang) for StarRUA evaluation.
#
# Usage:
#   bash scripts/serve_vlm.sh vllm   /path/to/checkpoint [extra vllm args...]
#   bash scripts/serve_vlm.sh sglang /path/to/checkpoint [extra sglang args...]
#
# Environment variables:
#   HOST              Bind host (default: 0.0.0.0)
#   PORT              Bind port (default: 8000)
#   TP_SIZE           Tensor parallel size (default: 1)
#   MAX_MODEL_LEN     Context length in tokens (default: 65536)
#   MAX_IMAGES        Max multimodal images per prompt for multi-turn rollouts (default: 128)
#   GPU_MEM_UTIL      Fraction of GPU memory to use (default: 0.90)
#   SERVED_MODEL_NAME Optional alias exposed by /v1/models
#   REASONING_PARSER  Optional reasoning parser (e.g. qwen3, deepseek_r1)
#
# The server renders prompts with the training chat template, which keeps the reasoning of earlier turns.
# Pass --chat-template in the extra args to use another one. See starRUA/data/chat_template.py.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: bash scripts/serve_vlm.sh {vllm|sglang} <model_path_or_id> [extra args...]" >&2
    exit 2
fi

engine=$1
model=$2
shift 2

host=${HOST:-0.0.0.0}
port=${PORT:-8000}
tp=${TP_SIZE:-1}
max_len=${MAX_MODEL_LEN:-65536}
max_images=${MAX_IMAGES:-128}
gpu_util=${GPU_MEM_UTIL:-0.90}

if [[ $engine != vllm && $engine != sglang ]]; then
    echo "Unsupported inference engine '$engine'. Choose 'vllm' or 'sglang'." >&2
    exit 2
fi

template_args=()
case " $* " in
    *" --chat-template "*|*" --chat-template="*) ;;
    *)
        repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
        template="$(mktemp -d)/template.jinja"
        if ! PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" \
            python -m starRUA.data.chat_template "$model" --trust-remote-code > "$template"; then
            echo "Could not read the chat template of $model. Pass --chat-template FILE to choose one." >&2
            exit 1
        fi
        template_args=(--chat-template "$template")
        ;;
esac

case "$engine" in
    vllm)
        cmd=(
            vllm serve "$model"
            --host "$host"
            --port "$port"
            --tensor-parallel-size "$tp"
            --max-model-len "$max_len"
            --gpu-memory-utilization "$gpu_util"
            --limit-mm-per-prompt "{\"image\": ${max_images}}"
            --trust-remote-code
            ${template_args[@]+"${template_args[@]}"}
        )
        if [[ -n ${SERVED_MODEL_NAME:-} ]]; then
            cmd+=(--served-model-name "$SERVED_MODEL_NAME")
        fi
        if [[ -n ${REASONING_PARSER:-} ]]; then
            cmd+=(--reasoning-parser "$REASONING_PARSER")
        fi
        exec "${cmd[@]}" "$@"
        ;;
    sglang)
        cmd=(
            python -m sglang.launch_server
            --model-path "$model"
            --host "$host"
            --port "$port"
            --tp "$tp"
            --context-length "$max_len"
            --mem-fraction-static "$gpu_util"
            --trust-remote-code
            ${template_args[@]+"${template_args[@]}"}
        )
        if [[ -n ${SERVED_MODEL_NAME:-} ]]; then
            cmd+=(--served-model-name "$SERVED_MODEL_NAME")
        fi
        if [[ -n ${REASONING_PARSER:-} ]]; then
            cmd+=(--reasoning-parser "$REASONING_PARSER")
        fi
        exec "${cmd[@]}" "$@"
        ;;
esac
