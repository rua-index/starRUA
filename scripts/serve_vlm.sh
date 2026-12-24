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
        )
        if [[ -n ${SERVED_MODEL_NAME:-} ]]; then
            cmd+=(--served-model-name "$SERVED_MODEL_NAME")
        fi
        if [[ -n ${REASONING_PARSER:-} ]]; then
            cmd+=(--reasoning-parser "$REASONING_PARSER")
        fi
        exec "${cmd[@]}" "$@"
        ;;
    *)
        echo "Unsupported inference engine '$engine'. Choose 'vllm' or 'sglang'." >&2
        exit 2
        ;;
esac
