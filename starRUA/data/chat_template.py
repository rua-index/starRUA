"""Keep recorded reasoning in the Qwen3.5 chat template for training, local evaluation and serving.

A server renders the conversation with the template stored in the model directory. The stock Qwen3.5
template drops the reasoning of every earlier turn, and the 0.8B one also closes the thinking block
before generation. scripts/serve_vlm.sh therefore passes the server the template that matches training.
To start a server another way, write that template to a file:

    python -m starRUA.data.chat_template MODEL > template.jinja
    vllm serve MODEL --chat-template template.jinja
"""

import argparse
import sys

HISTORY_GATE = "{%- if loop.index0 > ns.last_query_index %}"
KEEP_HISTORY = "{%- if true %}"
THINK_BY_DEFAULT = "{%- if enable_thinking is not defined %}{%- set enable_thinking = true %}{%- endif -%}\n"


def keep_recorded_reasoning(template):
    """Render the reasoning of every assistant turn. A template that already does so is returned unchanged."""
    if template.count(HISTORY_GATE) == 1:
        return template.replace(HISTORY_GATE, KEEP_HISTORY, 1)
    if "preserve_thinking" in template or (HISTORY_GATE not in template and KEEP_HISTORY in template):
        return template
    raise ValueError("Unsupported Qwen3.5 chat template for preserving historical reasoning")


def serving_chat_template(template):
    """Make the training prompt the default for servers, which receive only the messages."""
    template = keep_recorded_reasoning(template)
    # Templates with a preserve_thinking option (Qwen4) keep the history by default.
    if "preserve_thinking" in template or template.startswith(THINK_BY_DEFAULT):
        return template
    return THINK_BY_DEFAULT + template


def main():
    parser = argparse.ArgumentParser(description="Print the chat template to serve a StarRUA checkpoint with.")
    parser.add_argument("model", help="Model directory or Hugging Face model ID")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow the model's own tokenizer code")
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    template = tokenizer.get_chat_template()
    try:
        template = serving_chat_template(template)
    except ValueError:
        # Other model families keep their own behavior.
        print(f"{args.model} has no known Qwen3.5 or Qwen4 chat template. Leaving it unchanged.", file=sys.stderr)
    sys.stdout.write(template)


if __name__ == "__main__":
    main()
