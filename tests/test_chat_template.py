"""Training, local evaluation and a VLM server must render the same conversation."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from jinja2.sandbox import ImmutableSandboxedEnvironment

from starRUA.data.chat_template import HISTORY_GATE, keep_recorded_reasoning, serving_chat_template

ROOT = Path(__file__).resolve().parents[1]
# The parts of the Qwen3.5 template that decide which reasoning the model sees.
STOCK = (
    "{%- set ns = namespace(last_query_index=0) %}\n"
    "{%- for message in messages %}{%- if message.role == 'user' %}"
    "{%- set ns.last_query_index = loop.index0 %}{%- endif %}{%- endfor %}\n"
    "{%- for message in messages %}\n"
    "    {{- '<|im_start|>' + message.role + '\\n' }}\n"
    "    {%- if message.role == 'assistant' %}\n"
    "        " + HISTORY_GATE + "\n"
    "            {{- '<think>\\n' + message.reasoning + '\\n</think>\\n\\n' }}\n"
    "        {%- endif %}\n"
    "    {%- endif %}\n"
    "    {{- message.content + '<|im_end|>\\n' }}\n"
    "{%- endfor %}\n"
    "{%- if add_generation_prompt %}\n"
    "    {{- '<|im_start|>assistant\\n' }}\n"
    "    {%- if CONDITION %}\n"
    "        {{- OPEN }}\n"
    "    {%- else %}\n"
    "        {{- CLOSED }}\n"
    "    {%- endif %}\n"
    "{%- endif %}"
)
OPEN, CLOSED = "'<think>\\n'", "'<think>\\n\\n</think>\\n\\n'"
# The 9B template thinks by default. The 0.8B template does so only on request.
STOCK_9B = (
    STOCK.replace("CONDITION", "enable_thinking is defined and enable_thinking is false")
    .replace("OPEN", "FIRST").replace("CLOSED", OPEN).replace("FIRST", CLOSED)
)
STOCK_08B = (
    STOCK.replace("CONDITION", "enable_thinking is defined and enable_thinking is true")
    .replace("OPEN", OPEN).replace("CLOSED", CLOSED)
)
MESSAGES = [
    {"role": "system", "content": "task"},
    {"role": "user", "content": "state 1"},
    {"role": "assistant", "reasoning": "first plan", "content": "action 1"},
    {"role": "user", "content": "state 2"},
    {"role": "assistant", "reasoning": "second plan", "content": "action 2"},
    {"role": "user", "content": "state 3"},
]


def render(template, **options):
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    return environment.from_string(template).render(messages=MESSAGES, add_generation_prompt=True, **options)


@pytest.mark.parametrize("stock", [STOCK_9B, STOCK_08B], ids=["9B", "0.8B"])
def test_server_defaults_match_the_training_prompt(stock):
    training = render(keep_recorded_reasoning(stock), preserve_thinking=True, enable_thinking=True)
    assert "first plan" in training and "second plan" in training and training.endswith("assistant\n<think>\n")
    assert render(stock) != training  # What a server rendered from the stock template.
    assert render(serving_chat_template(stock)) == training


def test_an_explicit_thinking_choice_still_wins():
    assert render(serving_chat_template(STOCK_9B), enable_thinking=False).endswith("<think>\n\n</think>\n\n")


def test_a_saved_serving_template_can_be_loaded_again():
    # Training and local evaluation patch the template of any checkpoint they load.
    exported = serving_chat_template(STOCK_9B)
    assert keep_recorded_reasoning(exported) == exported
    assert serving_chat_template(exported) == exported


def test_templates_with_their_own_option_are_unchanged():
    qwen4 = "{%- set preserve_thinking = preserve_thinking | default(true) -%}"
    assert serving_chat_template(qwen4) == qwen4


def test_unknown_templates_are_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        serving_chat_template("{{ messages }}")


@pytest.fixture
def launch(tmp_path):
    """Run serve_vlm.sh with stand-in servers that record their arguments."""
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models

    commands = tmp_path / "bin"
    commands.mkdir()
    (commands / "vllm").write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$RECORD"\n')
    (commands / "python").write_text(
        '#!/bin/sh\nif [ "$2" = sglang.launch_server ]; then printf "%s\\n" "$@" > "$RECORD"; exit; fi\n'
        f'exec "{sys.executable}" "$@"\n'
    )
    for command in commands.iterdir():
        command.chmod(0o755)

    def run(engine, template, *extra):
        model = tmp_path / "model"
        backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
        tokenizer.chat_template = template
        tokenizer.save_pretrained(model)
        record = tmp_path / "arguments"
        environment = {**os.environ, "PATH": f"{commands}:{os.environ['PATH']}", "RECORD": str(record)}
        environment["TMPDIR"] = str(tmp_path)
        script = str(ROOT / "scripts/serve_vlm.sh")
        subprocess.run(["bash", script, engine, str(model), *extra], env=environment, cwd=tmp_path, check=True)
        return record.read_text().splitlines()

    return run


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("stock", [STOCK_9B, STOCK_08B], ids=["9B", "0.8B"])
def test_launcher_serves_the_training_template(launch, engine, stock):
    arguments = launch(engine, stock)
    assert arguments.count("--chat-template") == 1
    path = Path(arguments[arguments.index("--chat-template") + 1])
    assert path.suffix == ".jinja"  # SGLang reads any other name as a built-in template.
    assert path.read_text(encoding="utf-8") == serving_chat_template(stock)


@pytest.mark.parametrize("extra", [["--chat-template", "own.jinja"], ["--chat-template=own.jinja"]])
def test_launcher_keeps_the_callers_template(launch, extra):
    arguments = launch("vllm", STOCK_9B, *extra)
    assert arguments[-len(extra):] == extra
    assert sum(argument.startswith("--chat-template") for argument in arguments) == 1


def test_launcher_ignores_similar_options(launch):
    arguments = launch("vllm", STOCK_9B, "--chat-template-content-format", "openai")
    assert "--chat-template" in arguments


def test_launcher_leaves_other_model_families_unchanged(launch):
    other = "{% for message in messages %}{{ message.content }}{% endfor %}"
    arguments = launch("vllm", other)
    assert Path(arguments[arguments.index("--chat-template") + 1]).read_text(encoding="utf-8") == other


@pytest.mark.skipif("STARRUA_TEST_MODEL" not in os.environ, reason="set STARRUA_TEST_MODEL to a Qwen3.5 model")
def test_real_tokenizer():
    transformers = pytest.importorskip("transformers")
    model = os.environ["STARRUA_TEST_MODEL"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(model)
    stock = tokenizer.get_chat_template()
    messages = [
        {"role": m["role"], "content": f"<think>\n{m['reasoning']}\n</think>\n\n{m['content']}" if "reasoning" in m
         else m["content"]}
        for m in MESSAGES
    ]
    training = tokenizer.apply_chat_template(
        messages, chat_template=keep_recorded_reasoning(stock), tokenize=False, add_generation_prompt=True,
        preserve_thinking=True, enable_thinking=True,
    )
    command = [sys.executable, "-m", "starRUA.data.chat_template", model]
    served = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert "first plan" in training
    assert tokenizer.apply_chat_template(
        messages, chat_template=served, tokenize=False, add_generation_prompt=True
    ) == training
