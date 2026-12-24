"""Generate LIBERO arm and gripper commands from a StarRUA Hugging Face checkpoint."""

import json

from starRUA.agent.protocol import (
    REMINDER as _REMINDER,
    STANDARD_AGENTVIEW as _STANDARD_AGENTVIEW,
    SYSTEM_PROMPT as _SYSTEM_PROMPT,
    GenerationLimit,
    InvalidResponse,
    PolicyContextLimit,
    build_system_prompt,
    parse_action as _parse_action_base,
)
from benchmarks.LIBERO.rua.starrua_libero_control import validate_action


def parse_action(response):
    """Read one terminal fenced JSON command and validate LIBERO action schema."""
    return _parse_action_base(response, validator=validate_action)


def _stop_token_ids(tokenizer, configured_eos):
    # Some Qwen exports declare only <|endoftext|>. SFT supervises <|im_end|>
    # after every action; continuing past it would let the model invent observations.
    turn_end = tokenizer.get_vocab().get("<|im_end|>")
    if turn_end is None:
        raise ValueError("The Qwen tokenizer must define <|im_end|>")
    eos = [configured_eos] if isinstance(configured_eos, int) else (configured_eos or [])
    return {turn_end, *eos}


class StarRUALiberoPolicy:
    """One loaded checkpoint with a fresh conversation for each LIBERO trial."""

    def __init__(
        self, model_path, *, device="cuda", max_new_tokens=8192, max_context_tokens=None, sample=False, seed=7,
    ):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        from starRUA.data.agentic_rollout import rollout_chat_template

        if max_new_tokens < 1 or (max_context_tokens is not None and max_context_tokens < 1):
            raise ValueError("Token limits must be positive")
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.template = rollout_chat_template(self.processor.tokenizer)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, dtype="auto", attn_implementation="sdpa", device_map={"": device}
        ).eval()
        model_limit = self.model.config.text_config.max_position_embeddings
        self.context_limit = min(max_context_tokens or model_limit, model_limit)
        self.max_new_tokens = max_new_tokens
        self.stop_ids = _stop_token_ids(self.processor.tokenizer, self.model.generation_config.eos_token_id)
        self.sample = sample
        self.seed = seed
        self.messages = []
        self.images = []

    def reset(self, instruction, *, standard_camera=True):
        if self.sample:
            import torch

            # Each trial gets the same initial RNG state regardless of panel order.
            torch.manual_seed(self.seed)
        self.messages = [{"role": "system", "content": build_system_prompt(instruction, standard_camera=standard_camera)}]
        self.images = []

    def act(self, state, agentview, wrist):
        """Consume oriented RGB frames and measured state; return (assistant text, command)."""
        import torch
        from PIL import Image

        if not self.messages:
            raise RuntimeError("Call reset(instruction) before starting a trial")
        blocks = [{"type": "text", "text": json.dumps(state, allow_nan=False) + "\n\n" + _REMINDER}]
        for name, frame in (("agentview", agentview), ("wrist", wrist)):
            image = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
            self.images.append(image.convert("RGB"))
            blocks.extend(({"type": "text", "text": f"[{name}]"}, {"type": "image"}))
        self.messages.append({"role": "user", "content": blocks})
        text = self.processor.tokenizer.apply_chat_template(
            self.messages, chat_template=self.template, tokenize=False, add_generation_prompt=True,
            preserve_thinking=True, enable_thinking=True,
        )
        inputs = self.processor(
            text=[text], images=self.images, return_tensors="pt", add_special_tokens=False,
            return_mm_token_type_ids=True, truncation=False,
        )
        length = inputs["input_ids"].shape[1]
        budget = min(self.context_limit - length, self.max_new_tokens)
        if budget < 1:
            raise PolicyContextLimit(f"{length} input tokens exhaust the {self.context_limit}-token context")
        sampling = {"temperature": 1.0, "top_p": 0.95, "top_k": 0} if self.sample else {}
        with torch.inference_mode():
            sequence = self.model.generate(
                **inputs.to(self.model.device), max_new_tokens=budget, do_sample=self.sample, num_beams=1,
                eos_token_id=sorted(self.stop_ids), num_return_sequences=1, return_dict_in_generate=False,
                use_cache=True, **sampling,
            )[0, length:].tolist()
        finished = bool(sequence) and sequence[-1] in self.stop_ids
        decoded = self.processor.tokenizer.decode(
            sequence[:-1] if finished else sequence, skip_special_tokens=False, clean_up_tokenization_spaces=False,
        )
        # The generation prompt already supplied the opening thinking tag.
        response = "<think>\n" + decoded
        if not finished:
            raise GenerationLimit(budget, response, context_exhausted=budget < self.max_new_tokens)
        command = parse_action(response)
        self.messages.append({"role": "assistant", "content": response})
        return response, command
