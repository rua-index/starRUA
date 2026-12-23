"""Train StarRUA to predict assistant turns in agentic robot rollouts."""

import argparse
import importlib.util
import json
import os
import sys
from collections import deque
from pathlib import Path

from omegaconf import OmegaConf


def _dist_rank() -> int:
    import torch.distributed as dist

    return dist.get_rank() if dist.is_initialized() else 0


def _has_flash_attn() -> bool:
    return importlib.util.find_spec("flash_attn") is not None


def _reset_dataloader(dataloader, epoch_count: int):
    epoch_count += 1
    sampler = getattr(dataloader, "sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch_count)
    batch_sampler = getattr(dataloader, "batch_sampler", None)
    if hasattr(batch_sampler, "set_epoch"):
        batch_sampler.set_epoch(epoch_count)
    return iter(dataloader), epoch_count


def freeze_backbones(model, freeze_modules=""):
    """Freeze submodules listed as comma-separated dotted paths."""
    frozen = []
    if freeze_modules and isinstance(freeze_modules, str):
        for path in (p.strip() for p in freeze_modules.split(",") if p.strip()):
            module = model
            try:
                for attr in path.split("."):
                    module = getattr(module, attr)
                for param in module.parameters():
                    param.requires_grad = False
                frozen.append(path)
            except AttributeError:
                print(f"[StarRUA] module path does not exist, cannot freeze: {path}")
    if _dist_rank() == 0:
        print(f"[StarRUA] Frozen modules: {frozen}")
    return model


def print_trainable_parameters(model):
    if _dist_rank() != 0:
        return None
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[StarRUA] Parameters (M): {num_params / 1e6:.3f} Total, {num_trainable / 1e6:.3f} Trainable")
    return num_params, num_trainable


def load_pretrained_backbones(model, checkpoint_path=None, reload_modules=None):
    """Load full or partial weights from a .pt or .safetensors checkpoint."""
    import torch

    if not checkpoint_path:
        return model
    if _dist_rank() == 0:
        print(f"[StarRUA] Loading checkpoint: {checkpoint_path}")
    if str(checkpoint_path).endswith(".safetensors"):
        from safetensors.torch import load_file

        checkpoint = load_file(checkpoint_path)
    else:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if reload_modules:
        for path in (p.strip() for p in reload_modules.split(",") if p.strip()):
            module = model
            for attr in path.split("."):
                module = getattr(module, attr)
            prefix = path + "."
            sub_state = {k[len(prefix) :]: v for k, v in checkpoint.items() if k.startswith(prefix)}
            if sub_state:
                module.load_state_dict(sub_state, strict=True)
    else:
        model.load_state_dict(checkpoint, strict=False)
    return model


def build_param_lr_groups(model, cfg):
    """Create AdamW parameter groups with per-module learning rates."""
    lr_cfg = cfg.trainer.learning_rate
    base_lr = lr_cfg.get("base", 1e-5)

    freeze_modules = cfg.trainer.get("freeze_modules", "")
    freeze_patterns = (
        [p.strip() for p in freeze_modules.split(",") if p.strip()] if isinstance(freeze_modules, str) else []
    )

    frozen_params = set()
    for freeze_path in freeze_patterns:
        module = model
        try:
            for attr in freeze_path.split("."):
                module = getattr(module, attr)
            frozen_params.update(id(p) for p in module.parameters())
        except AttributeError:
            continue

    used_params = set()
    param_groups = []
    for module_name, lr in lr_cfg.items():
        if module_name == "base":
            continue
        module = model
        try:
            for attr in module_name.split("."):
                module = getattr(module, attr)
            params = [p for p in module.parameters() if p.requires_grad and id(p) not in frozen_params]
            if params:
                param_groups.append({"params": params, "lr": lr, "name": module_name})
                used_params.update(id(p) for p in params)
        except AttributeError:
            continue

    other_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in used_params and id(p) not in frozen_params
    ]
    if other_params:
        param_groups.append({"params": other_params, "lr": base_lr, "name": "base"})
    return param_groups


def setup_optimizer_and_scheduler(model, cfg):
    import torch
    from transformers import get_scheduler

    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
        fused=cfg.trainer.optimizer.get("fused", torch.cuda.is_available()),
    )
    sched_kwargs = dict(cfg.trainer.get("scheduler_specific_kwargs", {}) or {})
    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps,
        num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=sched_kwargs,
    )
    return optimizer, lr_scheduler


def build_accelerator(trainer_cfg):
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, DistributedType, GradientAccumulationPlugin

    if trainer_cfg.get("is_resume", False):
        raise ValueError(
            "StarRUA saves HF weights and processor. Use a saved directory as framework.qwenvl.base_vlm "
            "to start a new run."
        )
    steps = trainer_cfg.get("gradient_accumulation_steps", 1)
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("gradient_accumulation_steps must be a positive integer")
    precision = trainer_cfg.get("mixed_precision", "bf16")
    if precision is False:  # YAML parses an unquoted "no" as false.
        precision = "no"
    if precision not in {"no", "bf16"}:
        raise ValueError("StarRUA supports bf16 or no mixed precision")

    # Text-only microbatches can skip the vision tower on just one rank.
    accelerator = Accelerator(
        gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=steps, sync_with_dataloader=False),
        mixed_precision=precision,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    if accelerator.distributed_type not in {DistributedType.NO, DistributedType.MULTI_CPU, DistributedType.MULTI_GPU}:
        raise ValueError("StarRUA currently supports single-process and DDP launches on CPU or CUDA")
    return accelerator


def load_backbone(cfg):
    """Load an open VLM checkpoint and processor directly via Hugging Face Transformers."""
    import torch
    import transformers
    from transformers import AutoConfig, AutoProcessor

    backbone_cfg = cfg.framework.qwenvl
    model_id = backbone_cfg.base_vlm
    attn_implementation = backbone_cfg.get("attn_implementation", "sdpa")
    if attn_implementation == "flash_attention_2" and not _has_flash_attn():
        print("[StarRUA] flash_attn not installed, falling back to sdpa")
        attn_implementation = "sdpa"

    load_dtypes = {"bfloat16": torch.bfloat16, "float32": torch.float32}
    load_dtype_name = backbone_cfg.get("load_dtype", "bfloat16")
    if load_dtype_name not in load_dtypes:
        raise ValueError(f"Unsupported load_dtype {load_dtype_name!r}. Choose from {tuple(load_dtypes)}")
    dtype = load_dtypes[load_dtype_name]

    hf_config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    model_type = backbone_cfg.get("model_type") or getattr(hf_config, "model_type", "")

    if model_type == "qwen3_5" and hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        model = transformers.Qwen3_5ForConditionalGeneration.from_pretrained(
            model_id, attn_implementation=attn_implementation, torch_dtype=dtype
        )
    elif model_type == "qwen4_moe" and hasattr(transformers, "AutoModelForMultimodalLM"):
        model = transformers.AutoModelForMultimodalLM.from_pretrained(
            model_id, config=hf_config, dtype=dtype, attn_implementation=attn_implementation, use_kernels=False
        )
    elif hasattr(transformers, "AutoModelForImageTextToText"):
        model = transformers.AutoModelForImageTextToText.from_pretrained(
            model_id, attn_implementation=attn_implementation, torch_dtype=dtype, trust_remote_code=True
        )
    else:
        model = transformers.AutoModelForMultimodalLM.from_pretrained(
            model_id, attn_implementation=attn_implementation, torch_dtype=dtype, trust_remote_code=True
        )

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"

    if cfg.trainer.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, processor


def prepare_distributed(accelerator, model, optimizer, dataloader):
    model, optimizer = accelerator.prepare(model, optimizer)
    # Keep the accumulation window on the host and transfer one microbatch at a time.
    dataloader = accelerator.prepare_data_loader(dataloader, device_placement=False)
    return model, optimizer, dataloader


def train_update(model, optimizer, lr_scheduler, accelerator, batches, trainer_cfg):
    """Make one update weighted by the number of supervised next tokens across ranks."""
    import torch
    from accelerate.utils import send_to_device

    target_count = sum(batch["labels"][:, 1:].ne(-100).sum() for batch in batches)
    input_count = sum(batch["attention_mask"].sum() for batch in batches)
    counts = torch.stack((target_count, input_count)).to(accelerator.device)
    total_targets, total_inputs = accelerator.reduce(counts, reduction="sum").tolist()
    if total_targets == 0:
        raise ValueError("The StarRUA accumulation window contains no supervised next tokens")

    loss_sum = torch.zeros((), dtype=torch.float32, device=accelerator.device)
    steps = accelerator.gradient_accumulation_steps
    optimizer.zero_grad()
    for batch in batches:
        with accelerator.accumulate(model):
            with accelerator.autocast():
                # HF sums the microbatch CE and divides by the shared target count.
                local_loss = model(
                    **send_to_device(batch, accelerator.device), use_cache=False, num_items_in_batch=total_targets
                ).loss
            loss_sum += local_loss.detach()
            # Undo DDP rank averaging and Accelerate's accumulation divisor.
            accelerator.backward(local_loss * accelerator.num_processes * steps * trainer_cfg.loss_scale.vlm)

    if trainer_cfg.gradient_clipping is not None:
        accelerator.clip_grad_norm_(model.parameters(), trainer_cfg.gradient_clipping)
    optimizer.step()
    lr_scheduler.step()
    return {
        "vlm_loss": accelerator.reduce(loss_sum, reduction="sum").item(),
        "input_tokens": total_inputs,
        "supervised_tokens": total_targets,
    }


def _save_model(accelerator, model, processor, output_dir):
    backbone = accelerator.unwrap_model(model)
    backbone.save_pretrained(output_dir, state_dict=accelerator.get_state_dict(model))
    processor.save_pretrained(output_dir)


def train(cfg, accelerator, model, processor, dataloader, optimizer, lr_scheduler):
    import wandb
    from accelerate.logging import get_logger
    from tqdm import tqdm

    logger = get_logger(__name__)
    trainer_cfg = cfg.trainer
    output_dir = Path(cfg.output_dir)
    batches_per_epoch = len(dataloader)
    if not batches_per_epoch:
        raise ValueError("The StarRUA dataloader is empty")

    steps_per_update = accelerator.gradient_accumulation_steps
    accelerator.print(
        f"StarRUA trains for {trainer_cfg.max_train_steps} updates "
        f"with {steps_per_update} microbatches per update on each of {accelerator.num_processes} ranks."
    )
    # HF loads in eval mode. Qwen applies activation checkpointing only in train mode.
    model.train()
    epoch = 0
    batches = iter(dataloader)
    updates = range(1, trainer_cfg.max_train_steps + 1)
    for step in tqdm(updates, disable=not accelerator.is_local_main_process):
        window = []
        for _ in range(steps_per_update):
            try:
                window.append(next(batches))
            except StopIteration:
                batches, epoch = _reset_dataloader(dataloader, epoch)
                window.append(next(batches))

        metrics = train_update(model, optimizer, lr_scheduler, accelerator, window, trainer_cfg)
        if accelerator.is_main_process and step % trainer_cfg.logging_frequency == 0:
            for group, lr in zip(optimizer.param_groups, lr_scheduler.get_last_lr()):
                metrics[f"learning_rate/{group['name']}"] = lr
            metrics["epoch"] = round(step * steps_per_update / batches_per_epoch, 2)
            wandb.log(metrics, step=step)
            logger.info(f"Step {step}, Metrics: {metrics}")

        if step % trainer_cfg.save_interval == 0:
            if accelerator.is_main_process:
                _save_model(accelerator, model, processor, output_dir / "checkpoints" / f"steps_{step}")
                with (output_dir / "summary.jsonl").open("a") as summary:
                    summary.write(json.dumps({"steps": step}) + "\n")
                OmegaConf.save(cfg, output_dir / "config.yaml", resolve=True)
            accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        _save_model(accelerator, model, processor, output_dir / "final_model")
        OmegaConf.save(cfg, output_dir / "config.yaml", resolve=True)
        logger.info(f"Training complete. Final model saved at {output_dir / 'final_model'}")
    accelerator.wait_for_everyone()


def run_accelerator(cfg):
    """Run the native Accelerate training loop with a resolved StarRUA configuration."""
    import wandb
    from accelerate.utils import set_seed

    from starRUA.data.agentic_rollout import make_agentic_rollout_dataloader

    if cfg.framework.name != "StarRUA":
        raise ValueError("Set framework.name to StarRUA for the StarRUA training entry point")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    accelerator = build_accelerator(cfg.trainer)
    accelerator.print(accelerator.state)
    run = None
    try:
        set_seed(cfg.get("seed", 3047) + accelerator.process_index)
        output_dir = Path(cfg.run_root_dir) / cfg.run_id
        cfg.output_dir = str(output_dir)
        if accelerator.is_main_process:
            (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
            OmegaConf.save(cfg, output_dir / "config.full.yaml", resolve=True)
            OmegaConf.save(cfg, output_dir / "config.yaml", resolve=True)
        accelerator.wait_for_everyone()

        model, processor = load_backbone(cfg)
        if checkpoint := cfg.trainer.get("pretrained_checkpoint"):
            model = load_pretrained_backbones(model, checkpoint, cfg.trainer.get("reload_modules"))
        model = freeze_backbones(model, cfg.trainer.get("freeze_modules"))
        print_trainable_parameters(model)
        dataloader = make_agentic_rollout_dataloader(cfg)
        optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=model, cfg=cfg)

        accelerator.dataloader_config.dispatch_batches = False
        model, optimizer, dataloader = prepare_distributed(accelerator, model, optimizer, dataloader)
        if accelerator.is_main_process:
            run = wandb.init(
                name=cfg.run_id,
                dir=str(output_dir / "wandb"),
                project=cfg.wandb_project,
                entity=cfg.wandb_entity,
                group="starrua-sft",
            )
        train(cfg, accelerator, model, processor, dataloader, optimizer, lr_scheduler)
    finally:
        if run is not None:
            run.finish()
        accelerator.end_training()


def run_verl(recipe_path, overrides):
    try:
        from verl.trainer.sft_trainer import main as verl_main
    except ModuleNotFoundError as exc:
        if exc.name != "verl":
            raise
        raise SystemExit("This recipe requires verl. Install it with bash starRUA/train_files/verl/install.sh") from exc

    # Hydra reads sys.argv to compose defaults, apply overrides and configure its run directory.
    original_argv = sys.argv
    sys.argv = [
        original_argv[0],
        "--config-path",
        str(recipe_path.parent),
        "--config-name",
        recipe_path.stem,
        *overrides,
    ]
    try:
        verl_main()
    finally:
        sys.argv = original_argv


def native_dotlist(arguments, parser):
    """Accept key=value as well as --key value and --flag options."""
    tokens = deque(arguments)
    overrides = []
    while tokens:
        token = tokens.popleft()
        if token.partition("=")[0] in {"--cfg", "-c", "--resolve"}:
            parser.error("Hydra config inspection requires a verl recipe")
        if token.startswith("--"):
            token = token[2:]
            if "=" not in token:
                value = tokens.popleft() if tokens and not tokens[0].startswith("--") else "true"
                token = f"{token}={value}"
        elif "=" not in token or token.startswith("-"):
            parser.error(f"Invalid native override {token!r}. Use key=value or --key value.")
        overrides.append(token)
    return overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config_yaml", required=True, help="Path to the recipe that selects the SFT backend")
    args, overrides = parser.parse_known_args()
    for token in overrides:
        option, equals, _ = token.partition("=")
        backend_override = (equals or token.startswith("~")) and option.lstrip("+~") == "backend"
        if backend_override or option in {"--backend", "--config-path", "-cp", "--config-name", "-cn"}:
            parser.error("Select the backend and its recipe with --config_yaml")

    cfg = OmegaConf.load(args.config_yaml)
    if not OmegaConf.is_dict(cfg):
        parser.error("Expected a YAML mapping with a StarRUA training recipe")

    # Native recipes predate the backend field.
    backend = cfg.get("backend", "accelerate")
    if backend == "verl":
        run_verl(Path(args.config_yaml).resolve(), overrides)
    elif backend == "qwen4_fsdp2":
        from starRUA.train_files.qwen4.trainer import train as train_qwen4

        OmegaConf.set_struct(cfg, True)
        train_qwen4(OmegaConf.merge(cfg, OmegaConf.from_dotlist(native_dotlist(overrides, parser))))
    elif backend == "accelerate":
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(native_dotlist(overrides, parser)))
        cfg.config_yaml = args.config_yaml
        run_accelerator(cfg)
    else:
        parser.error(f"Unknown recipe backend {backend!r}. Choose 'accelerate', 'verl', or 'qwen4_fsdp2'.")


if __name__ == "__main__":
    main()
