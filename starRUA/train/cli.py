"""Train StarRUA on agentic robot rollouts using the verl FSDP2 / Ulysses SFT backend."""

import argparse
from pathlib import Path
import sys

from omegaconf import OmegaConf


def run_verl(recipe_path: Path, overrides: list[str]) -> None:
    try:
        from verl.trainer.sft_trainer import main as verl_main
    except ModuleNotFoundError as exc:
        if exc.name != "verl":
            raise
        raise SystemExit("StarRUA training requires verl. Install it with: bash starRUA/train/verl/install.sh") from exc

    # Hydra reads sys.argv to compose defaults, apply overrides, and configure its run directory.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config_yaml", required=True, help="Path to a StarRUA verl SFT YAML recipe")
    args, overrides = parser.parse_known_args()

    for token in overrides:
        option, equals, _ = token.partition("=")
        backend_override = (equals or token.startswith("~")) and option.lstrip("+~") == "backend"
        if backend_override or option in {"--backend", "--config-path", "-cp", "--config-name", "-cn"}:
            parser.error("Select the training recipe with --config_yaml")

    recipe_path = Path(args.config_yaml).resolve()
    cfg = OmegaConf.load(recipe_path)
    if not OmegaConf.is_dict(cfg):
        parser.error("Expected a YAML mapping with a StarRUA training recipe")

    backend = cfg.get("backend", "verl")
    if backend != "verl":
        parser.error(f"Unsupported recipe backend {backend!r}. StarRUA uses 'verl'.")

    run_verl(recipe_path, overrides)


if __name__ == "__main__":
    main()
