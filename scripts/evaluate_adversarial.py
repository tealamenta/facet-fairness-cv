"""Evaluate an AdversarialBaseline checkpoint as if it were a baseline.

Loads the state_dict from an AdversarialBaseline run, strips the
"base." prefix from each key, and loads only those weights into a
plain MobileNetV3FairFace. The adversarial head (adv_head.*) is
discarded as it plays no role in inference for gender / race / age
prediction.

Usage:
    python scripts/evaluate_adversarial.py \
        --checkpoint outputs/adversarial/<TS>/best.pt
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import torch
import typer
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


def adapt_checkpoint(checkpoint_path: Path, output_path: Path) -> None:
    """Read AdversarialBaseline checkpoint, save baseline-only state dict."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    full_sd = state["model_state_dict"]

    # Strip the "base." prefix and drop adv_head.* keys.
    baseline_sd = {}
    for key, value in full_sd.items():
        if key.startswith("base."):
            baseline_sd[key.removeprefix("base.")] = value
        elif key.startswith("adv_head."):
            continue  # discard adversarial head
        else:
            logger.warning("Unexpected key {!r}; keeping as-is.", key)
            baseline_sd[key] = value

    new_state = {
        "epoch": state.get("epoch"),
        "val_loss": state.get("val_loss", float("nan")),
        "model_state_dict": baseline_sd,
        "source_checkpoint": str(checkpoint_path),
        "note": "Adapted from AdversarialBaseline by stripping base. prefix.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new_state, output_path)
    logger.info(
        "Wrote {} ({} baseline keys, {} adv_head keys discarded)",
        output_path,
        len(baseline_sd),
        sum(1 for k in full_sd if k.startswith("adv_head.")),
    )


def main(
    checkpoint: Annotated[
        Path,
        typer.Option("--checkpoint", help="AdversarialBaseline best.pt"),
    ],
) -> None:
    """Adapt the adversarial checkpoint into a baseline-compatible one."""
    output_path = checkpoint.parent / "best_adapted.pt"
    adapt_checkpoint(checkpoint, output_path)
    logger.info("=" * 60)
    logger.info("Adapted checkpoint ready at:")
    logger.info("  {}", output_path)
    logger.info("=" * 60)
    logger.info("Now run:")
    logger.info(
        "  python scripts/evaluate_baseline.py --checkpoint {} --num-workers 0",
        output_path,
    )


if __name__ == "__main__":
    typer.run(main)
