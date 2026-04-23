"""
shared/logging_utils.py
───────────────────────
Experiment tracking: W&B + TensorBoard + rich console logging.
"""

from __future__ import annotations
import os
import sys
import logging
import json
from pathlib import Path
from typing import Optional, Dict, Any

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    from torch.utils.tensorboard import SummaryWriter
    TB_AVAILABLE = True
except ImportError:
    TB_AVAILABLE = False

try:
    from rich.logging import RichHandler
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> logging.Logger:
    """Configure root logger with rich handler and optional file output."""
    handlers = []
    if RICH_AVAILABLE:
        handlers.append(RichHandler(rich_tracebacks=True, markup=True))
    else:
        handlers.append(logging.StreamHandler(sys.stdout))

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(message)s",
        datefmt="[%X]",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger(__name__)


class ExperimentTracker:
    """
    Unified wrapper around W&B + TensorBoard.
    Falls back gracefully if neither is configured.
    """

    def __init__(
        self,
        project: str,
        run_name: str,
        config: Dict[str, Any],
        log_dir: str = "./runs",
        use_wandb: bool = True,
        use_tb: bool = True,
    ):
        self.run_name = run_name
        self._wandb_run = None
        self._tb_writer = None

        # ── W&B ──────────────────────────────────────────────────────────
        if use_wandb and WANDB_AVAILABLE and os.getenv("WANDB_API_KEY"):
            self._wandb_run = wandb.init(
                project=project,
                name=run_name,
                config=config,
                reinit=True,
            )
        else:
            logging.getLogger(__name__).warning(
                "W&B not initialised (set WANDB_API_KEY env var to enable)."
            )

        # ── TensorBoard ───────────────────────────────────────────────────
        if use_tb and TB_AVAILABLE:
            tb_path = Path(log_dir) / run_name
            tb_path.mkdir(parents=True, exist_ok=True)
            self._tb_writer = SummaryWriter(log_dir=str(tb_path))

    def log(self, metrics: Dict[str, float], step: int) -> None:
        if self._wandb_run:
            self._wandb_run.log(metrics, step=step)
        if self._tb_writer:
            for k, v in metrics.items():
                self._tb_writer.add_scalar(k, v, global_step=step)

    def save_artifact(self, path: str, artifact_type: str = "model") -> None:
        if self._wandb_run:
            artifact = wandb.Artifact(name=Path(path).name, type=artifact_type)
            artifact.add_file(path)
            self._wandb_run.log_artifact(artifact)

    def finish(self) -> None:
        if self._wandb_run:
            self._wandb_run.finish()
        if self._tb_writer:
            self._tb_writer.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.finish()


def save_metrics(metrics: Dict[str, Any], path: str) -> None:
    """Persist metrics dict as JSON for later analysis."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    logging.getLogger(__name__).info(f"Metrics saved → {path}")
