"""Experiment directory setup and metrics logging."""

import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml


def setup_experiment(config: dict) -> Path:
    """Create a timestamped experiment directory and save the config."""
    name = config["experiment"]["name"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(config["output"]["experiments_dir"]) / f"{timestamp}_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.dump(config, default_flow_style=False))
    return run_dir


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MetricsLogger:
    """Append-only JSON-lines metrics log."""

    def __init__(self, run_dir: Path):
        self.path = run_dir / "metrics.jsonl"

    def log(self, step: int, metrics: dict) -> None:
        entry = {"step": step, **metrics}
        with self.path.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open() as f:
            return [json.loads(line) for line in f if line.strip()]
