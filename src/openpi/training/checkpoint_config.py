"""Save SFT CLI recipes and verify their resolved settings when replaying them."""

import dataclasses
import enum
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from openpi.shared import normalize
from openpi.training import config as configs


def describe(value):
    """Build a JSON comparison document without deserializing Python objects."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, enum.Enum):
        return describe(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): describe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [describe(v) for v in value]
    if isinstance(value, re.Pattern):
        return {"pattern": value.pattern, "flags": value.flags}
    if isinstance(value, type):
        return {"type": value.__module__ + "." + value.__qualname__}
    name = type(value).__module__ + "." + type(value).__qualname__
    if dataclasses.is_dataclass(value):
        return {"type": name, "fields": {f.name: describe(getattr(value, f.name)) for f in dataclasses.fields(value)}}
    if callable(value) and hasattr(value, "__qualname__"):
        if "<lambda>" in value.__qualname__ or "<locals>" in value.__qualname__:
            raise TypeError("Config recipes cannot fingerprint anonymous functions")
        return {"callable": value.__module__ + "." + value.__qualname__}
    if hasattr(value, "__dict__"):
        return {"type": name, "fields": describe(vars(value))}
    raise TypeError(f"Unsupported config value: {name}")


def source_commit():
    if value := os.environ.get("OPENPI_SOURCE_COMMIT"):
        return value
    try:
        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unrecorded"


def make_record(config, args):
    args = list(args)
    resolved = describe(config)
    if describe(configs.cli(args)) != resolved:
        raise ValueError("CLI does not reproduce the effective SFT config")
    return dict(config_args=args, resolved=resolved, openpi_commit=source_commit())


def restore(record):
    try:
        config = configs.cli(record["config_args"])
    except SystemExit as exc:
        raise ValueError("Saved SFT CLI is incompatible with this source") from exc
    if describe(config) != record["resolved"]:
        raise ValueError("SFT preset/config changed since checkpoint creation")
    return config


def read_record(checkpoint):
    return json.loads((Path(checkpoint) / "assets/config.json").read_text())


def load(checkpoint):
    return restore(read_record(checkpoint))


def check_resume(config, checkpoint):
    """Keep the SFT model and training settings fixed while allowing a longer run."""
    previous = load(checkpoint)
    for field in ("model", "data", "freeze_filter", "optimizer", "lr_schedule", "ema_decay"):
        if describe(getattr(config, field)) != describe(getattr(previous, field)):
            raise ValueError(f"SFT resume config mismatch: {field}")


def check_resume_normalization(data: configs.DataConfig, checkpoint):
    """Compare the loader's effective stats, including quantiles, with the selected step."""
    if data.asset_id is None:
        return
    saved = normalize.load(Path(checkpoint) / "assets" / data.asset_id)
    current = data.norm_stats
    if current is None or current.keys() != saved.keys() or any(
        not np.array_equal(getattr(current[key], field.name), getattr(saved[key], field.name))
        for key in saved
        for field in dataclasses.fields(normalize.NormStats)
    ):
        raise ValueError(f"SFT resume normalization mismatch for {data.asset_id} at {checkpoint}")


def with_assets(config, checkpoint):
    return dataclasses.replace(
        config,
        data=dataclasses.replace(
            config.data, assets=dataclasses.replace(config.data.assets, assets_dir=str(Path(checkpoint) / "assets"))
        ),
    )
