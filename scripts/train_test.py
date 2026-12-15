import os
import pathlib

import pytest

os.environ["JAX_PLATFORMS"] = "cpu"

from openpi.training import checkpoint_config
from openpi.training import config as _config

from . import train


@pytest.mark.parametrize("config_name", ["debug"])
def test_train(tmp_path: pathlib.Path, config_name: str):
    args = [
        config_name,
        "--batch-size=2",
        f"--checkpoint-base-dir={tmp_path / 'checkpoint'}",
        "--exp-name=test",
        "--num-train-steps=2",
        "--log-interval=1",
        "--no-overwrite",
        "--no-resume",
    ]
    config = _config.cli(args)
    train.main(config, config_args=args)
    assert checkpoint_config.describe(checkpoint_config.load(config.checkpoint_dir / "1")) == checkpoint_config.describe(
        config
    )

    # test resuming
    args = [a for a in args if a not in ("--no-resume", "--num-train-steps=2")] + ["--resume", "--num-train-steps=4"]
    changed = [*args, "--optimizer.b1=0.8"]
    with pytest.raises(ValueError, match="SFT resume config mismatch: optimizer"):
        train.main(_config.cli(changed), config_args=changed)
    train.main(_config.cli(args), config_args=args)
