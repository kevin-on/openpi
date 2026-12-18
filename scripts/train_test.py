import json
import os
import pathlib

import numpy as np
import pytest

os.environ["JAX_PLATFORMS"] = "cpu"

from openpi.models import tokenizer
from openpi.shared import normalize
from openpi.training import checkpoint_config
from openpi.training import config as _config

from . import train


def test_resume_checks_loader_normalization_at_selected_step(tmp_path, monkeypatch):
    args = [
        "expo_pi05_droid_full_finetune_sft_cartesian_state",
        "--exp-name=test",
        "--batch-size=1",
        f"--checkpoint-base-dir={tmp_path / 'checkpoints'}",
        "--data.repo-id=test/robot",
        "--data.assets.asset-id=robot",
        f"--data.assets.assets-dir={tmp_path / 'external'}",
    ]
    config = _config.cli(args)
    step = config.checkpoint_dir / "100"
    stats = {"state": normalize.NormStats(mean=np.zeros(7), std=np.ones(7), q01=-np.ones(7), q99=np.ones(7))}
    normalize.save(step / "assets/robot", stats)
    (step / "assets/config.json").write_text(json.dumps(checkpoint_config.make_record(config, args)))
    normalize.save(tmp_path / "external/robot", stats)
    data = config.data.create_base_config(config.assets_dirs, config.model)
    checkpoint_config.check_resume_normalization(data, step)

    stats["state"].q99[0] = 2
    normalize.save(tmp_path / "external/robot", stats)
    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", lambda *_: None)
    monkeypatch.setattr(train._data_loader, "create_torch_dataset", lambda *args: [None])
    args.append("--resume")
    with pytest.raises(ValueError, match="SFT resume normalization mismatch"):
        train.main(_config.cli(args), config_args=args)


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
