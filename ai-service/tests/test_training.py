import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.training import evaluate_loader
from train import save_training_artifacts


def test_evaluate_loader_returns_loss_and_accuracy() -> None:
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(2))
    loader = DataLoader(
        TensorDataset(
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            torch.tensor([0, 1]),
        ),
        batch_size=2,
    )

    loss, metrics = evaluate_loader(model, loader, torch.device("cpu"))

    assert 0 < loss < 1
    assert metrics["accuracy"] == 1.0

    _, high_threshold_metrics = evaluate_loader(
        model, loader, torch.device("cpu"), threshold=0.8
    )

    assert high_threshold_metrics["accuracy"] == 0.5
    assert high_threshold_metrics["threshold"] == 0.8


def test_save_training_artifacts_writes_history_and_curves(tmp_path) -> None:
    history = [
        {
            "epoch": 1,
            "trainLoss": 0.8,
            "trainAccuracy": 0.7,
            "validationLoss": 0.9,
            "validationAccuracy": 0.6,
            "validationF1": 0.65,
        },
        {
            "epoch": 2,
            "trainLoss": 0.5,
            "trainAccuracy": 0.85,
            "validationLoss": 0.6,
            "validationAccuracy": 0.8,
            "validationF1": 0.82,
        },
    ]

    save_training_artifacts(history, 2, tmp_path)

    saved = json.loads((tmp_path / "training_history.json").read_text(encoding="utf-8"))
    assert saved == {"bestEpoch": 2, "epochs": history}
    assert (tmp_path / "training_curves.png").is_file()
