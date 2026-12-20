import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.training import evaluate_loader
from train import run_epochs, save_training_artifacts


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
    assert metrics["balancedAccuracy"] == 1.0
    assert metrics["macroF1"] == 1.0
    assert metrics["specificity"] == 1.0
    assert metrics["matthewsCorrelation"] == 1.0
    assert metrics["prAuc"] == 1.0

    _, high_threshold_metrics = evaluate_loader(
        model, loader, torch.device("cpu"), threshold=0.8
    )

    assert high_threshold_metrics["accuracy"] == 0.5
    assert high_threshold_metrics["threshold"] == 0.8
    assert high_threshold_metrics["specificity"] == 1.0


def test_compute_metrics_handles_single_class_without_undefined_auc() -> None:
    from app.training import compute_metrics

    metrics = compute_metrics(
        probabilities=torch.tensor([0.1, 0.2]).numpy(),
        labels=torch.tensor([0, 0]).numpy(),
    )

    assert metrics["balancedAccuracy"] is None
    assert metrics["rocAuc"] is None
    assert metrics["prAuc"] is None
    assert metrics["specificity"] == 1.0


def test_run_epochs_stops_after_sustained_overfit_and_keeps_best_weights(monkeypatch) -> None:
    model = nn.Module()
    model.classifier = nn.Linear(2, 2)
    measurements = iter(
        [
            (0.5, {"f1": 0.6, "prAuc": 0.7}),
            (0.4, {"f1": 0.6, "prAuc": 0.7}),
            (0.4, {"f1": 0.6, "prAuc": 0.7}),
            (0.42, {"f1": 0.6, "prAuc": 0.7}),
            (0.3, {"f1": 0.6, "prAuc": 0.7}),
            (0.44, {"f1": 0.6, "prAuc": 0.7}),
        ]
    )
    monkeypatch.setattr("train.train_one_epoch", lambda *args: 0.0)
    monkeypatch.setattr("train.evaluate_loader", lambda *args, **kwargs: next(measurements))

    _, _, history, best_epoch, overfit_epoch = run_epochs(
        model=model,
        train_loader=[],
        train_eval_loader=[],
        val_loader=[],
        backbone="efficientnet_b0",
        epochs=5,
        freeze_epochs=5,
        lr=1e-3,
        class_weights=torch.ones(2),
        device=torch.device("cpu"),
        patience=2,
    )

    assert len(history) == 3
    assert best_epoch == 1
    assert overfit_epoch == 3
    assert history[-1]["overfitDetected"] is True


def test_save_training_artifacts_writes_history_and_curves(tmp_path) -> None:
    history = [
        {
            "epoch": 1,
            "trainLoss": 0.8,
            "trainAccuracy": 0.7,
            "trainF1": 0.68,
            "validationLoss": 0.9,
            "validationAccuracy": 0.6,
            "validationF1": 0.65,
            "validationPrAuc": 0.62,
        },
        {
            "epoch": 2,
            "trainLoss": 0.5,
            "trainAccuracy": 0.85,
            "trainF1": 0.84,
            "validationLoss": 0.6,
            "validationAccuracy": 0.8,
            "validationF1": 0.82,
            "validationPrAuc": 0.86,
        },
    ]

    save_training_artifacts(history, 2, tmp_path)

    saved = json.loads((tmp_path / "training_history.json").read_text(encoding="utf-8"))
    assert saved == {
        "bestEpoch": 2,
        "overfitDetected": False,
        "overfitEpoch": None,
        "epochs": history,
    }
    assert (tmp_path / "training_curves.png").is_file()
