import argparse
from collections.abc import Sequence
import json

import pandas as pd
import torch

from .config import (
    ARTIFACTS_DIR,
    CATEGORIES,
    RANDOM_STATE,
    REPORTS_DIR,
    SPLITS_DIR,
    resolve_project_path,
)
from .preprocessing import load_rgb_tensor
from .train_cae import ConvAutoencoder, reconstruction_loss, select_device, set_reproducibility


def load_loss_history(category: str) -> dict:
    artifact_path = ARTIFACTS_DIR / f"{category}_cae.pt"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Falta el artefacto CAE: {artifact_path}")

    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
    train_losses = [float(value) for value in artifact["train_losses"]]
    val_losses = [float(value) for value in artifact["val_losses"]]
    if not train_losses or not val_losses:
        raise ValueError(f"El artefacto {category} no contiene historiales de perdida")

    train_min = min(train_losses)
    val_min = min(val_losses)
    train_min_epoch = train_losses.index(train_min) + 1
    val_min_epoch = val_losses.index(val_min) + 1
    final_gap = val_losses[-1] - train_losses[-1]
    final_val_relative_to_min = (
        (val_losses[-1] - val_min) / abs(val_min) if val_min != 0 else 0.0
    )
    loss_optimal = (
        final_val_relative_to_min <= 0.02
        and val_min_epoch >= max(1, len(val_losses) - 8)
    )

    return {
        "category": category,
        "test": "existing_loss_curve",
        "epochs": len(train_losses),
        "train_loss_initial": train_losses[0],
        "train_loss_final": train_losses[-1],
        "train_loss_min": train_min,
        "train_loss_min_epoch": train_min_epoch,
        "val_loss_initial": val_losses[0],
        "val_loss_final": val_losses[-1],
        "val_loss_min": val_min,
        "val_loss_min_epoch": val_min_epoch,
        "final_gap_val_minus_train": final_gap,
        "final_val_relative_to_min": final_val_relative_to_min,
        "loss_optimal": bool(loss_optimal),
    }


def overfit_single_batch(category: str, iterations: int, learning_rate: float) -> dict:
    split_path = SPLITS_DIR / f"{category}_splits.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_paths = [resolve_project_path(path) for path in split["train"]]
    if len(train_paths) < 10:
        raise ValueError(f"{category} tiene menos de 10 imagenes de entrenamiento")

    set_reproducibility(RANDOM_STATE)
    device = select_device()
    images = torch.stack([
        torch.from_numpy(load_rgb_tensor(path, 256))
        for path in train_paths[:10]
    ]).to(device)

    model = ConvAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    model.train()
    initial_loss = None
    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        reconstruction = model(images)
        loss = reconstruction_loss(reconstruction, images)
        if initial_loss is None:
            initial_loss = float(loss.item())
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        reconstruction = model(images)
        final_loss = float(reconstruction_loss(reconstruction, images).item())
        mse = float(torch.mean((images - reconstruction) ** 2).item())
        l1 = float(torch.mean(torch.abs(images - reconstruction)).item())

    reduction = (initial_loss - final_loss) / abs(initial_loss) if initial_loss else 0.0
    overfit_passed = reduction >= 0.50 and final_loss <= initial_loss * 0.50

    return {
        "category": category,
        "test": "single_batch_10_images",
        "epochs": iterations,
        "batch_size": 10,
        "learning_rate": learning_rate,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_reduction_ratio": reduction,
        "final_mse": mse,
        "final_l1": l1,
        "overfit_passed": bool(overfit_passed),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnostico previo al reentrenamiento")
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=CATEGORIES)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args(argv)
    if args.iterations <= 0:
        parser.error("--iterations debe ser mayor que 0")
    if args.learning_rate <= 0:
        parser.error("--learning-rate debe ser mayor que 0")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    rows = []
    for category in args.categories:
        try:
            rows.append(load_loss_history(category))
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[ERROR] curva {category}: {exc}")
            continue
        try:
            rows.append(overfit_single_batch(category, args.iterations, args.learning_rate))
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[ERROR] overfit {category}: {exc}")

    if not rows:
        raise SystemExit("No se pudo ejecutar ninguna prueba")

    frame = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORTS_DIR / "pre_retrain_diagnostics.csv"
    frame.to_csv(csv_path, index=False)
    print(frame.to_string(index=False))
    print(f"\nDiagnostico numerico guardado en: {csv_path}")


if __name__ == "__main__":
    main()
