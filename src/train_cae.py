import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import (
    ARTIFACTS_DIR,
    CAE_BATCH_SIZE,
    CAE_EPOCHS,
    CAE_LEARNING_RATE,
    CATEGORIES,
    RANDOM_STATE,
    REPORTS_DIR,
    SPLITS_DIR,
    resolve_project_path,
)
from .preprocessing import load_rgb_tensor


class ConvAutoencoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class ImageTensorDataset(Dataset):
    def __init__(self, paths: Sequence[Path], img_size: int) -> None:
        self.paths = [Path(path) for path in paths]
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.from_numpy(load_rgb_tensor(self.paths[index], self.img_size))


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def patch_scores(images: torch.Tensor, reconstructions: torch.Tensor) -> np.ndarray:
    pixel_error = torch.mean((images - reconstructions) ** 2, dim=1, keepdim=True)
    pooled = F.avg_pool2d(pixel_error, kernel_size=16, stride=8)
    return torch.amax(pooled, dim=(1, 2, 3)).detach().cpu().numpy()


def reconstruction_loss(reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(reconstruction, target) + F.l1_loss(reconstruction, target)


def plot_loss_curve(train_losses: list[float], val_losses: list[float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_losses, label="train")
    ax.plot(val_losses, label="val_good")
    ax.set_xlabel("Epoca")
    ax.set_ylabel("MSE + L1")
    ax.set_title("Curva de perdida del CAE")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_split_paths(category: str) -> tuple[list[Path], list[Path]]:
    split_path = SPLITS_DIR / f"{category}_splits.json"
    if not split_path.exists():
        raise FileNotFoundError(
            f"Falta {split_path}. Ejecuta primero train_pca para generar los splits."
        )
    split_doc = json.loads(split_path.read_text(encoding="utf-8"))
    train_paths = [resolve_project_path(path) for path in split_doc["train"]]
    val_paths = [resolve_project_path(path) for path in split_doc["val_good"]]
    if not train_paths or not val_paths:
        raise ValueError(f"El split de {category} no contiene train y val_good")
    return train_paths, val_paths


def train_category(category: str, img_size: int, epochs: int, percentile: float) -> dict:
    set_reproducibility(RANDOM_STATE)
    train_paths, val_paths = load_split_paths(category)
    device = select_device()

    train_loader = DataLoader(
        ImageTensorDataset(train_paths, img_size),
        batch_size=CAE_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        ImageTensorDataset(val_paths, img_size),
        batch_size=CAE_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = ConvAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CAE_LEARNING_RATE)

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_state = None
    stale_epochs = 0

    for epoch in range(epochs):
        model.train()
        train_epoch_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction = model(batch)
            loss = reconstruction_loss(reconstruction, batch)
            loss.backward()
            optimizer.step()
            train_epoch_loss += loss.item() * batch.size(0)

        train_loss = train_epoch_loss / len(train_loader.dataset)
        model.eval()
        val_epoch_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                reconstruction = model(batch)
                loss = reconstruction_loss(reconstruction, batch)
                val_epoch_loss += loss.item() * batch.size(0)
        val_loss = val_epoch_loss / len(val_loader.dataset)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1

        print(
            f"[{category}] epoch={epoch + 1}/{epochs} "
            f"train_loss={train_loss:.6f} val_loss={val_loss:.6f}"
        )
        if stale_epochs >= 8:
            print(f"[{category}] Early stopping activado")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    val_scores = []
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            reconstruction = model(batch)
            val_scores.extend(patch_scores(batch, reconstruction))
    threshold = float(np.percentile(np.asarray(val_scores), percentile))

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = ARTIFACTS_DIR / f"{category}_cae.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "threshold": threshold,
        "img_size": img_size,
        "category": category,
        "percentile": percentile,
        "device": str(device),
        "train_losses": train_losses,
        "val_losses": val_losses,
    }, artifact_path)

    loss_path = REPORTS_DIR / f"{category}_loss_curve.png"
    plot_loss_curve(train_losses, val_losses, loss_path)
    split_doc = json.loads(
        (SPLITS_DIR / f"{category}_splits.json").read_text(encoding="utf-8")
    )
    return {
        "category": category,
        "train": len(train_paths),
        "val_good": len(val_paths),
        "test": len(split_doc["test"]),
        "threshold": threshold,
        "epochs": len(train_losses),
        "artifact": str(artifact_path),
        "loss_curve": str(loss_path),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena CAE por categoria MVTec AD")
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=CATEGORIES)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=CAE_EPOCHS)
    parser.add_argument("--percentile", type=float, default=99.0)
    args = parser.parse_args(argv)
    if args.img_size != 256:
        parser.error("La Fase 2 requiere --img-size 256")
    if args.epochs <= 0:
        parser.error("--epochs debe ser mayor que 0")
    if not 0 < args.percentile <= 100:
        parser.error("--percentile debe estar en (0, 100]")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    print(f"Dispositivo: {select_device()}")
    for category in args.categories:
        try:
            result = train_category(category, args.img_size, args.epochs, args.percentile)
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[ERROR] {category}: {exc}")
            continue
        print(
            f"- {category}: train={result['train']}, val_good={result['val_good']}, "
            f"test={result['test']} (solo lectura), epocas={result['epochs']}, "
            f"umbral={result['threshold']:.8f}"
        )


if __name__ == "__main__":
    main()
