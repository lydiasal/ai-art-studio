"""Part 1 training / evaluation loop with W&B logging.

Used three ways:
  1. baseline      — frozen backbone, head only            (`--preset baseline`)
  2. finetuned     — last block(s) unfrozen, Optuna-tuned   (`--preset finetune`)
  3. hierarchical  — as 2 plus a species head (the extension)

Every run logs its full configuration and per-epoch train/validation metrics to
Weights & Biases, which is what the assignment asks for.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src import data_pets
from src.device import pick_device, seed_everything
from src.models import Analyzer

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "student" / "checkpoints"
WANDB_PROJECT = "ai-art-studio-analyzer"


@dataclass
class TrainConfig:
    preset: str = "baseline"
    backbone: str = "resnet18"
    hierarchical: bool = False
    unfreeze: int = 0
    epochs: int = 12
    batch_size: int = 32
    head_lr: float = 3e-3
    backbone_lr: float = 3e-4
    weight_decay: float = 1e-4
    dropout: float = 0.2
    head_hidden: int = 0
    label_smoothing: float = 0.05
    species_loss_weight: float = 0.3
    image_size: int = 224
    aug: str = "standard"
    scheduler: str = "cosine"
    warmup_epochs: int = 1
    seed: int = 1337
    workers: int = 4
    patience: int = 5
    tags: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------

def _metrics(breed_logits: torch.Tensor, breed_y: torch.Tensor,
             species_logits: torch.Tensor | None, species_y: torch.Tensor,
             b2s: torch.Tensor) -> dict[str, float]:
    out: dict[str, float] = {}
    probs = breed_logits.softmax(-1)
    pred = probs.argmax(-1)
    out["breed_acc"] = float((pred == breed_y).float().mean())
    k = min(5, breed_logits.shape[1])
    top5 = breed_logits.topk(k, dim=-1).indices
    out["breed_top5"] = float((top5 == breed_y[:, None]).any(-1).float().mean())
    out["breed_macro_f1"] = float(
        f1_score(breed_y.cpu().numpy(), pred.cpu().numpy(), average="macro", zero_division=0)
    )
    # Species accuracy implied by the breed prediction (always available).
    implied = b2s.to(pred.device)[pred]
    out["species_acc_from_breed"] = float((implied == species_y).float().mean())
    if species_logits is not None:
        spred = species_logits.argmax(-1)
        out["species_acc"] = float((spred == species_y).float().mean())
        out["species_macro_f1"] = float(
            f1_score(species_y.cpu().numpy(), spred.cpu().numpy(), average="macro", zero_division=0)
        )
        # Hierarchy consistency: does the species head agree with the breed head's parent?
        out["hierarchy_consistency"] = float((spred == implied).float().mean())
        # Breed accuracy restricted to images whose species was predicted correctly.
        ok = spred == species_y
        out["breed_acc_given_species_right"] = (
            float((pred[ok] == breed_y[ok]).float().mean()) if ok.any() else 0.0
        )
    return out


@torch.no_grad()
def evaluate(model: Analyzer, loader: DataLoader, device: torch.device,
             b2s: torch.Tensor, criterion: nn.Module,
             species_loss_weight: float = 0.0) -> tuple[dict[str, float], dict]:
    model.eval()
    all_breed, all_species, breed_y, species_y = [], [], [], []
    loss_sum, n = 0.0, 0
    for x, by, sy in loader:
        x = x.to(device, non_blocking=True)
        by_d, sy_d = by.to(device), sy.to(device)
        out = model(x)
        loss = criterion(out["breed"], by_d)
        if "species" in out and species_loss_weight:
            loss = loss + species_loss_weight * F.cross_entropy(out["species"], sy_d)
        loss_sum += float(loss) * x.size(0)
        n += x.size(0)
        all_breed.append(out["breed"].float().cpu())
        if "species" in out:
            all_species.append(out["species"].float().cpu())
        breed_y.append(by)
        species_y.append(sy)
    breed_logits = torch.cat(all_breed)
    species_logits = torch.cat(all_species) if all_species else None
    by_t, sy_t = torch.cat(breed_y), torch.cat(species_y)
    m = _metrics(breed_logits, by_t, species_logits, sy_t, b2s)
    m["loss"] = loss_sum / max(1, n)
    raw = {"breed_logits": breed_logits, "species_logits": species_logits,
           "breed_y": by_t, "species_y": sy_t}
    return m, raw


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------

def _make_scheduler(opt, cfg: TrainConfig, steps_per_epoch: int):
    total = max(1, cfg.epochs * steps_per_epoch)
    warm = max(0, cfg.warmup_epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if warm and step < warm:
            return (step + 1) / warm
        if cfg.scheduler == "cosine":
            t = (step - warm) / max(1, total - warm)
            return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def train(cfg: TrainConfig, run_name: str | None = None, use_wandb: bool = True,
          save_as: str | None = None, trial=None, loaders_cache: dict | None = None) -> dict:
    seed_everything(cfg.seed)
    device = pick_device()
    splits = data_pets.build_splits()
    b2s = data_pets.breed_to_species(splits)

    dl = loaders_cache if loaders_cache is not None else data_pets.loaders(
        batch_size=cfg.batch_size, size=cfg.image_size, aug=cfg.aug, workers=cfg.workers,
        splits=splits,
    )

    model = Analyzer(
        backbone=cfg.backbone, n_breeds=len(splits.breed_names), hierarchical=cfg.hierarchical,
        unfreeze=cfg.unfreeze, dropout=cfg.dropout, head_hidden=cfg.head_hidden,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    opt = torch.optim.AdamW(
        model.param_groups(cfg.head_lr, cfg.backbone_lr), weight_decay=cfg.weight_decay
    )
    sched = _make_scheduler(opt, cfg, len(dl["train"]))

    run = None
    if use_wandb:
        import wandb

        run = wandb.init(
            project=WANDB_PROJECT, name=run_name or cfg.preset,
            config={**cfg.as_dict(), "n_trainable_params": model.n_trainable(),
                    "device": str(device), "train_size": len(dl["train"].dataset),
                    "val_size": len(dl["val"].dataset), "test_size": len(dl["test"].dataset)},
            tags=cfg.tags or [cfg.preset], reinit=True,
        )

    best = {"val_breed_acc": -1.0, "epoch": -1}
    best_state = None
    history: list[dict] = []
    bad_epochs = 0
    t_start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        run_loss, seen, correct = 0.0, 0, 0
        for x, by, sy in dl["train"]:
            x = x.to(device, non_blocking=True)
            by_d, sy_d = by.to(device), sy.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out["breed"], by_d)
            if "species" in out and cfg.species_loss_weight:
                loss = loss + cfg.species_loss_weight * F.cross_entropy(out["species"], sy_d)
            loss.backward()
            opt.step()
            sched.step()
            run_loss += float(loss.detach()) * x.size(0)
            seen += x.size(0)
            correct += int((out["breed"].argmax(-1) == by_d).sum())
        train_metrics = {"loss": run_loss / seen, "breed_acc": correct / seen}
        val_metrics, _ = evaluate(model, dl["val"], device, b2s, criterion,
                                  cfg.species_loss_weight if cfg.hierarchical else 0.0)

        row = {"epoch": epoch,
               **{f"train/{k}": v for k, v in train_metrics.items()},
               **{f"val/{k}": v for k, v in val_metrics.items()},
               "lr/head": opt.param_groups[0]["lr"],
               "time/elapsed_s": time.time() - t_start}
        history.append(row)
        if run is not None:
            run.log(row, step=epoch)
        print(f"[{cfg.preset}] epoch {epoch:02d}/{cfg.epochs} "
              f"train_loss {train_metrics['loss']:.4f} train_acc {train_metrics['breed_acc']:.4f} "
              f"val_acc {val_metrics['breed_acc']:.4f} val_f1 {val_metrics['breed_macro_f1']:.4f}"
              + (f" val_species {val_metrics['species_acc']:.4f}" if "species_acc" in val_metrics else ""))

        if val_metrics["breed_acc"] > best["val_breed_acc"]:
            best = {"val_breed_acc": val_metrics["breed_acc"], "epoch": epoch, **{f"val_{k}": v for k, v in val_metrics.items()}}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if cfg.patience and bad_epochs >= cfg.patience:
                print(f"[{cfg.preset}] early stop at epoch {epoch} (no val gain for {bad_epochs})")
                break

        if trial is not None:
            trial.report(val_metrics["breed_acc"], epoch)
            import optuna

            if trial.should_prune():
                if run is not None:
                    run.finish()
                raise optuna.TrialPruned()

    if best_state is not None:
        model.load_state_dict(best_state)

    result = {"config": cfg.as_dict(), "best": best, "history": history,
              "minutes": (time.time() - t_start) / 60}

    if save_as:
        test_metrics, raw = evaluate(model, dl["test"], device, b2s, criterion,
                                     cfg.species_loss_weight if cfg.hierarchical else 0.0)
        result["test"] = test_metrics
        CKPT.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": model.state_dict(),
            "config": cfg.as_dict(),
            "breed_names": splits.breed_names,
            "species_names": list(data_pets.SPECIES_NAMES),
            "breed_to_species": b2s.tolist(),
            "best_val": best,
            "test": test_metrics,
            "image_size": cfg.image_size,
            "normalize": {"mean": data_pets.IMAGENET_MEAN, "std": data_pets.IMAGENET_STD},
        }, CKPT / f"{save_as}.pt")
        torch.save({"breed_logits": raw["breed_logits"], "species_logits": raw["species_logits"],
                    "breed_y": raw["breed_y"], "species_y": raw["species_y"]},
                   CKPT / f"{save_as}_test_logits.pt")
        (ROOT / "reports" / f"{save_as}_result.json").write_text(json.dumps(result, indent=2))
        print(f"[{cfg.preset}] TEST {json.dumps(test_metrics, indent=2)}")
        if run is not None:
            run.summary.update({f"test/{k}": v for k, v in test_metrics.items()})

    if run is not None:
        run.summary.update({f"best/{k}": v for k, v in best.items()})
        run.finish()
    return result


PRESETS = {
    "baseline": TrainConfig(preset="baseline", unfreeze=0, hierarchical=False,
                            head_lr=3e-3, epochs=15, tags=["part1", "baseline", "frozen"]),
    "finetune": TrainConfig(preset="finetune", unfreeze=1, hierarchical=False,
                            head_lr=1e-3, backbone_lr=1e-4, epochs=15,
                            tags=["part1", "finetune"]),
    "hierarchical": TrainConfig(preset="hierarchical", unfreeze=1, hierarchical=True,
                                head_lr=1e-3, backbone_lr=1e-4, epochs=15,
                                tags=["part1", "extension", "hierarchical"]),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS), default="baseline")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--save-as")
    ap.add_argument("--name")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()

    cfg = PRESETS[args.preset]
    if args.epochs:
        cfg = TrainConfig(**{**cfg.as_dict(), "epochs": args.epochs})
    if args.workers is not None:
        cfg = TrainConfig(**{**cfg.as_dict(), "workers": args.workers})
    train(cfg, run_name=args.name, use_wandb=not args.no_wandb,
          save_as=args.save_as or args.preset)


if __name__ == "__main__":
    main()
