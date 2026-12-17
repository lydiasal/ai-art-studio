"""Part 1 — Optuna search over the fine-tuning hyperparameters.

The assignment asks specifically for Optuna on the fine-tuning stage, tuning
things like learning rate and batch size, with every configuration and its
train/validation metrics logged in W&B. Each trial is a full fine-tuning run
(frozen stages + unfrozen stage(s) + head), scored on validation top-1.
The held-out test set is never seen here.

Usage:
  python -m src.tune_analyzer --trials 30
  python -m src.tune_analyzer --retrain-best        # trains + saves the winner
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from src.train_analyzer import TrainConfig, train

ROOT = Path(__file__).resolve().parent.parent
STORAGE = f"sqlite:///{ROOT / 'data' / 'optuna_analyzer.db'}"
STUDY_NAME = "part1-finetune"
REPORT = ROOT / "reports" / "optuna_analyzer.json"

# Documented in the report as the search space.
SEARCH_SPACE = {
    "head_lr": "log-uniform 1e-4 .. 1e-2",
    "backbone_lr": "log-uniform 1e-5 .. 1e-3",
    "batch_size": "categorical {16, 32, 64}",
    "weight_decay": "log-uniform 1e-5 .. 1e-2",
    "dropout": "uniform 0.0 .. 0.5",
    "unfreeze": "categorical {1, 2}  (layer4, or layer3+layer4)",
    "label_smoothing": "categorical {0.0, 0.05, 0.1}",
    "aug": "categorical {light, standard}",
    "head_hidden": "categorical {0, 256}",
}


def suggest(trial: optuna.Trial, epochs: int, hierarchical: bool) -> TrainConfig:
    return TrainConfig(
        preset="finetune_optuna",
        backbone="resnet18",
        hierarchical=hierarchical,
        unfreeze=trial.suggest_categorical("unfreeze", [1, 2]),
        epochs=epochs,
        batch_size=trial.suggest_categorical("batch_size", [16, 32, 64]),
        head_lr=trial.suggest_float("head_lr", 1e-4, 1e-2, log=True),
        backbone_lr=trial.suggest_float("backbone_lr", 1e-5, 1e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.5),
        head_hidden=trial.suggest_categorical("head_hidden", [0, 256]),
        label_smoothing=trial.suggest_categorical("label_smoothing", [0.0, 0.05, 0.1]),
        aug=trial.suggest_categorical("aug", ["light", "standard"]),
        workers=2,
        patience=4,
        tags=["part1", "finetune", "optuna"],
    )


def make_objective(epochs: int, hierarchical: bool, use_wandb: bool):
    def objective(trial: optuna.Trial) -> float:
        cfg = suggest(trial, epochs, hierarchical)
        result = train(
            cfg,
            run_name=f"optuna-trial-{trial.number:03d}",
            use_wandb=use_wandb,
            save_as=None,
            trial=trial,
        )
        for key, value in result["best"].items():
            if isinstance(value, (int, float)):
                trial.set_user_attr(key, value)
        trial.set_user_attr("minutes", result["minutes"])
        return result["best"]["val_breed_acc"]

    return objective


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--hierarchical", action="store_true")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--retrain-best", action="store_true")
    ap.add_argument("--save-as", default="analyzer_finetune")
    ap.add_argument("--study", default=STUDY_NAME)
    args = ap.parse_args()

    study = optuna.create_study(
        study_name=args.study, storage=STORAGE, direction="maximize",
        load_if_exists=True,
        sampler=TPESampler(seed=1337, multivariate=True),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )

    if args.retrain_best:
        best = study.best_trial
        print(f"best trial {best.number}: val_acc={best.value:.4f}")
        print(json.dumps(best.params, indent=2))
        cfg = TrainConfig(
            preset="finetune_best", backbone="resnet18",
            hierarchical=args.hierarchical, epochs=args.epochs + 6,
            workers=2, patience=6, tags=["part1", "finetune", "best"],
            **{k: v for k, v in best.params.items()},
        )
        train(cfg, run_name=f"part1-{args.save_as}", use_wandb=not args.no_wandb,
              save_as=args.save_as)
        return

    study.optimize(make_objective(args.epochs, args.hierarchical, not args.no_wandb),
                   n_trials=args.trials, gc_after_trial=True)
    # counts PRUNED trials too (Optuna stores their last value); see `state` for the real count
    done = [t for t in study.trials if t.value is not None]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "study": args.study,
        "search_space": SEARCH_SPACE,
        "sampler": "TPESampler(multivariate=True, seed=1337)",
        "pruner": "MedianPruner(n_startup_trials=5, n_warmup_steps=3)",
        "objective": "validation top-1 breed accuracy (held-out test set never used here)",
        "epochs_per_trial": args.epochs,
        "n_trials": len(study.trials),
        "n_completed": len(done),
        "n_pruned": sum(1 for t in study.trials if t.state.name == "PRUNED"),
        "best_value": study.best_value,
        "best_params": study.best_params,
        "trials": [
            {"number": t.number, "state": t.state.name, "value": t.value,
             "params": t.params, "user_attrs": t.user_attrs}
            for t in study.trials
        ],
    }, indent=2))
    print(f"\nbest val top-1 = {study.best_value:.4f}")
    print(json.dumps(study.best_params, indent=2))
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
