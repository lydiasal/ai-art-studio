"""Check for R-34: the report says how the Part 1 models were trained.

Builds the report in a temporary copy of the repo (no .git, review/, *.pt or data/) and compares
the new §1.2 paragraph and settings table, and the §1.5 sentence on the second head, with the
config saved in reports/analyzer_{baseline,finetune,final}_result.json and with
src/train_analyzer.py (AdamW, warm-up + cosine, best-epoch restore, species loss).

    <course python> -I review/checks/fix_R-34.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ok = True


def check(cond, what):
    global ok
    print(("PASS  " if cond else "FAIL  ") + what)
    ok &= bool(cond)


def build_report() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "repo"
        shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "review", "*.pt", "data", ".claude"))
        subprocess.run([sys.executable, "-m", "src.build_report"], cwd=dst, check=True,
                       stdout=subprocess.DEVNULL)
        return (dst / "reports" / "REPORT.md").read_text()


cfg = [json.loads((ROOT / "reports" / f"analyzer_{k}_result.json").read_text())["config"]
       for k in ("baseline", "finetune", "final")]
search_epochs = json.loads((ROOT / "reports" / "optuna_analyzer.json").read_text())["epochs_per_trial"]
ta = (ROOT / "src" / "train_analyzer.py").read_text()
check("torch.optim.AdamW(" in ta and 'cfg.scheduler == "cosine"' in ta and "best_state" in ta
      and "cfg.species_loss_weight * F.cross_entropy" in ta,
      "train_analyzer.py really uses AdamW, cosine, best-epoch restore and a weighted species CE")

md = build_report()
s12 = md.split("### 1.2")[1].split("### 1.3")[0]
cb, cf, ch = cfg
para = next((l for l in s12.splitlines() if l.startswith("**How the models were trained.**")), "")
check(bool(para), "§1.2 has a 'How the models were trained' paragraph")
for want in ("cross-entropy", "AdamW", f"{cf['warmup_epochs']} warm-up epoch",
             f"{cf['scheduler']} learning-rate schedule", "early stopping",
             f"up to {cf['epochs']} epochs with patience {cf['patience']}",
             f"{search_epochs}-epoch search trials",
             f"weight {ch['species_loss_weight']:g}", "not tuned separately"):
    check(want in para, f"paragraph says '{want}'")


def row(name):
    line = next((l for l in s12.splitlines() if l.startswith(f"| {name} |")), None)
    return [c.strip() for c in line.strip("|").split("|")][1:] if line else None


sig = lambda x: f"{x:.3g}"  # noqa: E731
check(row("epochs (max) / patience") == [f"{c['epochs']} / {c['patience']}" for c in cfg],
      "table: epochs / patience from config")
check(row("head lr / backbone lr") == [f"{sig(cb['head_lr'])} / — (frozen)"]
      + [f"{sig(c['head_lr'])} / {sig(c['backbone_lr'])}" for c in (cf, ch)],
      "table: learning rates from config (baseline backbone frozen)")
for name, key, fmt in (("batch size", "batch_size", str), ("weight decay", "weight_decay", sig),
                       ("dropout", "dropout", sig), ("augmentation", "aug", str),
                       ("label smoothing", "label_smoothing", lambda x: f"{x:g}")):
    check(row(name) == [fmt(c[key]) for c in cfg], f"table: {name} from config")
check(row("loss") == ["breed CE", "breed CE", f"breed CE + {ch['species_loss_weight']:g} × species CE"],
      "table: loss, with the species term only for the hierarchical model")
check(row("trained part") == ["head only", "layer4 + head", "layer4 + both heads"]
      and [c["unfreeze"] for c in cfg] == [0, 1, 1], "table: trained part matches config.unfreeze")
s15 = md.split("### 1.5")[1]
check(f"second linear head for cat/dog, trained jointly with loss = breed CE + "
      f"{ch['species_loss_weight']:g} × species CE" in s15, "§1.5 says how the second head is trained")
print("R-34:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
