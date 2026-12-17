"""Check for the guide line-number pass: CODE_GUIDE.md's line references point at what they describe.

Stdlib only, read-only. After the Stage 3 merges many line numbers in CODE_GUIDE.md were stale.
Each entry below is (the guide's text around one reference, with {N} where the line number or
range stands; the cited file; a distinctive token the guide's sentence names). For every entry
the check finds that text in the guide exactly once, reads the number or range at {N}, and
asserts that the token occurs in those lines of the cited file. PASS when every entry holds.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
guide = (ROOT / "CODE_GUIDE.md").read_text(encoding="utf-8")
NUM = r"(\d+)(?:\s*[–-]\s*(\d+))?"

ENG, APP, TST = "student/engine.py", "student/app.py", "tests/run_tests.py"
ENH, NST, SC = "src/enhance.py", "src/nst.py", "src/style_classifier.py"
CAL, MOD, TRA, TUN = "src/calibrate_ood.py", "src/models.py", "src/train_analyzer.py", "src/tune_analyzer.py"
REP, CUR, RFB, AP3 = "src/build_report.py", "src/curator.py", "src/run_feature_b.py", "src/analysis_part3.py"

REFS = [
    # student/engine.py
    ("at startup (`__init__`, line {N})", ENG, "manifest.json"),
    ("| at startup (line {N}) |", ENG, "style_policy.json"),
    ("and again on the first Subject click (line {N})", ENG, "analyzer_final.pt"),
    ("and on Subject (line {N})", ENG, "ood.json"),
    ("and on the first Generate (line {N})", ENG, "style_classifier.pt"),
    ("and on the first curator search (line {N})", ENG, "curator.pt"),
    ("`__init__` and `_load_style_policy`, lines {N}:", ENG, "def _load_style_policy"),
    ("`analyzer` (lines {N}) rebuilds", ENG, "def analyzer"),
    ("`analyze_subject` and `_ood_score`, lines {N}:", ENG, "def analyze_subject"),
    ("`_ood_score` ({N}) can compute five scores", ENG, "def _ood_score"),
    ("`stylize`, lines {N}:", ENG, "def stylize"),
    ("`generate`, `_style_file_for` and `_baseline`, lines {N}:", ENG, "def generate"),
    ("Line {N} looks up the painting's file name", ENG, "self._style_file_for("),
    ("`_style_file_for` ({N}) maps the title back", ENG, "def _style_file_for"),
    ('`mode="baseline"` ({N}) paints once', ENG, 'mode == "baseline"'),
    ("through `_baseline` ({N}). `_baseline` calls", ENG, "def _baseline"),
    ('`mode="enhanced"` ({N}) runs', ENG, "self.enhancer.enhance("),
    ("Lines {N} are the **fallback**", ENG, "baseline_fallback"),
    ("`packed` ({N}) gives both modes", ENG, "def packed"),
    ("and `match_style`, lines {N}: what the app says", ENG, "def match_style"),
    ("both saved learned rankers** (lines {N})", ENG, "fusion=fusion"),
    ("See `engine.py` lines {N} and `src/enhance.py`", ENG, "def generate"),
    ("Generate button (`student/engine.py:{N}`)", ENG, "self.enhancer.enhance("),
    ("default `k=5` (`student/engine.py:{N}`)", ENG, "k: int = 5"),
    ("model card (`engine.py:{N}`)", ENG, '"curator.pt"'),
    ("`engine.py:{N}` imports `src.models.Analyzer`", ENG, "from src.models import Analyzer"),
    # student/app.py
    ("(`app.py` lines {N})", APP, "engine.style_policy"),
    ("`app.py` line {N} calls `model_card()`", APP, "engine.model_card()"),
    # tests/run_tests.py
    ("a test checks this (`run_tests.py` line {N})", TST, "engine_open_set_score_matches_the_calibration_script"),
    ("(`_have`, lines {N},", TST, "def _have"),
    ("unfair. The test at `tests/run_tests.py:{N}` checks it.", TST, "frozen_batchnorm_stays_in_eval_mode_during_training"),
    ("(`tests/run_tests.py:{N}`) checks all three", TST, "backbone_is_frozen_but_pixels_receive_gradient"),
    ("recorded in the tests (tests/run_tests.py:{N})", TST, "sum to 5.25"),
    ("`tests/run_tests.py` lines {N} check these formulas", TST, "ranking_metrics_are_perfect_for_the_ideal_order"),
    ("the hand-worked test in `tests/run_tests.py:{N}`", TST, "ranking_metrics_match_hand_computed_values"),
    ("`tests/run_tests.py:{N}` only checks two made-up hashes", TST, "duplicate_groups(hashes)"),
    # src/build_report.py
    ("(for example lines {N} and", REP, "100 of the 300 steps"),
    ("See `build_report.py` lines {N} and", REP, "100 of the 300 steps"),
    ("the descriptions of the 20 photos (`build_report.py` lines {N})", REP, "what it shows"),
    # src/models.py
    ("`set_unfreeze`, lines {N}, and the stage list", MOD, "def set_unfreeze"),
    ("the `train()` override, lines {N}.", MOD, "def train("),
    ("`param_groups`, lines {N}.", MOD, "def param_groups"),
    ("`n_trainable()` (line {N})", MOD, "def n_trainable"),
    # src/train_analyzer.py
    ("`TrainConfig`, lines {N}, and `PRESETS`", TRA, "class TrainConfig"),
    ("and `PRESETS`, lines {N}.", TRA, "PRESETS = {"),
    ("`_make_scheduler`, lines {N}.**", TRA, "def _make_scheduler"),
    ("after every **batch** (line {N})", TRA, "sched.step()"),
    ("as `n_trainable_params` (`train_analyzer.py:{N}`)", TRA, "n_trainable_params"),
    # src/tune_analyzer.py
    ("Optuna calls with `save_as=None` (`tune_analyzer.py:{N}`)", TUN, "save_as=None"),
    ("(study name `part1-finetune`, lines {N})", TUN, '"part1-finetune"'),
    ("`load_if_exists=True` (line {N})", TUN, "load_if_exists=True"),
    ("`MedianPruner` (line {N})", TUN, "MedianPruner("),
    # src/calibrate_ood.py
    ("`compute_scores`, lines {N}.", CAL, "def compute_scores"),
    ("`download=True`, line {N}", CAL, "download=True"),
    ("the code at line {N}, which computes +logsumexp", CAL, "torch.logsumexp"),
    ("The print at lines {N} used to add", CAL, "rejected as non-pet"),
    ("and `calibrate_ood.py:{N}` read them too", CAL, "content20"),
    # src/nst.py
    ("`VGGFeatures` (lines {N}):", NST, "class VGGFeatures"),
    ("**Line {N}:** load VGG-19", NST, "vgg19(weights="),
    ("`StyleTransfer.run` (lines {N}):", NST, "def run("),
    ("| `nst.py:{N}` | L-BFGS's", NST, "stalls"),
    # src/enhance.py
    ("and `src/enhance.py` lines {N}. Know the 9 candidates", ENH, "def enhance("),
    ("(`StylePolicy.load`, lines {N})", ENH, "def load("),
    ("**2. The candidate grid (lines {N}).**", ENH, "STYLE_WEIGHT_MULTIPLIERS"),
    ("The default at enhance.py:{N} and", ENH, "mu_ssim: float = 16.0"),
    ("Any value above 9 silently runs 9 (`enhance.py` lines {N})", ENH, "if trials:"),
    # src/style_classifier.py
    ("`StyleScorer` (lines {N}):", SC, "class StyleScorer"),
    ("`CropDataset` (lines {N}):", SC, "class CropDataset"),
    # src/curator.py
    ("via `src/curator.py` line {N}", CUR, "embed_images"),
    ("`cross_validate` {N}.**", CUR, "def cross_validate"),
    ("`train_head` {N}.**", CUR, "def train_head"),
    ('with "fusion weights were never fitted" (`curator.py:{N}`)', CUR, "fusion weights were never fitted"),
    # src/run_feature_b.py
    ("no embeddings are saved (`run_feature_b.py:{N}`)", RFB, "torch.save("),
    ("The diagonal head and the overfitting gap — lines {N}.", RFB, "diagonal_head_in_sample_vs_cv"),
    # src/analysis_part3.py
    ("relevant paintings' tags (lines {N})", AP3, "shares_a_tag_word"),
    ("against the baseline on `final` ({N})", AP3, "components_on_final_split"),
    ("(`components_by_query_group_on_final`, {N};", AP3, "components_by_query_group_on_final"),
    ("two splits' intervals overlap ({N}).", AP3, "intervals_overlap"),
    ("(`bootstrap_gain_difference`, lines {N};", AP3, "def bootstrap_gain_difference"),
    # the other cited files
    ("since R-25 they refuse to run (lines {N})", "run_all.sh", "ALLOW_RETRAIN"),
    ("**Run by:** `run_all.sh` line {N} for the baseline", "run_all.sh", "--preset baseline"),
    ("`run_all.sh` line {N}, `python -m src.style_classifier", "run_all.sh", "src.style_classifier"),
    ("`run_all.sh` (line {N}), README", "run_all.sh", "--finetuned analyzer_final"),
    ("The bucket shortcut (lines {N})", "src/data_pets.py", "> 400"),
    ("when it is missing (lines {N}).", "src/data_pets.py", "SPLIT_FILE.write_text"),
    ("in the hierarchical run (`analysis_part1.py:{N}`)", "src/analysis_part1.py", 'f"{finetuned}.pt"'),
    ("the ImageNet mapping (lines {N})", "src/analysis_part1.py", "IMAGENET_MATCH"),
    ("| `metrics_style.py:{N}` | SSIM is", "src/metrics_style.py", "Hand-rolled"),
    ('| `run_eval20.py:{N}` | "Eight', "src/run_eval20.py", "Eight different"),
    ("and tune_style.py:{N}. **No script", "src/tune_style.py", "--mu-ssim"),
    ("(freeze_evidence.py:{N})", "src/freeze_evidence.py", "ARTEFACTS"),
    ("the development scene types (`build_dev_content.py:{N}`)", "src/build_dev_content.py",
     "mirror the final evaluation photos"),
    ("(`_refuse_to_overwrite`, lines {N},", "src/tune_enhance.py", "def _refuse_to_overwrite"),
    ("stopped `render` (line {N} now", "src/tune_enhance.py", "EnhancementPolicy()"),
    ("Its `conclusion` string ({N})", "src/compare_optimizers.py", "stalls"),
    ("`preference_study.py:{N}` and", "src/preference_study.py", "content20"),
    ("`build_figures.py:{N}` now plots", "src/build_figures.py", "analyzer_finetune_test_logits.pt"),
    ('| "Nothing in `src/` is imported by the running app" (line {N})', "EXPLAINER.md",
     "Nothing in `src/` is imported"),
    ('**Lines {N}, "no number in the report is typed by hand', "EXPLAINER.md",
     "no number in the report is typed by hand"),
]

fail = 0
files = set()
for template, rel, token in REFS:
    files.add(rel)
    pattern = re.escape(template).replace(re.escape("{N}"), NUM)
    hits = list(re.finditer(pattern, guide))
    where = template.replace("{N}", "…")
    if len(hits) != 1:
        print(f"FAIL  {rel}: guide text '{where}' found {len(hits)} times (expected once)")
        fail = 1
        continue
    a = int(hits[0].group(1))
    b = int(hits[0].group(2) or a)
    text = (ROOT / rel).read_text(encoding="utf-8").splitlines()
    ok = 1 <= a <= b <= len(text) and token in "\n".join(text[a - 1:b])
    cited = f"{a}" if a == b else f"{a}-{b}"
    print(("PASS  " if ok else "FAIL  ") + f"{rel}:{cited} holds {token!r}   (guide: '{where}')")
    fail |= not ok

print(f"\n{len(REFS)} references over {len(files)} files: {'FAIL' if fail else 'PASS'}")
sys.exit(fail)
