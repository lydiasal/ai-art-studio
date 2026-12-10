"""AI Art Studio — student UI.

This file is the interface only; you normally do not need to edit it.
Buttons below call ArtEngine in engine.py, which you implement, and display
what it returns. Training and experiments belong in notebooks/.

REQUIRED: Subject (Part 1), Generate (Part 2), Models.
REQUIRED: Part 3. Implement at least one feature from the menu. Additional
features are optional. You may leave unselected features as placeholders.

Run from the repository root:
    python -m streamlit run student/app.py
"""

import hashlib
import io
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image

from engine import ArtEngine

PART3_RULE = (
    "Part 3 is required. Implement at least one feature from the menu. "
    "Additional features are optional. You may leave unselected features as placeholders."
)
TUNING_RULE = (
    "Part 1: Optuna tuning is required. Part 2: manual visual tuning establishes the baseline; "
    "search/Optuna may be used within enhancement but not required."
)

FEATURES = {
    "A": "A — Compact Gallery (autoencoder)",
    "B": "B — Semantic Curator (text to painting)",
    "C": "C — Vibe Matcher (sentiment)",
    "D": "D — Style Advisor (rank paintings)",
    "E": "E — Your own feature (needs approval)",
}

# PLACEHOLDER manual weights for exploring. They are not tuned values.
# Your baseline comes from style_policy["baseline"] once you have chosen it.
PLACEHOLDER_CONTENT_WEIGHT = 1.0
PLACEHOLDER_STYLE_WEIGHT = 1000.0
PLACEHOLDER_STEPS = 300

STYLE = """
<style>
.stApp { background: #f3eee4; color: #2a241f; }
h1, h2, h3 { font-family: Georgia, "Palatino Linotype", serif; letter-spacing: -0.02em; }
div[data-testid="stCaptionContainer"] { color: #6d6258; }
.model-line {
    display: inline-block;
    margin: 0.2rem 0 0.8rem 0;
    padding: 0.35rem 0.7rem;
    border-radius: 999px;
    background: #efe4d2;
    border: 1px solid #ddcfb8;
    color: #5c4636;
    font-size: 0.92rem;
}
div[data-testid="stSidebar"] { background: #ebe4d6; }
.stButton > button[kind="primary"] { background: #8c3a2f; border: none; }
.stButton > button[kind="primary"]:hover { background: #732f26; }
</style>
"""


@st.cache_resource
def get_engine() -> ArtEngine:
    return ArtEngine()


def show_image(image, caption: str) -> None:
    try:
        st.image(image, caption=caption, width="stretch")
    except TypeError:
        st.image(image, caption=caption, use_container_width=True)


def _signature(*parts) -> str:
    """A short key for one request: inputs plus settings."""
    return hashlib.sha1(repr(parts).encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------
# Photos. Every photo is a dict, so the original file size and name travel
# with the image (Feature A needs them).
# ----------------------------------------------------------------------

def _photo_from_bytes(data: bytes, name: str, origin: str) -> dict:
    image = Image.open(io.BytesIO(data))
    file_format = image.format or Path(name).suffix.lstrip(".").upper()
    return {
        "image": image.convert("RGB"),
        "name": name,
        "bytes": data,
        "size_bytes": len(data),
        "format": file_format,
        "digest": hashlib.sha1(data).hexdigest(),
        "origin": origin,
    }


def _source_info(photo: dict) -> dict:
    return {key: photo[key] for key in ("name", "size_bytes", "format", "digest", "origin")}


def _sample_paths(engine: ArtEngine) -> list[Path]:
    """Photos you put in materials/content/ (not in the repository) appear as samples."""
    folder = Path(engine.materials) / "content"
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def _choose_photo(label: str, key: str, engine: ArtEngine) -> dict | None:
    """Upload, or step through the sample photos. An upload takes priority."""
    uploaded = st.file_uploader(label, type=["jpg", "jpeg", "png"], key=f"{key}_upload")
    sample_key = f"{key}_sample"
    samples = _sample_paths(engine)
    if samples and st.button("Use a sample photo" if sample_key not in st.session_state else "Next sample photo",
                             key=f"{key}_sample_button"):
        index = (st.session_state.get(f"{key}_sample_index", -1) + 1) % len(samples)
        st.session_state[f"{key}_sample_index"] = index
        path = samples[index]
        st.session_state[sample_key] = _photo_from_bytes(path.read_bytes(), path.name, "sample")
    if uploaded is not None:
        return _photo_from_bytes(uploaded.getvalue(), uploaded.name, "upload")
    return st.session_state.get(sample_key)


def _model_line(text: str) -> None:
    if text:
        st.markdown(f'<p class="model-line">{text}</p>', unsafe_allow_html=True)


def _preview(image, caption: str) -> None:
    frame, _rest = st.columns([1, 1])
    with frame:
        show_image(image, caption)


def _progress(prefix: str):
    bar = st.progress(0.0, text=prefix)

    def on_step(step: int, total: int) -> None:
        if total:
            bar.progress(min(1.0, step / total), text=f"{prefix} {step} / {total}")

    return on_step


def _call(fn):
    """Run an engine method and turn failures into messages instead of a crash.

    Returns None on any failure, so a failed call never leaves a result behind.
    """
    try:
        return fn()
    except NotImplementedError as exc:
        st.info(f"Placeholder: `{exc}` is not implemented yet. Implement it in engine.py, not in this file.")
    except ValueError as exc:
        st.warning(f"Check the input: {exc}")
    except Exception as exc:  # noqa: BLE001 - show the student the real traceback
        st.error(f"The engine raised {type(exc).__name__}.")
        st.exception(exc)
    return None


def _current(key: str, signature: str):
    """The stored record for `key` if it was made from these inputs; else clear it."""
    record = st.session_state.get(key)
    if record is None:
        return None
    if record["signature"] != signature:
        del st.session_state[key]
        st.caption("Inputs or settings changed, so the previous result was cleared. Run it again.")
        return None
    return record


def _download_name(stem: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in stem)[:50]
    return f"{safe}_{datetime.now():%Y%m%d_%H%M%S}.png"


def _save_controls(image: Image.Image, filename: str, key: str) -> None:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    download, save = st.columns(2)
    download.download_button("Download image", data=buffer.getvalue(), file_name=filename,
                             mime="image/png", key=f"dl_{key}")
    if save.button("Save to outputs/saved", key=f"sv_{key}"):
        folder = Path(__file__).resolve().parent / "outputs" / "saved"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / filename
        image.save(path)
        st.success(f"Saved {path}")


# ----------------------------------------------------------------------
# Subject display
# ----------------------------------------------------------------------

def _show_scores(scores: dict) -> None:
    for name, value in scores.items():
        st.progress(min(1.0, max(0.0, float(value))), text=f"{name}  {float(value):.0%}")


def _show_subject(result: dict) -> None:
    """Single-label by default. Multi-label and hierarchical keys are shown when present.

    TODO(student), optional: extend this if your analyzer returns another output form.
    """
    if result.get("rejected"):
        st.metric("Predicted subject", "rejected")
        st.caption(result.get("reason", ""))
    else:
        st.metric("Predicted subject", str(result.get("label", "")))
        confidence = result.get("confidence")
        if confidence is not None:
            st.write(f"Confidence: {float(confidence):.0%}")
    for level in result.get("hierarchy") or []:
        confidence = level.get("confidence")
        suffix = f" ({float(confidence):.0%})" if confidence is not None else ""
        st.write(f"{level.get('level', '')}: **{level.get('label', '')}**{suffix}")
    if result.get("labels"):
        st.write("Labels")
        _show_scores({row["name"]: row.get("score", 0.0) for row in result["labels"]})
    st.caption(result.get("detail", ""))
    if result.get("scores"):
        _show_scores(result["scores"])


# ----------------------------------------------------------------------
# Generation. One click makes one record; the comparison is shown only
# when both outputs come from that same record.
# ----------------------------------------------------------------------

def _gen_signature(photo: dict, style_item: dict, cfg: dict, compare: bool) -> str:
    weights = (cfg["content_weight"], cfg["style_weight"]) if cfg["manual"] else None
    return _signature(photo["digest"], style_item["file"], cfg["manual"], weights,
                      cfg["steps"], cfg["size"], cfg["trials"], compare and not cfg["manual"])


def _result_caption(result: dict) -> str:
    # TODO(student), optional: extend this line if your generate() dict has more fields to show.
    parts = [str(result.get("mode", "result"))]
    if result.get("fallback_reason"):
        parts.append(f"fallback {result['fallback_reason']}")
    for key, label in (("content_weight", "content"), ("style_weight", "style")):
        if isinstance(result.get(key), (int, float)):
            parts.append(f"{label} {result[key]:.3g}")
    if isinstance(result.get("seconds"), (int, float)):
        parts.append(f"{result['seconds']:.1f}s")
    return " · ".join(parts)


def _run_generation(engine: ArtEngine, record_key: str, photo: dict, style_item: dict,
                    cfg: dict, compare: bool) -> None:
    st.session_state.pop(record_key, None)
    content = photo["image"]
    style_image = Image.open(style_item["path"]).convert("RGB")
    common = {"steps": cfg["steps"], "size": cfg["size"], "style_name": style_item["title"]}
    outputs = {}
    if cfg["manual"]:
        # engine.stylize (required): one paint with the sidebar weights.
        painted = _call(lambda: engine.stylize(
            content, style_image,
            content_weight=cfg["content_weight"], style_weight=cfg["style_weight"],
            progress=_progress("Manual paint"), **common,
        ))
        if painted is not None:
            outputs["main"] = dict(painted, mode="manual")
    else:
        extra = {"trials": cfg["trials"]} if cfg["trials"] else {}
        # engine.generate (required). Implement it in engine.py, not here.
        painted = _call(lambda: engine.generate(
            content, style_image, mode="enhanced", progress=_progress("Enhanced"), **common, **extra,
        ))
        if painted is not None:
            outputs["main"] = painted
            if compare:
                baseline = _call(lambda: engine.generate(
                    content, style_image, mode="baseline", progress=_progress("Baseline"), **common,
                ))
                if baseline is not None:
                    outputs["baseline"] = baseline
    if outputs.get("main") is None or outputs["main"].get("image") is None:
        if outputs.get("main") is not None:
            st.warning("The engine returned no image, so nothing was stored.")
        return
    st.session_state[record_key] = {
        "signature": _gen_signature(photo, style_item, cfg, compare),
        "outputs": outputs,
        "compare_requested": compare and not cfg["manual"],
        "style_title": style_item["title"],
        "photo_name": photo["name"],
        "download_name": _download_name(f"{outputs['main'].get('mode', 'result')}_{style_item['title']}"),
    }


def _show_generation(record: dict, key: str) -> None:
    outputs = record["outputs"]
    main = outputs["main"]
    st.caption(f"{record['photo_name']} × {record['style_title']}")
    if "baseline" in outputs and outputs["baseline"].get("image") is not None:
        left, right = st.columns(2)
        with left:
            show_image(outputs["baseline"]["image"], "Baseline")
            st.caption(_result_caption(outputs["baseline"]))
        with right:
            show_image(main["image"], "Enhanced")
            st.caption(_result_caption(main))
    else:
        if record["compare_requested"]:
            st.warning("The baseline run did not finish, so there is no comparison for this request.")
        _preview(main["image"], main.get("style_name", record["style_title"]))
        st.caption(_result_caption(main))
    _save_controls(main["image"], record["download_name"], key)


def _generation_block(engine: ArtEngine, key: str, photo: dict | None, style_item: dict | None,
                      cfg: dict, button: str = "Generate") -> None:
    """Generate button plus its result, shared by the Generate tab and features B, C, D."""
    compare = False
    if not cfg["manual"]:
        compare = st.checkbox("Also run the baseline for comparison", value=False, key=f"{key}_compare")
    ready = photo is not None and style_item is not None
    if not ready:
        st.caption("Choose a content photo and a painting to generate.")
    if st.button(button, type="primary", disabled=not ready, key=f"{key}_go"):
        _run_generation(engine, f"{key}_record", photo, style_item, cfg, compare)
    if ready:
        record = _current(f"{key}_record", _gen_signature(photo, style_item, cfg, compare))
        if record is not None:
            _show_generation(record, key)
    else:
        st.session_state.pop(f"{key}_record", None)


# ----------------------------------------------------------------------
# Ranked paintings (Features B and D)
# ----------------------------------------------------------------------

def _use_in_generate(file: str) -> None:
    st.session_state["gen_style"] = file
    st.session_state["gen_style_note"] = file


def _use_photo_in_generate(photo: dict) -> None:
    st.session_state["gen_sample"] = photo
    st.session_state["gen_photo_note"] = photo["name"]


def _ranked_picker(engine: ArtEngine, ranked: list, key: str) -> dict | None:
    """Previews of the ranked paintings and a selection. Returns the chosen style item."""
    rows = [row for row in ranked if row.get("file") in engine.style_by_file]
    unknown = [row.get("file") for row in ranked if row.get("file") not in engine.style_by_file]
    if unknown:
        st.warning(f"These ranked files are not in the gallery: {unknown}")
    if not rows:
        return None
    columns = st.columns(min(len(rows), 5))
    for rank, row in enumerate(rows):
        item = engine.style_by_file[row["file"]]
        with columns[rank % len(columns)]:
            score = row.get("score")
            score_text = f" · {float(score):.3f}" if isinstance(score, (int, float)) else ""
            show_image(item["path"], f"{rank + 1}. {item['title']}{score_text}")
            if row.get("reason"):
                st.caption(row["reason"])
    files = [row["file"] for row in rows]
    choice = st.radio(
        "Choose a painting",
        files,
        format_func=lambda f: f"{engine.style_by_file[f]['title']} — {engine.style_by_file[f]['artist']}",
        key=f"{key}_pick",
        horizontal=False,
    )
    st.button("Use in the Generate tab", key=f"{key}_use", on_click=_use_in_generate, args=(choice,))
    return engine.style_by_file[choice]


def _store_ranking(key: str, signature: str, result: dict) -> None:
    st.session_state.pop(f"{key}_pick", None)
    st.session_state[key] = {"signature": signature, "result": result}


# ----------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------

def _sidebar(engine: ArtEngine) -> tuple[dict, str]:
    policy = engine.style_policy
    baseline = policy.get("baseline") or {}
    enhancement = policy.get("enhancement") or {}
    with st.sidebar:
        st.header("Generation settings")
        st.write(f"Device: `{engine.describe_device()}`")
        st.caption(TUNING_RULE)
        steps = st.number_input(
            "Steps per paint", min_value=1, max_value=5000,
            value=int(baseline.get("steps") or PLACEHOLDER_STEPS), step=50,
            help="Placeholder until your baseline sets it. Passed to stylize and generate.",
        )
        size = st.select_slider("Image size", options=[128, 192, 256, 320, 384, 512],
                                value=int(baseline.get("size") or 256))
        trials = None
        if enhancement.get("uses_search"):
            trials = st.slider(
                "Search trials", min_value=1, max_value=50,
                value=int(enhancement.get("trials") or 4), step=1,
                help="Shown because your enhancement declares uses_search. Passed as trials= to generate.",
            )
        st.divider()
        manual = st.checkbox("Manual weights (one stylize paint)", value=False,
                             help="Explore weights by eye. Your shared baseline comes from these experiments.")
        content_weight = st.number_input(
            "Content weight", min_value=0.0, value=float(baseline.get("content_weight") or PLACEHOLDER_CONTENT_WEIGHT),
            format="%g", disabled=not manual, help="Placeholder start value, not a tuned value.",
        )
        style_weight = st.number_input(
            "Style weight", min_value=0.0, value=float(baseline.get("style_weight") or PLACEHOLDER_STYLE_WEIGHT),
            format="%g", disabled=not manual, help="Placeholder start value, not a tuned value.",
        )
        if manual and (content_weight == 0 and style_weight == 0):
            st.warning("Both weights are zero; the paint will not change.")
        st.divider()
        st.caption(PART3_RULE)
        feature = st.radio("Feature panel", list(FEATURES), format_func=lambda key: FEATURES[key])
    cfg = {
        "steps": int(steps),
        "size": int(size),
        "trials": int(trials) if trials else None,
        "manual": manual,
        "content_weight": float(content_weight),
        "style_weight": float(style_weight),
    }
    return cfg, feature


def _subject_tab(engine: ArtEngine, card: dict) -> None:
    st.subheader("Smart Subject Analyzer")
    st.caption("Required. Part 1. Wire this button to your saved classifier.")
    _model_line(card.get("subject", ""))
    photo = _choose_photo("Personal photo", "subject", engine)
    if photo is None:
        st.session_state.pop("subject_record", None)
        return
    _preview(photo["image"], photo["name"])
    if st.button("Analyze subject", type="primary"):
        st.session_state.pop("subject_record", None)
        with st.spinner("Analyzing..."):
            # engine.analyze_subject (required).
            result = _call(lambda: engine.analyze_subject(photo["image"]))
        if result is not None:
            st.session_state["subject_record"] = {"signature": photo["digest"], "result": result}
    record = _current("subject_record", photo["digest"])
    if record is not None:
        _show_subject(record["result"])


def _generate_tab(engine: ArtEngine, card: dict, cfg: dict) -> None:
    st.subheader("Generative Engine")
    st.caption(
        "Required. Part 2. The baseline is the setting you chose by visual inspection. "
        "Generate returns your classifier-guided enhancement of it."
    )
    _model_line(card.get("style", ""))
    photo_note = st.session_state.pop("gen_photo_note", None)
    if photo_note:
        st.success(f"Content photo from the gallery: {photo_note}. An uploaded file takes priority over it.")
    photo = _choose_photo("Content photo", "gen", engine)
    if photo is not None:
        _preview(photo["image"], photo["name"])
    files = [item["file"] for item in engine.styles]
    note = st.session_state.pop("gen_style_note", None)
    if note:
        st.success(f"Selected from the feature panel: {engine.style_by_file[note]['title']}")
    choice = st.selectbox(
        "Style painting", files, key="gen_style",
        format_func=lambda f: f"{engine.style_by_file[f]['title']} — {engine.style_by_file[f]['artist']}",
    )
    style_item = engine.style_by_file.get(choice)
    if style_item is not None:
        _preview(style_item["path"], style_item["title"])
    _generation_block(engine, "gen", photo, style_item, cfg)


def _feature_a(engine: ArtEngine) -> None:
    st.write("Encode a photo with your autoencoder, save it, and load it back.")
    photo = _choose_photo("Photo to store", "compact", engine)
    if photo is not None:
        _preview(photo["image"], f"Original · {photo['name']} · {photo['size_bytes']:,} bytes on disk")
        if st.button("Encode and save", type="primary"):
            st.session_state.pop("compact_record", None)
            # Feature A: the engine writes the file and returns the saved item.
            item = _call(lambda: engine.encode_image(photo["image"], _source_info(photo)))
            if item is not None:
                st.session_state["compact_record"] = {"signature": photo["digest"], "item": item}
        record = _current("compact_record", photo["digest"])
        if record is not None:
            item = record["item"]
            path = Path(str(item.get("path", "")))
            if path.is_file():
                stored = path.stat().st_size
                original = int(item.get("original_bytes") or photo["size_bytes"])
                st.write(
                    f"Saved `{path.name}`: **{stored:,} bytes** on disk vs **{original:,} bytes** "
                    f"for the original file ({stored / original:.1%})."
                )
            else:
                st.warning("The saved item has no file at its `path`, so its size cannot be measured.")
            st.caption(item.get("detail", ""))

    st.markdown("**Load from the gallery**")
    gallery = Path(engine.gallery_dir)
    saved = sorted(p for p in gallery.glob("*") if p.is_file() and not p.name.startswith(".")) if gallery.is_dir() else []
    if not saved:
        st.caption(f"No saved items in {gallery} yet.")
        return
    chosen = st.selectbox("Saved item", saved, format_func=lambda p: f"{p.name} · {p.stat().st_size:,} bytes")
    if st.button("Load and decode"):
        st.session_state.pop("compact_loaded", None)
        # Feature A: decode_image reads the saved file.
        restored = _call(lambda: engine.decode_image({"path": str(chosen)}))
        if restored is not None:
            buffer = io.BytesIO()
            restored.convert("RGB").save(buffer, format="PNG")
            st.session_state["compact_loaded"] = {
                "signature": str(chosen),
                "photo": _photo_from_bytes(buffer.getvalue(), f"reconstructed_{chosen.stem}.png", "gallery"),
            }
    record = _current("compact_loaded", str(chosen))
    if record is not None:
        _preview(record["photo"]["image"], f"Reconstructed from {chosen.name}")
        st.button("Use in the Generate tab", key="compact_use", on_click=_use_photo_in_generate,
                  args=(record["photo"],))


def _feature_b(engine: ArtEngine, cfg: dict) -> None:
    st.write("Describe a feeling. The engine ranks the paintings; you pick one and generate.")
    prompt = st.text_input("What should it feel like?", placeholder="a gloomy, dark landscape")
    if st.button("Find paintings", type="primary"):
        st.session_state.pop("curator", None)
        if not prompt.strip():
            st.warning("Type a description first.")
        else:
            # Feature B: match_style ranks; it does not paint.
            result = _call(lambda: engine.match_style(prompt.strip(), k=5))
            if result is not None:
                _store_ranking("curator", prompt.strip(), result)
    record = st.session_state.get("curator")
    if record is None:
        return
    if record["signature"] != prompt.strip():
        st.caption("The description changed. Press Find paintings again.")
        return
    result = record["result"]
    st.caption(f"{result.get('method', '')} · “{result.get('prompt', prompt)}”")
    style_item = _ranked_picker(engine, result.get("ranked") or [], "curator")
    st.markdown("**Generate with the selected painting**")
    photo = _choose_photo("Content photo", "curator_content", engine)
    if photo is not None:
        _preview(photo["image"], photo["name"])
    _generation_block(engine, "curator_gen", photo, style_item, cfg)


def _feature_c(engine: ArtEngine, cfg: dict) -> None:
    st.write("A short journal note picks a sentiment, which maps to a fixed painting. Then generate.")
    journal = st.text_area("How is your day going?", height=110, placeholder="A short note is enough.")
    if st.button("Read the mood", type="primary"):
        st.session_state.pop("vibe", None)
        if not journal.strip():
            st.warning("Write a short note first.")
        else:
            # Feature C: sentiment and the painting rule only.
            result = _call(lambda: engine.match_vibe(journal.strip()))
            if result is not None:
                st.session_state["vibe"] = {"signature": journal.strip(), "result": result}
    record = st.session_state.get("vibe")
    if record is None:
        return
    if record["signature"] != journal.strip():
        st.caption("The note changed. Press Read the mood again.")
        return
    result = record["result"]
    style_item = engine.style_by_file.get(result.get("style_file"))
    score = result.get("score")
    score_text = f" · {float(score):.2f}" if isinstance(score, (int, float)) else ""
    st.write(f"Sentiment **{result.get('sentiment', '')}**{score_text}")
    st.caption(result.get("rule", ""))
    if style_item is None:
        st.warning(f"`{result.get('style_file')}` is not in the gallery.")
        return
    _preview(style_item["path"], style_item["title"])
    photo = _choose_photo("Content photo", "vibe_content", engine)
    if photo is not None:
        _preview(photo["image"], photo["name"])
    _generation_block(engine, "vibe_gen", photo, style_item, cfg)


def _feature_d(engine: ArtEngine) -> None:
    st.write("Rank paintings for this photo. Ranking does not run style transfer.")
    photo = _choose_photo("Content photo", "advisor", engine)
    if photo is None:
        st.session_state.pop("advisor", None)
        return
    _preview(photo["image"], photo["name"])
    if st.button("Rank paintings", type="primary"):
        st.session_state.pop("advisor", None)
        # Feature D: advise_styles must not call stylize or generate.
        result = _call(lambda: engine.advise_styles(photo["image"], k=5))
        if result is not None:
            _store_ranking("advisor", photo["digest"], result)
    record = _current("advisor", photo["digest"])
    if record is None:
        return
    result = record["result"]
    subject = result.get("subject") or {}
    caption = result.get("method", "")
    if subject.get("label"):
        caption += f" · subject {subject['label']}"
    st.caption(caption)
    _ranked_picker(engine, result.get("ranked") or [], "advisor")
    st.caption("Use in the Generate tab, then open that tab to paint with your choice.")


def _feature_e(engine: ArtEngine, cfg: dict) -> None:
    st.write("Only after the proposal is approved. Describe the control, then call your method.")
    photo = _choose_photo("Content photo", "custom", engine)
    note = st.text_area("What should this feature do?", placeholder="Your approved idea, in one or two sentences.")
    if photo is None:
        return
    _preview(photo["image"], photo["name"])
    signature = _signature(photo["digest"], note.strip(), cfg["steps"], cfg["size"])
    if st.button("Run your feature", type="primary"):
        st.session_state.pop("custom", None)
        # Feature E.
        result = _call(lambda: engine.custom_feature(photo["image"], note.strip(),
                                                     steps=cfg["steps"], size=cfg["size"]))
        if result is not None:
            st.session_state["custom"] = {"signature": signature, "result": result}
    record = _current("custom", signature)
    if record is not None:
        st.write(record["result"].get("summary", ""))
        if record["result"].get("image") is not None:
            _preview(record["result"]["image"], "Your feature")


def _models_tab(engine: ArtEngine, card: dict) -> None:
    policy = engine.style_policy
    baseline = policy.get("baseline") or {}
    enhancement = policy.get("enhancement") or {}
    st.subheader("Which model is working")
    st.caption("Filled in from engine.model_card once your checkpoints exist.")
    st.markdown("**Subject analyzer — required (Part 1)**")
    st.write(card.get("subject", ""))
    st.markdown("**Style transfer — required (Part 2)**")
    st.write(card.get("style", ""))
    st.markdown("**Features — Part 3**")
    st.caption(PART3_RULE)
    features = card.get("features") or {}
    if features:
        for letter, sentence in features.items():
            st.write(f"{FEATURES.get(letter, letter)}: {sentence}")
    else:
        st.warning("No feature is connected yet. Part 3 needs at least one.")
    st.write(
        f"Policy status `{policy.get('status')}` · enhancement `{enhancement.get('name')}` · "
        f"uses search `{bool(enhancement.get('uses_search'))}` · "
        f"baseline content {baseline.get('content_weight')} · style {baseline.get('style_weight')}"
    )
    st.caption(
        f"{engine.describe_device()} · {len(_sample_paths(engine))} sample photos · "
        f"{len(engine.styles)} paintings"
    )


def main() -> None:
    st.set_page_config(page_title="AI Art Studio", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    engine = get_engine()
    card = engine.model_card()

    st.title("AI Art Studio")
    st.caption(
        "Required: Subject (Part 1), Generate (Part 2), and at least one feature (Part 3). "
        "Additional features are optional. This page does not train or run a model until you fill in engine.py."
    )
    cfg, feature = _sidebar(engine)
    tabs = st.tabs(["Subject", "Generate", "Feature", "Models"])
    with tabs[0]:
        _subject_tab(engine, card)
    with tabs[1]:
        _generate_tab(engine, card, cfg)
    with tabs[2]:
        st.subheader(FEATURES[feature])
        st.caption(PART3_RULE)
        _model_line((card.get("features") or {}).get(feature, ""))
        if feature == "A":
            _feature_a(engine)
        elif feature == "B":
            _feature_b(engine, cfg)
        elif feature == "C":
            _feature_c(engine, cfg)
        elif feature == "D":
            _feature_d(engine)
        else:
            _feature_e(engine, cfg)
    with tabs[3]:
        _models_tab(engine, card)


if __name__ == "__main__":
    main()
