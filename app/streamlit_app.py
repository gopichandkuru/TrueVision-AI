from __future__ import annotations

from pathlib import Path
import tempfile

import streamlit as st
import torch
import torch.nn.functional as F

from src.inference.predict import INDEX_TO_LABEL, load_model_from_checkpoint
from src.preprocessing.transforms import build_eval_transforms, load_rgb_image

st.set_page_config(
    page_title="TrueVision-AI Inspector",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def get_cached_model(ckpt_str: str, device_str: str):
    device = torch.device(device_str)
    model, ckpt, target_device = load_model_from_checkpoint(
        checkpoint_path=Path(ckpt_str),
        device=device,
        pretrained_backbone=False,
    )
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    image_size = int(cfg.get("image_size", 224))
    tfm = build_eval_transforms(image_size=image_size)
    return model, ckpt, target_device, tfm


def run_prediction_on_path(image_path: Path, ckpt_path: Path, threshold: float, use_cuda: bool) -> dict:
    device_str = "cuda" if (use_cuda and torch.cuda.is_available()) else "cpu"
    model, ckpt, target_device, tfm = get_cached_model(str(ckpt_path), device_str)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}

    rgb = load_rgb_image(str(image_path))
    tensor = tfm(rgb).unsqueeze(0).to(target_device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu()

    prob_real = float(probs[0].item())
    prob_ai = float(probs[1].item())
    pred_idx = 1 if prob_ai >= threshold else 0
    predicted_class = INDEX_TO_LABEL[pred_idx]
    confidence = prob_ai if pred_idx == 1 else prob_real

    return {
        "image_path": str(image_path),
        "predicted_class": predicted_class,
        "ai_probability": round(prob_ai, 6),
        "real_probability": round(prob_real, 6),
        "confidence": round(float(confidence), 6),
        "threshold": float(threshold),
        "model_name": str(cfg.get("model_name", model.model_name)),
        "checkpoint_epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "device": str(target_device),
    }


def main() -> None:
    st.title("TrueVision-AI — Real vs. AI-Generated Image Inspector")
    st.caption("Evaluate images against trained TrueVision-AI checkpoints with configurable decision thresholds.")

    discovered_ckpts = sorted(str(p) for p in Path("runs").rglob("best_model.pt")) if Path("runs").exists() else []

    with st.sidebar:
        st.header("Model & Inference Settings")
        if discovered_ckpts:
            selected_ckpt = st.selectbox("Checkpoint", options=discovered_ckpts)
        else:
            selected_ckpt = "runs/efficientnet_b0_pilot/best_model.pt"
        custom_ckpt = st.text_input("Or custom checkpoint path", value=selected_ckpt)
        ckpt_path = Path(custom_ckpt.strip())

        threshold = st.slider("AI Probability Threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.01)
        use_cuda = st.checkbox("Use CUDA if available", value=torch.cuda.is_available())

    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Input Image")
        uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])

        pilot_images = (
            sorted(str(p) for p in Path("data/pilot").rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
            if Path("data/pilot").exists()
            else []
        )
        sample_choice = st.selectbox(
            "Or pick a pilot sample",
            options=["(None)"] + pilot_images,
        )

        temp_file_path: Path | None = None
        display_path: Path | None = None

        if uploaded_file is not None:
            suffix = Path(uploaded_file.name).suffix or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getbuffer())
                temp_file_path = Path(tmp.name)
            display_path = temp_file_path
            st.image(str(display_path), caption=f"Uploaded: {uploaded_file.name}", use_container_width=True)
        elif sample_choice != "(None)":
            display_path = Path(sample_choice)
            st.image(str(display_path), caption=f"Pilot sample: {sample_choice}", use_container_width=True)

    with col_right:
        st.subheader("Prediction Result")
        if not ckpt_path.exists():
            st.warning(f"Checkpoint not found at `{ckpt_path}`. Train a model or enter a valid `.pt` path.")
        elif display_path is None:
            st.info("Upload an image or select a pilot sample on the left to run inference.")
        else:
            try:
                result = run_prediction_on_path(
                    image_path=display_path,
                    ckpt_path=ckpt_path,
                    threshold=threshold,
                    use_cuda=use_cuda,
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Prediction", result["predicted_class"])
                m2.metric("Confidence", f"{result['confidence']:.2%}")
                m3.metric("AI Prob", f"{result['ai_probability']:.2%}")

                st.progress(min(max(result["ai_probability"], 0.0), 1.0), text=f"AI-Generated Score: {result['ai_probability']:.4f}")
                st.json(result)
            except Exception as exc:
                st.error(f"Inference failed: {exc}")
            finally:
                if temp_file_path is not None and temp_file_path.exists():
                    temp_file_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
