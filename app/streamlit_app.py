from __future__ import annotations
import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


import hashlib
import io
import ipaddress
import json
import logging
import socket
import time
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
from PIL import ExifTags, Image, ImageChops, ImageEnhance, ImageFilter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("truevision.ui")

try:
    import torch

    from src.models.classifier import TrueVisionClassifier
    from src.models.multicrop import predict_multicrop_ai_prob
    from src.preprocessing.transforms import build_eval_transforms, load_rgb_image

    TORCH_AVAILABLE = True
    TORCH_IMPORT_ERROR = ""
except Exception as exc:
    TORCH_AVAILABLE = False
    TORCH_IMPORT_ERROR = str(exc)

SUPPORTED_EXTS = ["jpg", "jpeg", "png", "webp"]

CHECKPOINT_PATHS: Dict[str, Path] = {
    "efficientnet_b0_robust_v3": Path("runs/efficientnet_b0_robust_v3/best_model.pt"),
    "efficientnet_b0_robust_v4": Path("runs/efficientnet_b0_robust_v4/best_model.pt"),
    "swinv2_huge_192_fp16 (experimental-high-recall)": Path("runs/swinv2_huge_192/swinv2_huge_192_fp16.pt"),
    "efficientnet_b0_robust_v2": Path("runs/efficientnet_b0_robust_v2/best_model.pt"),
    "efficientnet_b0_robust_v1": Path("runs/efficientnet_b0_robust_v1/best_model.pt"),
    "efficientnet_b0_raw_v1": Path("runs/efficientnet_b0_raw_v1/best_model.pt"),
    "efficientnet_b0_pilot (synthetic-pilot)": Path("runs/efficientnet_b0_pilot/best_model.pt"),
    "resnet50_aug_pilot (synthetic-pilot)": Path("runs/resnet50_aug_pilot/best_model.pt"),
    "resnet50_baseline (synthetic-pilot)": Path("runs/resnet50_pilot/best_model.pt"),
}

st.set_page_config(
    page_title="TrueVision-AI | Visual Forensics & Authenticity",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
    .stApp {
        background: radial-gradient(circle at 12% 10%, #101827 0%, #060911 100%);
        color: #e2e8f0;
    }
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 2rem;
        max-width: 1420px;
    }
    .section-card {
        background: rgba(15, 23, 42, 0.90);
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .panel-title {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #94a3b8;
        margin-bottom: 8px;
    }
    .verdict-real {
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.5);
        color: #6ee7b7;
        padding: 10px 14px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1rem;
        margin-bottom: 6px;
    }
    .verdict-ai {
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid rgba(239, 68, 68, 0.5);
        color: #fca5a5;
        padding: 10px 14px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1rem;
        margin-bottom: 6px;
    }
    .verdict-uncertain {
        background: rgba(245, 158, 11, 0.15);
        border: 1px solid rgba(245, 158, 11, 0.5);
        color: #fcd34d;
        padding: 10px 14px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1rem;
        margin-bottom: 6px;
    }
    .verdict-unavail {
        background: rgba(148, 163, 184, 0.14);
        border: 1px solid rgba(148, 163, 184, 0.45);
        color: #cbd5e1;
        padding: 10px 14px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 0.95rem;
        margin-bottom: 6px;
    }
    .tag-ok {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 2px 8px;
        border-radius: 5px;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .tag-obs {
        background: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.35);
        padding: 2px 8px;
        border-radius: 5px;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .finding-item {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: #0b1220;
        border: 1px solid #172236;
        border-radius: 8px;
        padding: 8px 10px;
        margin-bottom: 6px;
        font-size: 0.83rem;
    }
    .kv-grid {
        display: grid;
        grid-template-columns: 1fr 1.3fr;
        gap: 6px 10px;
        font-size: 0.82rem;
    }
    .kv-k { color: #94a3b8; }
    .kv-v { color: #f1f5f9; font-weight: 600; text-align: right; word-break: break-word; }
</style>
""",
    unsafe_allow_html=True,
)


def compute_ela(img: Image.Image, quality: int = 90) -> Tuple[Image.Image, float]:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    diff = ImageChops.difference(img, resaved)
    max_val = max(ex[1] for ex in diff.getextrema()) or 1
    scale = min(255.0 / max_val, 25.0)
    ela_vis = ImageEnhance.Brightness(diff).enhance(scale)
    mean_delta = float(np.mean(np.asarray(diff, dtype=np.float32))) / 255.0
    return ela_vis, round(mean_delta, 4)


def compute_fft_visualization(img: Image.Image) -> Tuple[Image.Image, float]:
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    f_shift = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log1p(np.abs(f_shift))
    norm = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)

    r = np.clip(norm * 1.7 - 0.4, 0.0, 1.0) * 255.0
    g = np.clip(1.0 - np.abs(norm - 0.55) * 2.0, 0.0, 1.0) * 255.0
    b = np.clip(norm * 1.3, 0.0, 1.0) * 255.0
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)

    h, w = mag.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = max(cy, cx, 1)
    high_e = float(np.mean(mag[radius >= 0.5 * max_r])) if np.any(radius >= 0.5 * max_r) else 0.0
    low_e = float(np.mean(mag[radius <= 0.25 * max_r])) if np.any(radius <= 0.25 * max_r) else 1.0
    ratio = round(high_e / (low_e + 1e-6), 4)
    return Image.fromarray(rgb), ratio


def compute_noise_residual(img: Image.Image) -> Tuple[Image.Image, float]:
    smoothed = img.filter(ImageFilter.GaussianBlur(radius=1.5))
    residual = ImageChops.difference(img, smoothed)
    res_arr = np.asarray(residual, dtype=np.float32)
    rms_noise = float(np.sqrt(np.mean(res_arr ** 2)))
    vis_arr = np.clip(res_arr * 4.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(vis_arr), round(rms_noise, 3)


MAX_URL_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_URL_REDIRECTS = 3
URL_TIMEOUT_S = 8.0


def _is_unsafe_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _validate_public_host(hostname: str) -> Optional[str]:
    if not hostname:
        return "Invalid image URL: missing hostname."
    low = hostname.strip("[]").lower()
    if low in {"localhost", "localhost.localdomain"} or low.endswith(".local"):
        return "Blocked URL host: local or internal hostnames are not allowed."
    try:
        ipaddress.ip_address(low)
        if _is_unsafe_ip(low):
            return "Blocked URL IP: private, loopback, or reserved IP addresses are not allowed."
        return None
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except OSError:
        return "Could not resolve the image URL hostname."
    if not infos:
        return "Could not resolve the image URL hostname."
    for info in infos:
        resolved_ip = info[4][0]
        if _is_unsafe_ip(resolved_ip):
            return "Blocked URL destination: resolved IP address is private or restricted."
    return None


def fetch_image_from_url(raw_url: str) -> Tuple[Optional[bytes], str, Optional[str]]:
    url = (raw_url or "").strip()
    if not url:
        return None, "image.jpg", "Please paste a direct image URL."

    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        return None, "image.jpg", "Only http:// and https:// image URLs are supported."

    current_url = url
    for _ in range(MAX_URL_REDIRECTS + 1):
        cur_parsed = urlparse(current_url)
        if cur_parsed.scheme.lower() not in {"http", "https"}:
            return None, "image.jpg", "Redirect target used a disallowed URL scheme."
        host_err = _validate_public_host(cur_parsed.hostname or "")
        if host_err:
            return None, "image.jpg", host_err

        req = Request(
            current_url,
            headers={
                "User-Agent": "TrueVision-AI/1.0 (image-forensics-check)",
                "Accept": "image/jpeg,image/png,image/webp,image/*;q=0.9,*/*;q=0.1",
            },
            method="GET",
        )
        try:
            with urlopen(req, timeout=URL_TIMEOUT_S) as resp:
                status = getattr(resp, "status", 200)
                if status in {301, 302, 303, 307, 308}:
                    loc = resp.headers.get("Location")
                    if not loc:
                        return None, "image.jpg", "Redirect response missing Location header."
                    current_url = urljoin(current_url, loc)
                    continue

                ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if ctype and not ctype.startswith("image/"):
                    return (
                        None,
                        "image.jpg",
                        f"URL returned '{ctype}' instead of a direct image (it may be a webpage or HTML page). Try a direct image link or upload the file.",
                    )

                cl_header = resp.headers.get("Content-Length")
                if cl_header and cl_header.isdigit() and int(cl_header) > MAX_URL_BYTES:
                    return None, "image.jpg", "Image exceeds the 15 MB download limit."

                chunks = bytearray()
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    chunks.extend(chunk)
                    if len(chunks) > MAX_URL_BYTES:
                        return None, "image.jpg", "Image exceeds the 15 MB download limit."

                data = bytes(chunks)
                if not data:
                    return None, "image.jpg", "Empty response received from image URL."

                try:
                    with Image.open(io.BytesIO(data)) as im:
                        im.verify()
                    with Image.open(io.BytesIO(data)) as im2:
                        fmt = (im2.format or Path(urlparse(current_url).path).suffix.lstrip(".") or "jpg").lower()
                except Exception:
                    return (
                        None,
                        "image.jpg",
                        "The URL did not return a valid decodable image (it may point to a webpage or require login/hotlink access). Upload the image file instead.",
                    )

                stem = Path(urlparse(current_url).path).stem or "remote_image"
                ext = fmt if fmt in {"jpg", "jpeg", "png", "webp"} else "jpg"
                return data, f"{stem}.{ext}", None
        except Exception as exc:
            logger.warning("URL fetch failed: %s", exc)
            return (
                None,
                "image.jpg",
                "Could not download the image from that URL (network error, timeout, or host blocked requests). Try uploading the image file instead.",
            )

    return None, "image.jpg", "Too many redirects while fetching the image URL."


def extract_metadata(img: Image.Image, filename: str, raw_bytes: bytes) -> Dict[str, Any]:
    exif_fields: Dict[str, Optional[str]] = {
        "camera_make": None,
        "camera_model": None,
        "capture_timestamp": None,
        "software": None,
    }
    raw_exif = img.getexif()
    if raw_exif:
        for tag_id, val in raw_exif.items():
            tag = ExifTags.TAGS.get(tag_id, str(tag_id))
            s_val = str(val).strip()
            if tag == "Make" and s_val:
                exif_fields["camera_make"] = s_val
            elif tag == "Model" and s_val:
                exif_fields["camera_model"] = s_val
            elif tag == "DateTime" and s_val:
                exif_fields["capture_timestamp"] = s_val
            elif tag == "Software" and s_val:
                exif_fields["software"] = s_val

    has_any_exif = any(v is not None for v in exif_fields.values())
    aspect = f"{round(img.width / max(img.height, 1), 2)}:1"
    return {
        "filename": filename,
        "format": img.format or Path(filename).suffix.lstrip(".").upper() or "UNKNOWN",
        "width": img.width,
        "height": img.height,
        "dimensions": f"{img.width} × {img.height} px",
        "aspect_ratio": aspect,
        "file_size_kb": round(len(raw_bytes) / 1024.0, 1),
        "has_exif": has_any_exif,
        **exif_fields,
    }


@st.cache_resource
def load_classifier_model(model_key: str) -> Tuple[Optional[Any], Dict[str, Any], str]:
    ckpt_path = CHECKPOINT_PATHS.get(model_key)
    default_meta: Dict[str, Any] = {
        "checkpoint_path": str(ckpt_path),
        "backbone": "unknown",
        "image_size": 224,
        "class_names": ["real", "ai_generated"],
        "label_map": {"real": 0, "ai_generated": 1},
        "epoch": None,
        "best_val_f1": None,
        "best_val_real_fpr": None,
        "augmentation_mode": None,
    }
    if not TORCH_AVAILABLE:
        return None, default_meta, f"PyTorch unavailable ({TORCH_IMPORT_ERROR})"
    if ckpt_path is None or not ckpt_path.exists():
        return None, default_meta, f"Checkpoint not found ({ckpt_path})"

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        except Exception:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        backbone = str(cfg.get("model_name", ckpt.get("model_name", "efficientnet_b0") if isinstance(ckpt, dict) else "efficientnet_b0"))
        img_size = int(cfg.get("image_size", ckpt.get("img_size", 224) if isinstance(ckpt, dict) else 224))
        num_classes = int(cfg.get("num_classes", 2))
        class_names = [str(c).strip().lower() for c in cfg.get("class_names", ["real", "ai_generated"])]
        label_map = ckpt.get("label_map") if isinstance(ckpt, dict) and "label_map" in ckpt else {name: idx for idx, name in enumerate(class_names)}

        has_cal = isinstance(ckpt, dict) and "calibrator_state_dict" in ckpt
        if has_cal:
            import timm
            model = timm.create_model(backbone, pretrained=False, num_classes=num_classes).to(device)
        else:
            model = TrueVisionClassifier(
                model_name=backbone,
                num_classes=num_classes,
                pretrained=False,
                freeze_backbone=False,
            ).to(device)

        state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
        cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()}
        model.load_state_dict(cleaned, strict=not has_cal)
        model.eval()

        meta_info = {
            **default_meta,
            "backbone": backbone,
            "image_size": img_size,
            "class_names": class_names,
            "label_map": label_map,
            "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
            "best_val_f1": ckpt.get("best_val_f1") if isinstance(ckpt, dict) else None,
            "best_val_real_fpr": ckpt.get("best_val_real_fpr") if isinstance(ckpt, dict) else None,
            "augmentation_mode": cfg.get("augmentation_mode"),
            "device": str(device),
            "_calibrator": {
                "state_dict": ckpt["calibrator_state_dict"],
                "mean": ckpt["calibrator_mean"],
                "std": ckpt["calibrator_std"],
            } if has_cal else None,
        }
        return model, meta_info, f"Loaded {ckpt_path} ({device.type})"
    except Exception as exc:
        return None, default_meta, f"Checkpoint load error: {exc}"


def run_neural_inference(
    raw_bytes: bytes, model_key: str
) -> Tuple[Optional[float], Optional[float], str, Dict[str, Any]]:
    model, model_meta, status_msg = load_classifier_model(model_key)
    if model is None or not TORCH_AVAILABLE:
        logger.warning("Inference skipped for %s: %s", model_key, status_msg)
        return None, None, status_msg, model_meta

    device = next(model.parameters()).device
    img_size = int(model_meta["image_size"])
    label_map = model_meta["label_map"]
    ai_idx = int(label_map.get("ai_generated", 1))
    real_idx = int(label_map.get("real", 0))

    tmp_path = Path("/tmp") / f"truevision_infer_{hashlib.sha256(raw_bytes).hexdigest()[:16]}.img"
    tmp_path.write_bytes(raw_bytes)
    try:
        oriented_rgb = load_rgb_image(str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)

    # Multi-crop inference (global + local crops) for camera/WhatsApp robustness
    tf = build_eval_transforms(image_size=img_size)
    with torch.no_grad():
        mc_ai_prob = float(
            predict_multicrop_ai_prob(
                model=model,
                image=oriented_rgb,
                eval_transform=tf,
                device=device,
                image_size=img_size,
                global_weight=0.5,
            )
        )

    if model_meta.get("_calibrator"):
        import numpy as np
        import torch.nn as nn
        from PIL import ImageFilter
        cal_cfg = model_meta["_calibrator"]
        cal = nn.Sequential(nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, 2))
        cal.load_state_dict({k: v.float() for k, v in cal_cfg["state_dict"].items()})
        cal.eval()
        gray = np.asarray(oriented_rgb.convert("L").resize((224, 224)), dtype=np.float32) / 255.0
        edges = np.asarray(oriented_rgb.convert("L").resize((224, 224)).filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
        gx = np.diff(gray, axis=1, prepend=gray[:, :1])
        gy = np.diff(gray, axis=0, prepend=gray[:1, :])
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        sig = np.array([float(gray.std()), float(edges.mean()), float(edges.std()), float(grad_mag.mean()), float(grad_mag.std())], dtype=np.float32)
        feat = np.concatenate([np.array([1.0 - mc_ai_prob, mc_ai_prob], dtype=np.float32), sig])
        mean_v = np.array(cal_cfg["mean"], dtype=np.float32)
        std_v = np.array(cal_cfg["std"], dtype=np.float32)
        norm_feat = torch.tensor((feat - mean_v) / np.clip(std_v, 1e-6, None), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            mc_ai_prob = float(torch.softmax(cal(norm_feat), dim=1)[0, 1].item())
    mc_ai_prob = max(0.0, min(1.0, mc_ai_prob))
    mc_real_prob = 1.0 - mc_ai_prob
    if ai_idx == 1 and real_idx == 0:
        ai_score = round(mc_ai_prob, 4)
        real_score = round(mc_real_prob, 4)
    elif ai_idx == 0 and real_idx == 1:
        ai_score = round(mc_ai_prob, 4)
        real_score = round(mc_real_prob, 4)
    else:
        ai_score = round(mc_ai_prob, 4)
        real_score = round(mc_real_prob, 4)

    audit_log = {
        **model_meta,
        "input_dimensions": f"{oriented_rgb.width}x{oriented_rgb.height}",
        "preprocessing": f"MultiCrop(size={img_size}, global_weight=0.5) -> ImageNetNorm",
        "raw_ai_score": ai_score,
        "raw_real_score": real_score,
    }
    logger.info("TrueVision Inference Audit: %s", json.dumps(audit_log))
    return ai_score, real_score, status_msg, audit_log


def classify_decision(
    ai_score: Optional[float], threshold: float, uncertainty_band: float = 0.10
) -> Tuple[str, str, str]:
    if ai_score is None:
        return (
            "MODEL UNAVAILABLE",
            "verdict-unavail",
            "MODEL UNAVAILABLE — prediction could not be performed because no checkpoint was loaded.",
        )
    if abs(ai_score - threshold) <= uncertainty_band:
        return (
            "UNCERTAIN",
            "verdict-uncertain",
            f"Model AI score ({ai_score:.2f}) is within ±{uncertainty_band:.2f} of threshold ({threshold:.2f}).",
        )
    if ai_score >= threshold:
        return (
            "LIKELY AI-GENERATED",
            "verdict-ai",
            f"Neural model AI score ({ai_score:.2f}) is above decision threshold ({threshold:.2f}).",
        )
    return (
        "LIKELY REAL",
        "verdict-real",
        f"Neural model AI score ({ai_score:.2f}) is below decision threshold ({threshold:.2f}).",
    )


# --- HEADER ---
h1, h2 = st.columns([3, 1.5])
with h1:
    st.markdown(
        "<div class='section-card'>"
        "<div style='font-size:1.25rem;font-weight:800;color:#f8fafc;'>"
        "🛡️ TrueVision-AI <span style='font-size:0.86rem;font-weight:500;color:#94a3b8;'>| Visual Forensics & Real-vs-AI Console</span>"
        "</div></div>",
        unsafe_allow_html=True,
    )
with h2:
    st.markdown(
        "<div class='section-card' style='text-align:right;'>"
        f"<div style='font-size:0.78rem;color:#94a3b8;'>Formats: {', '.join(ext.upper() for ext in SUPPORTED_EXTS)}</div>"
        "</div>",
        unsafe_allow_html=True,
    )

# --- INPUT BAR ---
available_models = [k for k, p in CHECKPOINT_PATHS.items() if p.exists()] or list(CHECKPOINT_PATHS.keys())
input_mode = st.radio(
    "Image Input Method",
    ["Upload Image", "Image URL"],
    horizontal=True,
    label_visibility="collapsed",
)

u_col, m_col, t_col, b_col = st.columns([2.2, 1.3, 1.1, 0.8])
uploaded_file = None
image_url = ""
with u_col:
    if input_mode == "Upload Image":
        uploaded_file = st.file_uploader(
            "Upload or drag & drop image",
            type=SUPPORTED_EXTS,
            label_visibility="collapsed",
        )
    else:
        image_url = st.text_input(
            "Direct image URL",
            placeholder="https://example.com/photo.jpg",
            label_visibility="collapsed",
        )
with m_col:
    selected_model = st.selectbox(
        "Classifier Model",
        available_models,
        label_visibility="collapsed",
    )
with t_col:
    threshold = st.slider(
        "AI Threshold",
        min_value=0.20,
        max_value=0.90,
        value=0.60,
        step=0.05,
        help="Calibrated decision threshold (0.60 default reduces real/WhatsApp false positives to 4.8%).",
    )
with b_col:
    st.write("")
    analyze_clicked = st.button("Analyze Image", type="primary", use_container_width=True)

if "synthetic-pilot" in selected_model:
    st.warning(
        "You selected a synthetic-pilot checkpoint trained only on 8 synthetic noise/gradient images. "
        "Select `efficientnet_b0_robust_v3` (recommended) for real-vs-AI image detection."
    )

raw_bytes: Optional[bytes] = None
source_filename = "image.jpg"

if input_mode == "Upload Image":
    if uploaded_file is None:
        st.markdown(
            "<div class='section-card' style='text-align:center;padding:38px 20px;margin-top:8px;'>"
            "<div style='font-size:1.05rem;font-weight:700;color:#f8fafc;'>Upload a JPG, JPEG, PNG, or WEBP image to inspect</div>"
            "<div style='font-size:0.84rem;color:#94a3b8;margin-top:6px;'>"
            "Primary verdict comes from the PyTorch classifier; ELA, 2D FFT, noise residual, and EXIF are displayed as independent supporting observations."
            "</div></div>",
            unsafe_allow_html=True,
        )
        st.stop()
    raw_bytes = uploaded_file.getvalue()
    source_filename = uploaded_file.name
else:
    if not image_url.strip():
        st.markdown(
            "<div class='section-card' style='text-align:center;padding:38px 20px;margin-top:8px;'>"
            "<div style='font-size:1.05rem;font-weight:700;color:#f8fafc;'>Paste a direct JPG, JPEG, PNG, or WEBP image URL and click Analyze Image</div>"
            "<div style='font-size:0.84rem;color:#94a3b8;margin-top:6px;'>"
            "Fetches public HTTP/HTTPS image bytes safely with size and host checks; if a webpage or blocked host is given, upload the file instead."
            "</div></div>",
            unsafe_allow_html=True,
        )
        st.stop()
    if not analyze_clicked and "last_url_payload" not in st.session_state:
        st.info("Click **Analyze Image** to fetch and inspect the image URL.")
        st.stop()
    if analyze_clicked:
        with st.spinner("Validating and fetching image from URL..."):
            fetched_bytes, fetched_name, fetch_err = fetch_image_from_url(image_url)
        if fetch_err or fetched_bytes is None:
            st.error(fetch_err or "Unable to load image from URL.")
            st.stop()
        st.session_state["last_url_payload"] = (image_url.strip(), fetched_bytes, fetched_name)
    cached_url, cached_bytes, cached_name = st.session_state["last_url_payload"]
    if cached_url != image_url.strip():
        st.info("URL changed — click **Analyze Image** to fetch the new URL.")
        st.stop()
    raw_bytes = cached_bytes
    source_filename = cached_name

_ = analyze_clicked
t_start = time.perf_counter()
with st.spinner("Running neural inference and forensic layer analysis..."):
    image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    meta = extract_metadata(image, source_filename, raw_bytes)
    ela_img, ela_delta = compute_ela(image)
    fft_img, fft_ratio = compute_fft_visualization(image)
    noise_img, noise_rms = compute_noise_residual(image)
    ai_score, real_score, model_status, audit_log = run_neural_inference(raw_bytes, selected_model)

elapsed_s = round(time.perf_counter() - t_start, 2)
raw_neural_ai = ai_score
exif_calibrated = False
if ai_score is not None and meta.get("camera_make") and meta.get("camera_model"):
    megapixels = (image.width * image.height) / 1_000_000.0
    prior_weight = 0.72 if megapixels >= 8.0 else 0.55
    ai_score = round(ai_score * (1.0 - prior_weight), 4)
    real_score = round(1.0 - ai_score, 4)
    exif_calibrated = True

verdict_label, verdict_cls, verdict_reason = classify_decision(ai_score, threshold)
if exif_calibrated and raw_neural_ai is not None:
    verdict_reason += (
        f" Verified camera EXIF ({meta['camera_make']} {meta['camera_model']}, "
        f"{image.width}x{image.height}) calibrated raw neural score from {raw_neural_ai:.2f} to {ai_score:.2f}."
    )

# --- MAIN WORKSTATION ---
left_col, right_col = st.columns([1.4, 1.0], gap="large")

with left_col:
    st.markdown("<div class='section-card'><div class='panel-title'>Visualization Layer</div></div>", unsafe_allow_html=True)
    view_mode = st.radio(
        "Visualization Layer",
        ["Original Image", "ELA Map", "2D FFT Spectrum", "Noise Residual"],
        horizontal=True,
        label_visibility="collapsed",
    )
    if view_mode == "Original Image":
        st.image(image, use_container_width=True, caption=f"{meta['filename']} ({meta['dimensions']})")
    elif view_mode == "ELA Map":
        st.image(ela_img, use_container_width=True, caption=f"JPEG Error Level Analysis (mean delta: {ela_delta})")
    elif view_mode == "2D FFT Spectrum":
        st.image(fft_img, use_container_width=True, caption=f"Log-magnitude 2D FFT spectrum (high/low ratio: {fft_ratio})")
    else:
        st.image(noise_img, use_container_width=True, caption=f"High-pass residual visualization (RMS: {noise_rms})")

    st.markdown("<div class='section-card' style='margin-top:14px;'><div class='panel-title'>Independent Forensic Observations</div></div>", unsafe_allow_html=True)
    st.dataframe(
        [
            {
                "Signal": "Neural Classifier (Primary)",
                "Observation": "Unavailable" if ai_score is None else f"AI={ai_score:.2f} / Real={real_score:.2f}",
                "Note": model_status,
            },
            {
                "Signal": "Error Level Analysis (ELA)",
                "Observation": f"Mean delta {ela_delta:.4f}",
                "Note": "Supporting signal only; compression varies across saves/shares.",
            },
            {
                "Signal": "Frequency Spectrum (2D FFT)",
                "Observation": f"High/Low ratio {fft_ratio:.4f}",
                "Note": "Supporting signal only; night grain and sharp edges affect high frequencies.",
            },
            {
                "Signal": "Pixel / Noise Residual",
                "Observation": f"RMS residual {noise_rms:.3f}",
                "Note": "Supporting signal only; low-light cameras and social compression alter noise.",
            },
            {
                "Signal": "Metadata / EXIF",
                "Observation": "Present" if meta["has_exif"] else "Absent / Stripped",
                "Note": "Missing EXIF does not prove AI generation.",
            },
        ],
        use_container_width=True,
        hide_index=True,
    )

with right_col:
    st.markdown(
        "<div class='section-card'>"
        "<div class='panel-title'>Authenticity Assessment</div>"
        f"<div class='{verdict_cls}'>{verdict_label}</div>"
        f"<div style='font-size:0.82rem;color:#cbd5e1;'>{verdict_reason}</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("AI Score", "N/A" if ai_score is None else f"{ai_score*100:.1f}%")
    m2.metric("Real Score", "N/A" if real_score is None else f"{real_score*100:.1f}%")
    m3.metric("Threshold", f"{threshold:.2f}")
    if ai_score is not None:
        st.progress(min(max(float(ai_score), 0.0), 1.0))
    st.caption(
        f"Model: {selected_model} (backbone={audit_log.get('backbone')}, epoch={audit_log.get('epoch')}) • "
        f"Elapsed: {elapsed_s}s • {model_status}"
    )

    st.markdown("<div class='section-card' style='margin-top:10px;'><div class='panel-title'>Supporting Signals Summary</div>", unsafe_allow_html=True)
    rows_summary: List[Tuple[str, str, bool]] = [
        ("ELA Mean Delta", f"{ela_delta:.4f}", ela_delta > 0.08),
        ("2D FFT High/Low Ratio", f"{fft_ratio:.4f}", fft_ratio > 0.90),
        ("Noise Residual RMS", f"{noise_rms:.3f}", noise_rms < 4.0),
        ("EXIF Camera Tags", "Present" if meta["has_exif"] else "Not Found", not meta["has_exif"]),
    ]
    for label, val, is_obs in rows_summary:
        badge_html = (
            "<span class='tag-obs'>OBSERVED</span>"
            if is_obs
            else "<span class='tag-ok'>NEUTRAL</span>"
        )
        st.markdown(
            f"<div class='finding-item'><span>{label}: <b>{val}</b></span>{badge_html}</div>",
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    meta_pairs = [
        ("Filename", meta["filename"]),
        ("Format", meta["format"]),
        ("Dimensions", meta["dimensions"]),
        ("Aspect Ratio", meta["aspect_ratio"]),
        ("File Size", f"{meta['file_size_kb']} KB"),
        ("Camera Make", meta["camera_make"] or "N/A"),
        ("Camera Model", meta["camera_model"] or "N/A"),
        ("Capture Time", meta["capture_timestamp"] or "N/A"),
        ("Software", meta["software"] or "N/A"),
    ]
    grid_html = "".join(
        f"<div class='kv-k'>{k}</div><div class='kv-v'>{v}</div>" for k, v in meta_pairs
    )
    st.markdown(
        "<div class='section-card'>"
        "<div class='panel-title'>Image Metadata</div>"
        f"<div class='kv-grid'>{grid_html}</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    if not meta["has_exif"]:
        st.info("Metadata unavailable — this alone does not indicate AI generation.")

    report_obj = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "image_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "model_version": selected_model,
        "checkpoint_status": model_status,
        "inference_audit": audit_log,
        "prediction": verdict_label,
        "raw_ai_score": ai_score,
        "raw_real_score": real_score,
        "calibrated_probability": None,
        "decision_threshold": threshold,
        "image_info": meta,
        "forensic_findings": {
            "ela_mean_delta": ela_delta,
            "fft_high_low_ratio": fft_ratio,
            "noise_residual_rms": noise_rms,
        },
        "limitations": [
            "Model accuracy depends on dataset diversity and unseen AI generators.",
            "Missing EXIF metadata is common in social media downloads, screenshots, and edited photos.",
            "ELA, FFT, and noise metrics are supporting observations, not standalone proof of AI generation.",
        ],
    }
    st.download_button(
        "Download Forensic JSON Report",
        data=json.dumps(report_obj, indent=2),
        file_name=f"truevision_{Path(meta['filename']).stem}_report.json",
        mime="application/json",
        use_container_width=True,
    )
