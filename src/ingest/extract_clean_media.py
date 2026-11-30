import hashlib
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Tuple
import zipfile
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
WATERMARK_KEYWORDS = ("watermark", "shutterstock", "getty", "istock", "alamy", "dreamstime", "123rf", "depositphotos", "sample", "preview")


def is_clean_image(img: Image.Image, source_name: str, min_side: int = 224) -> Tuple[bool, str]:
    lower_name = source_name.lower()
    if any(k in lower_name for k in WATERMARK_KEYWORDS):
        return False, "watermark_filename"

    info_text = " ".join(f"{k}:{v}" for k, v in (img.info or {}).items()).lower()
    if any(k in info_text for k in WATERMARK_KEYWORDS):
        return False, "watermark_metadata"

    w, h = img.size
    if w < min_side or h < min_side:
        return False, f"too_small_{w}x{h}"

    aspect = max(w / max(h, 1), h / max(w, 1))
    if aspect > 3.5:
        return False, f"extreme_aspect_{aspect:.2f}"

    return True, "ok"


def save_clean_bytes(
    raw_bytes: bytes,
    source_name: str,
    out_dir: Path,
    seen_hashes: set,
    min_side: int = 224,
) -> Tuple[bool, str]:
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if digest in seen_hashes:
        return False, "duplicate"

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            ok, reason = is_clean_image(img, source_name, min_side=min_side)
            if not ok:
                return False, reason
            rgb = img.convert("RGB")
            out_path = out_dir / f"{digest[:16]}.jpg"
            rgb.save(out_path, format="JPEG", quality=95)
            seen_hashes.add(digest)
            return True, str(out_path)
    except Exception as exc:
        return False, f"decode_error:{exc}"


def extract_from_file(input_path: Path, out_dir: Path, min_side: int = 224) -> Dict[str, List[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes = {
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out_dir.glob("*.jpg")
    }
    report: Dict[str, List[str]] = {"saved": [], "skipped": []}
    suffix = input_path.suffix.lower()

    if suffix in IMAGE_EXTS:
        ok, info = save_clean_bytes(input_path.read_bytes(), input_path.name, out_dir, seen_hashes, min_side)
        (report["saved"] if ok else report["skipped"]).append(f"{input_path.name} -> {info}")

    elif suffix == ".zip":
        with zipfile.ZipFile(input_path, "r") as zf:
            for member in zf.namelist():
                if Path(member).suffix.lower() in IMAGE_EXTS and not member.endswith("/"):
                    ok, info = save_clean_bytes(zf.read(member), member, out_dir, seen_hashes, min_side)
                    (report["saved"] if ok else report["skipped"]).append(f"{member} -> {info}")

    elif suffix == ".docx":
        with zipfile.ZipFile(input_path, "r") as zf:
            for member in zf.namelist():
                if member.startswith("word/media/") and Path(member).suffix.lower() in IMAGE_EXTS:
                    ok, info = save_clean_bytes(zf.read(member), member, out_dir, seen_hashes, min_side)
                    (report["saved"] if ok else report["skipped"]).append(f"{member} -> {info}")

    elif suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(input_path))
        for page_idx, page in enumerate(reader.pages):
            for img_idx, img_obj in enumerate(getattr(page, "images", [])):
                name = f"{input_path.stem}_p{page_idx}_{img_idx}_{img_obj.name}"
                ok, info = save_clean_bytes(img_obj.data, name, out_dir, seen_hashes, min_side)
                (report["saved"] if ok else report["skipped"]).append(f"{name} -> {info}")

    else:
        report["skipped"].append(f"{input_path.name} -> unsupported_format")

    return report


def build_zip_bundle(source_dir: Path, zip_path: Path) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for img_file in sorted(source_dir.glob("*.jpg")):
            zf.write(img_file, arcname=img_file.name)
    return zip_path
