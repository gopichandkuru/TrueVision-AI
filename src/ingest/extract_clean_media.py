from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
import shutil
from typing import List
import zipfile

from PIL import Image, ImageStat

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _is_usable_image(im: Image.Image, min_side: int, is_rendered_page: bool = False) -> bool:
    w, h = im.size
    if w < 32 or h < 32:
        return False
    if not is_rendered_page:
        if max(w, h) < min_side or min(w, h) < max(48, min_side // 3):
            return False
    else:
        # Rendered PDF pages are usually full-page (e.g., ~1240x1754 at 150 DPI)
        if max(w, h) < max(128, min_side):
            return False
    aspect = max(w, h) / max(min(w, h), 1)
    if aspect > 6.0:
        return False
    stat = ImageStat.Stat(im.convert("RGB"))
    if max(stat.stddev) < 2.0:
        return False
    return True


def _save_pil(
    im: Image.Image,
    out_dir: Path,
    prefix: str,
    min_side: int,
    seen_hashes: set[str],
    saved: List[Path],
    is_rendered_page: bool = False,
) -> bool:
    rgb = im.convert("RGB")
    if not _is_usable_image(rgb, min_side=min_side, is_rendered_page=is_rendered_page):
        return False
    digest = hashlib.md5(rgb.resize((64, 64)).tobytes()).hexdigest()
    if digest in seen_hashes:
        return False
    seen_hashes.add(digest)
    safe_prefix = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in prefix)[:48]
    out_path = out_dir / f"{safe_prefix}_{digest[:10]}.jpg"
    rgb.save(out_path, format="JPEG", quality=92)
    saved.append(out_path)
    return True


def _extract_pdf(pdf_path: Path, out_dir: Path, min_side: int, seen_hashes: set[str], saved: List[Path]) -> None:
    embedded_count = 0
    errors: List[str] = []

    # 1. Try PyMuPDF (fitz) for embedded images
    try:
        import fitz

        doc = fitz.open(str(pdf_path))
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            for img_idx, img_info in enumerate(page.get_images(full=True)):
                xref = img_info[0]
                try:
                    base = doc.extract_image(xref)
                    img_bytes = base.get("image")
                    if not img_bytes:
                        continue
                    with Image.open(BytesIO(img_bytes)) as im:
                        if _save_pil(
                            im,
                            out_dir,
                            f"{pdf_path.stem}_p{page_idx + 1}_img{img_idx + 1}",
                            min_side=min_side,
                            seen_hashes=seen_hashes,
                            saved=saved,
                            is_rendered_page=False,
                        ):
                            embedded_count += 1
                except Exception as exc:
                    errors.append(f"fitz p{page_idx + 1}: {exc}")

        # 2. If no embedded images were saved, render PDF pages cleanly as images
        if embedded_count == 0:
            for page_idx in range(len(doc)):
                try:
                    page = doc[page_idx]
                    pix = page.get_pixmap(dpi=150)
                    with Image.open(BytesIO(pix.tobytes("png"))) as im:
                        _save_pil(
                            im,
                            out_dir,
                            f"{pdf_path.stem}_page_{page_idx + 1}",
                            min_side=min_side,
                            seen_hashes=seen_hashes,
                            saved=saved,
                            is_rendered_page=True,
                        )
                except Exception as exc:
                    errors.append(f"render p{page_idx + 1}: {exc}")

        doc.close()
        if saved:
            return
    except Exception as exc:
        errors.append(f"pymupdf: {exc}")

    # 3. Fallback to pypdf embedded images
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        for page_idx, page in enumerate(reader.pages):
            for img_idx, img_file in enumerate(getattr(page, "images", [])):
                try:
                    with Image.open(BytesIO(img_file.data)) as im:
                        _save_pil(
                            im,
                            out_dir,
                            f"{pdf_path.stem}_pypdf_p{page_idx + 1}_{img_idx + 1}",
                            min_side=min_side,
                            seen_hashes=seen_hashes,
                            saved=saved,
                            is_rendered_page=False,
                        )
                except Exception as exc:
                    errors.append(f"pypdf p{page_idx + 1}: {exc}")
    except Exception as exc:
        errors.append(f"pypdf: {exc}")

    if not saved and errors:
        raise RuntimeError(" ; ".join(errors[:3]))


def _extract_docx(docx_path: Path, out_dir: Path, min_side: int, seen_hashes: set[str], saved: List[Path]) -> None:
    with zipfile.ZipFile(docx_path, "r") as zf:
        for member in zf.namelist():
            if member.startswith("word/media/") and Path(member).suffix.lower() in IMAGE_EXTS:
                with Image.open(BytesIO(zf.read(member))) as im:
                    _save_pil(
                        im,
                        out_dir,
                        f"{docx_path.stem}_{Path(member).stem}",
                        min_side=min_side,
                        seen_hashes=seen_hashes,
                        saved=saved,
                        is_rendered_page=False,
                    )


def extract_from_file(file_path: str | Path, out_dir: str | Path, min_side: int = 128) -> List[Path]:
    src = Path(file_path)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    seen_hashes: set[str] = set()

    if not src.exists():
        raise FileNotFoundError(f"Uploaded file not found: {src}")

    ext = src.suffix.lower()
    if ext == ".pdf":
        _extract_pdf(src, dst, int(min_side), seen_hashes, saved)
    elif ext == ".docx":
        _extract_docx(src, dst, int(min_side), seen_hashes, saved)
    elif ext == ".zip":
        tmp_dir = dst / f"_unzip_{src.stem}_{hashlib.md5(src.name.encode()).hexdigest()[:6]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(src, "r") as zf:
                zf.extractall(tmp_dir)
            for child in sorted(tmp_dir.rglob("*")):
                if child.is_file() and not child.name.startswith("._") and child.suffix.lower() in ({".pdf", ".docx"} | IMAGE_EXTS):
                    saved.extend(extract_from_file(child, dst, min_side=min_side))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    elif ext in IMAGE_EXTS:
        with Image.open(src) as im:
            _save_pil(im, dst, src.stem, min_side=int(min_side), seen_hashes=seen_hashes, saved=saved, is_rendered_page=False)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    return saved
