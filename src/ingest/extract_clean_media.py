from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List
import zipfile
import xml.etree.ElementTree as ET

from PIL import Image, ImageStat

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _is_clean_image(im: Image.Image, min_side: int) -> bool:
    w, h = im.size
    if max(w, h) < min_side or min(w, h) < max(64, min_side // 2):
        return False
    aspect = max(w, h) / max(min(w, h), 1)
    if aspect > 4.5:
        return False
    stat = ImageStat.Stat(im.convert("RGB"))
    # Filter near-solid/blank or pure flat watermarks
    if max(stat.stddev) < 6.0:
        return False
    return True


def _save_clean_pil(im: Image.Image, out_dir: Path, prefix: str, min_side: int, seen_hashes: set[str], saved: List[Path]) -> None:
    rgb = im.convert("RGB")
    if not _is_clean_image(rgb, min_side):
        return
    digest = hashlib.md5(rgb.resize((64, 64)).tobytes()).hexdigest()
    if digest in seen_hashes:
        return
    seen_hashes.add(digest)
    out_name = f"{prefix}_{digest[:10]}.jpg"
    out_path = out_dir / out_name
    rgb.save(out_path, format="JPEG", quality=95)
    saved.append(out_path)


def _extract_from_pdf(pdf_path: Path, out_dir: Path, min_side: int, seen_hashes: set[str], saved: List[Path]) -> None:
    extracted_any = False

    try:
        import fitz  # PyMuPDF

        doc = fitz.open(str(pdf_path))
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            for img_idx, img_info in enumerate(page.get_images(full=True)):
                xref = img_info[0]
                base = doc.extract_image(xref)
                img_bytes = base.get("image")
                if not img_bytes:
                    continue
                from io import BytesIO

                try:
                    with Image.open(BytesIO(img_bytes)) as im:
                        before = len(saved)
                        _save_clean_pil(im, out_dir, f"{pdf_path.stem}_p{page_idx+1}_{img_idx+1}", min_side, seen_hashes, saved)
                        if len(saved) > before:
                            extracted_any = True
                except Exception:
                    continue

        # Fallback: if PDF has diagrams/pages without standalone image XObjects, render pages cleanly
        if not extracted_any:
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                pix = page.get_pixmap(dpi=150)
                from io import BytesIO

                with Image.open(BytesIO(pix.tobytes("png"))) as im:
                    _save_clean_pil(im, out_dir, f"{pdf_path.stem}_page{page_idx+1}", min_side, seen_hashes, saved)
        doc.close()
        return
    except Exception:
        pass

    try:
        from pypdf import PdfReader
        from io import BytesIO

        reader = PdfReader(str(pdf_path))
        for page_idx, page in enumerate(reader.pages):
            for img_idx, img_file in enumerate(getattr(page, "images", [])):
                try:
                    with Image.open(BytesIO(img_file.data)) as im:
                        _save_clean_pil(im, out_dir, f"{pdf_path.stem}_p{page_idx+1}_{img_idx+1}", min_side, seen_hashes, saved)
                except Exception:
                    continue
    except Exception:
        pass


def _extract_from_docx(docx_path: Path, out_dir: Path, min_side: int, seen_hashes: set[str], saved: List[Path]) -> None:
    try:
        with zipfile.ZipFile(docx_path, "r") as zf:
            for member in zf.namelist():
                if member.startswith("word/media/") and Path(member).suffix.lower() in IMAGE_EXTS:
                    from io import BytesIO

                    with Image.open(BytesIO(zf.read(member))) as im:
                        _save_clean_pil(im, out_dir, f"{docx_path.stem}_{Path(member).stem}", min_side, seen_hashes, saved)
    except Exception:
        pass


def extract_from_file(file_path: str | Path, out_dir: str | Path, min_side: int = 224) -> List[Path]:
    src = Path(file_path)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    seen_hashes: set[str] = set()

    if not src.exists():
        return saved

    ext = src.suffix.lower()
    if ext == ".pdf":
        _extract_from_pdf(src, dst, int(min_side), seen_hashes, saved)
    elif ext == ".docx":
        _extract_from_docx(src, dst, int(min_side), seen_hashes, saved)
    elif ext == ".zip":
        tmp_extract = dst / f"_zip_{src.stem}"
        tmp_extract.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(src, "r") as zf:
                zf.extractall(tmp_extract)
            for child in sorted(tmp_extract.rglob("*")):
                if child.is_file() and not child.name.startswith("._"):
                    saved.extend(extract_from_file(child, dst, min_side=min_side))
        finally:
            import shutil

            shutil.rmtree(tmp_extract, ignore_errors=True)
    elif ext in IMAGE_EXTS:
        with Image.open(src) as im:
            _save_clean_pil(im, dst, src.stem, int(min_side), seen_hashes, saved)

    return saved
