from io import BytesIO
from pathlib import Path
import zipfile
from PIL import Image
import streamlit as st

from src.ingest.extract_clean_media import extract_from_file

st.set_page_config(page_title="Media Extractor | TrueVision-AI", page_icon="🖼️", layout="wide")

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(circle at top right, rgba(34, 211, 238, 0.08), transparent 36%), #090D16;
      }
      .tv-header {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(19, 34, 56, 0.9));
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 18px;
      }
      .tv-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 4px 0;
      }
      .tv-sub {
        color: #94A3B8;
        font-size: 0.9rem;
        margin: 0;
      }
      .tv-meta {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 8px 10px;
        margin-top: 6px;
        font-size: 0.8rem;
        color: #E2E8F0;
      }
      .tv-tag {
        background: rgba(34, 211, 238, 0.14);
        color: #22D3EE;
        border: 1px solid rgba(34, 211, 238, 0.35);
        border-radius: 999px;
        padding: 2px 8px;
        font-size: 0.72rem;
        font-weight: 600;
        white-space: nowrap;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="tv-header">
      <div class="tv-title">Clean Media Extractor</div>
      <p class="tv-sub">Extract clean images from PDFs, DOCX, ZIP archives, or raw uploads with canonical labels (<code>real = 0</code>, <code>ai_generated = 1</code>).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

LABEL_MAP = {
    "real (0)": ("real", 0),
    "ai_generated (1)": ("ai_generated", 1),
}

c1, c2 = st.columns([1.2, 2.0])
with c1:
    label_choice = st.selectbox("Target Dataset Label (Canonical Mapping)", list(LABEL_MAP.keys()), index=0)
with c2:
    min_side = st.slider("Minimum Image Side (px)", min_value=128, max_value=512, value=192, step=16)

label_name, label_id = LABEL_MAP[label_choice]

uploaded_files = st.file_uploader(
    "Upload Documents, Archives, or Images",
    type=["pdf", "docx", "zip", "jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)

if "tv_extracted" not in st.session_state:
    st.session_state.tv_extracted = []

if st.button("Extract Clean Images", type="primary"):
    if not uploaded_files:
        st.warning("Upload a PDF, DOCX, ZIP, or image file first.")
    else:
        out_dir = Path("data/extracted_clean") / label_name
        out_dir.mkdir(parents=True, exist_ok=True)
        collected = []

        for up in uploaded_files:
            tmp_file = out_dir / f"_tmp_{up.name}"
            tmp_file.write_bytes(up.getbuffer())
            try:
                paths = extract_from_file(tmp_file, out_dir=out_dir, min_side=min_side)
                for p in paths:
                    p_obj = Path(p)
                    if p_obj.exists():
                        with Image.open(p_obj) as im:
                            w, h = im.size
                        collected.append(
                            {
                                "path": str(p_obj),
                                "name": p_obj.name,
                                "width": w,
                                "height": h,
                                "label_name": label_name,
                                "label_id": label_id,
                            }
                        )
            except Exception as exc:
                st.error(f"Error processing {up.name}: {exc}")
            finally:
                if tmp_file.exists():
                    tmp_file.unlink()

        deduped = []
        seen = set()
        for item in collected:
            if item["path"] not in seen:
                seen.add(item["path"])
                deduped.append(item)

        st.session_state.tv_extracted = deduped
        if not deduped:
            st.info("No images met the minimum size/quality filter for this upload. Try lowering 'Minimum Image Side (px)' to 128.")

items = st.session_state.tv_extracted

if items:
    m1, m2, m3 = st.columns(3)
    m1.metric("Clean Images", len(items))
    m2.metric("Label", f"{label_name} ({label_id})")
    m3.metric("Min Side Filter", f"{min_side} px")

    st.markdown(f"### Extracted Clean Images ({len(items)})")

    delete_index = None
    cols_count = 3
    for row_start in range(0, len(items), cols_count):
        row_items = items[row_start : row_start + cols_count]
        cols = st.columns(cols_count)
        for idx_in_row, item in enumerate(row_items):
            global_idx = row_start + idx_in_row
            with cols[idx_in_row]:
                p = Path(item["path"])
                if p.exists():
                    st.image(str(p), use_container_width=True)
                st.markdown(
                    f"""
                    <div class="tv-meta">
                      <span><strong>{item['name']}</strong> · {item['width']}×{item['height']}</span>
                      <span class="tv-tag">{item['label_name']} ({item['label_id']})</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("🗑️ Delete", key=f"delete_card_{global_idx}_{item['name']}", use_container_width=True):
                    delete_index = global_idx

    if delete_index is not None:
        removed = st.session_state.tv_extracted.pop(delete_index)
        rem_p = Path(removed["path"])
        if rem_p.exists():
            rem_p.unlink()
        st.rerun()

    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in st.session_state.tv_extracted:
            p = Path(item["path"])
            if p.exists():
                zf.write(p, arcname=f"{label_name}/{p.name}")
    zip_buffer.seek(0)

    st.download_button(
        label=f"⬇️ Download All Clean {label_name} Images (.zip)",
        data=zip_buffer,
        file_name=f"truevision_clean_{label_name}.zip",
        mime="application/zip",
    )
