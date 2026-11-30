from io import BytesIO
from pathlib import Path
import traceback
import zipfile

from PIL import Image
import streamlit as st

from src.ingest.extract_clean_media import extract_from_file

st.set_page_config(page_title="Media Extractor | TrueVision-AI", page_icon="🖼️", layout="wide")

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(circle at top right, rgba(56, 189, 248, 0.09), transparent 38%), #090D16;
      }
      .tv-banner {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(20, 35, 58, 0.92));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 16px;
      }
      .tv-heading {
        font-size: 1.5rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 4px 0;
      }
      .tv-caption {
        color: #94A3B8;
        font-size: 0.9rem;
        margin: 0;
      }
      .tv-card-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 8px;
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px;
        padding: 8px 10px;
        margin: 6px 0;
        font-size: 0.8rem;
        color: #E2E8F0;
      }
      .tv-pill {
        background: rgba(56, 189, 248, 0.14);
        color: #38BDF8;
        border: 1px solid rgba(56, 189, 248, 0.35);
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
    <div class="tv-banner">
      <div class="tv-heading">Clean Media Extractor</div>
      <p class="tv-caption">Extract images from PDFs (embedded images + clean page render fallback), DOCX, ZIP archives, or direct image uploads with canonical labels (<code>real = 0</code>, <code>ai_generated = 1</code>).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

LABEL_CHOICES = {
    "real (0)": ("real", 0),
    "ai_generated (1)": ("ai_generated", 1),
}

col_a, col_b = st.columns([1.2, 2.0])
with col_a:
    selected_label = st.selectbox("Target Dataset Label (Canonical Mapping)", list(LABEL_CHOICES.keys()), index=0)
with col_b:
    min_side = st.slider("Minimum Image Side (px)", min_value=64, max_value=512, value=128, step=16)

label_name, label_id = LABEL_CHOICES[selected_label]

uploaded_files = st.file_uploader(
    "Upload PDF, DOCX, ZIP, or Images",
    type=["pdf", "docx", "zip", "jpg", "jpeg", "png", "webp", "bmp"],
    accept_multiple_files=True,
)

if "media_gallery" not in st.session_state:
    st.session_state.media_gallery = []

if st.button("Extract Clean Images", type="primary"):
    if not uploaded_files:
        st.warning("Please upload at least one PDF, DOCX, ZIP, or image file first.")
    else:
        save_dir = Path("data/extracted_clean") / label_name
        save_dir.mkdir(parents=True, exist_ok=True)
        new_items = []

        for up in uploaded_files:
            tmp_path = save_dir / f"_upload_{up.name}"
            tmp_path.write_bytes(up.getbuffer())
            try:
                paths = extract_from_file(tmp_path, out_dir=save_dir, min_side=min_side)
                for p in paths:
                    p_obj = Path(p)
                    if p_obj.exists():
                        with Image.open(p_obj) as im:
                            w, h = im.size
                        new_items.append(
                            {
                                "path": str(p_obj),
                                "name": p_obj.name,
                                "source_file": up.name,
                                "width": w,
                                "height": h,
                                "label_name": label_name,
                                "label_id": label_id,
                            }
                        )
            except Exception as exc:
                st.error(f"Failed on '{up.name}': {exc}")
                with st.expander(f"Error details for {up.name}"):
                    st.code(traceback.format_exc())
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

        # Merge with existing gallery without duplicate paths
        existing_paths = {x["path"] for x in st.session_state.media_gallery}
        for item in new_items:
            if item["path"] not in existing_paths:
                st.session_state.media_gallery.append(item)
                existing_paths.add(item["path"])

        if not st.session_state.media_gallery:
            st.warning("No images extracted. Check that the file is not empty/corrupted or lower 'Minimum Image Side (px)' to 64.")

gallery = st.session_state.media_gallery

if gallery:
    st.divider()
    top_col1, top_col2, top_col3, top_col4 = st.columns([1, 1, 1, 1])
    top_col1.metric("Extracted Images", len(gallery))
    top_col2.metric("Canonical Label", f"{label_name} ({label_id})")
    top_col3.metric("Min Side Filter", f"{min_side} px")
    with top_col4:
        st.write("")
        if st.button("🧹 Clear All", use_container_width=True):
            for it in st.session_state.media_gallery:
                fp = Path(it["path"])
                if fp.exists():
                    fp.unlink()
            st.session_state.media_gallery = []
            st.rerun()

    delete_idx = None
    cols_per_row = 3

    for start in range(0, len(gallery), cols_per_row):
        row_items = gallery[start : start + cols_per_row]
        cols = st.columns(cols_per_row)
        for offset, item in enumerate(row_items):
            idx = start + offset
            with cols[offset]:
                img_path = Path(item["path"])
                if img_path.exists():
                    st.image(str(img_path), use_container_width=True)
                else:
                    st.warning(f"Missing file on disk: {item['name']}")

                st.markdown(
                    f"""
                    <div class="tv-card-bar">
                      <span title="{item['name']}"><strong>{item['name']}</strong> · {item['width']}×{item['height']}</span>
                      <span class="tv-pill">{item['label_name']} ({item['label_id']})</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if st.button("🗑️ Delete Image", key=f"del_{idx}_{item['name']}", use_container_width=True):
                    delete_idx = idx

    if delete_idx is not None:
        removed = st.session_state.media_gallery.pop(delete_idx)
        rem_file = Path(removed["path"])
        if rem_file.exists():
            rem_file.unlink()
        st.rerun()

    zip_buf = BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in st.session_state.media_gallery:
            p = Path(item["path"])
            if p.exists():
                zf.write(p, arcname=f"{item['label_name']}/{p.name}")
    zip_buf.seek(0)

    st.download_button(
        label=f"⬇️ Download All Extracted Images (.zip)",
        data=zip_buf,
        file_name=f"truevision_clean_media_{label_name}.zip",
        mime="application/zip",
        type="primary",
    )
