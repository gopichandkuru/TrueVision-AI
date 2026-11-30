from pathlib import Path
import tempfile
import streamlit as st
from src.ingest.extract_clean_media import build_zip_bundle, extract_from_file

st.set_page_config(page_title="Document & Image Extractor", layout="wide")
st.title("Clean Media Extractor (No-Watermark Dataset Builder)")
st.caption("Upload PDF, DOCX, ZIP, or images -> extract watermark-free images -> save to dataset & download ZIP.")

target_class = st.selectbox(
    "Target Dataset Label (Canonical Mapping)",
    options=["real (0)", "ai_generated (1)"],
    index=0,
)
class_dir_name = "real" if target_class.startswith("real") else "ai_generated"
min_side = st.slider("Minimum Image Side (px) to Filter Thumbnails/Watermarks", 128, 512, 224, 32)

uploaded_files = st.file_uploader(
    "Upload Documents, Archives, or Images",
    type=["pdf", "docx", "zip", "jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)

out_dir = Path(f"data/extracted_clean/{class_dir_name}")

if uploaded_files and st.button("Extract Clean Images", type="primary"):
    total_saved = []
    total_skipped = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for uf in uploaded_files:
            tmp_path = Path(tmp_dir) / uf.name
            tmp_path.write_bytes(uf.getvalue())
            res = extract_from_file(tmp_path, out_dir=out_dir, min_side=min_side)
            total_saved.extend(res["saved"])
            total_skipped.extend(res["skipped"])

    st.success(f"Extracted {len(total_saved)} clean images into `{out_dir}` (skipped {len(total_skipped)}).")
    if total_skipped:
        with st.expander("Skipped / Filtered Items"):
            st.write(total_skipped)

existing_imgs = sorted(out_dir.glob("*.jpg")) if out_dir.exists() else []
if existing_imgs:
    st.subheader(f"Extracted Clean Images ({len(existing_imgs)})")
    cols = st.columns(4)
    for idx, img_p in enumerate(existing_imgs[:12]):
        cols[idx % 4].image(str(img_p), caption=img_p.name, use_container_width=True)

    zip_out = build_zip_bundle(out_dir, Path(f"exports/clean_{class_dir_name}_images.zip"))
    st.download_button(
        label=f"Download All Clean `{class_dir_name}` Images (.zip)",
        data=zip_out.read_bytes(),
        file_name=zip_out.name,
        mime="application/zip",
    )
