# TrueVision-AI

Computer vision classifier built to distinguish real photographs (`0`) from AI-generated images (`1`) using an **EfficientNet-B0** backbone (~5.29M parameters) and group-isolated datasets.

## Model & Label Specification
- **Backbone:** `EfficientNet-B0` (~5.29M parameters)
- **Production Default Checkpoint:** `efficientnet_b0_robust_v3` (also trained/exported `efficientnet_b0_robust_v4`)
- **Label Mapping:**
  - `0` -> `real`
  - `1` -> `ai_generated`
- **Datasets:** `realworld_v3` and `realworld_v4` balanced datasets with group-isolated split manifests and local split data registry support

## Artifacts & Exports
- **PyTorch Checkpoints:** `efficientnet_b0_robust_v3` (default production) and `efficientnet_b0_robust_v4`
- **Runtime Exports:** ONNX and TorchScript models under `exports/`
- **Hugging Face Hub:** [`gopichand55k/truevision-ai-efficientnet-b0`](https://huggingface.co/gopichand55k/truevision-ai-efficientnet-b0/tree/main)

## Repository Structure
- `app/` — Streamlit application (`app/streamlit_app.py`)
- `api/` — Inference API endpoints
- `configs/` — Training and ablation configs (e.g., EfficientNet-B0, ResNet-50 baseline)
- `data/` — Dataset manifests and registries
- `exports/` — ONNX, TorchScript, and exported model artifacts
- `runs/` — Training runs and checkpoints
- `src/` — Training, evaluation, dataset, and model modules
- `tests/` — Unit and evaluation test suite
- `benchmarks/` & `notebooks/` — Evaluation scripts and exploratory notebooks

## Quick Checks
```bash
pytest -q
streamlit run app/streamlit_app.py
