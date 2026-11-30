import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import timm
import torch
import torch.nn as nn
from torchvision import transforms


def _signal_vec(im: Image.Image) -> np.ndarray:
    gray = np.asarray(im.convert("L").resize((224, 224)), dtype=np.float32) / 255.0
    edges = np.asarray(im.convert("L").resize((224, 224)).filter(ImageFilter.FIND_EDGES), dtype=np.float32) / 255.0
    gx = np.diff(gray, axis=1, prepend=gray[:, :1])
    gy = np.diff(gray, axis=0, prepend=gray[:1, :])
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    return np.array([
        float(gray.std()),
        float(edges.mean()),
        float(edges.std()),
        float(grad_mag.mean()),
        float(grad_mag.std()),
    ], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify an image as real (0) or ai_generated (1).")
    parser.add_argument("--checkpoint", default="runs/swinv2_huge_192/swinv2_huge_192_fp32.pt")
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    ckpt = torch.load(Path(args.checkpoint), map_location="cpu", weights_only=False)
    model_name = ckpt.get("model_name", "efficientnet_b0")
    img_size = int(ckpt.get("img_size", 224))
    label_map = ckpt.get("label_map", {"real": 0, "ai_generated": 1})
    idx_to_label = {v: k for k, v in label_map.items()}

    model = timm.create_model(model_name, pretrained=False, num_classes=len(idx_to_label))
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()

    tfm = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    with Image.open(Path(args.image)) as im:
        rgb = im.convert("RGB")
        x1 = tfm(rgb).unsqueeze(0)
        x2 = tfm(rgb.transpose(Image.FLIP_LEFT_RIGHT)).unsqueeze(0)
        sig = _signal_vec(rgb)

    with torch.no_grad():
        p1 = torch.softmax(model(x1), dim=1)[0].numpy()
        p2 = torch.softmax(model(x2), dim=1)[0].numpy()
        base_probs = 0.5 * (p1 + p2)

        if "calibrator_state_dict" in ckpt:
            cal = nn.Sequential(
                nn.Linear(7, 16),
                nn.SiLU(),
                nn.Linear(16, 2),
            )
            cal.load_state_dict(ckpt["calibrator_state_dict"])
            cal.eval()
            feat = np.concatenate([base_probs, sig]).astype(np.float32)
            mean_v = np.array(ckpt["calibrator_mean"], dtype=np.float32)
            std_v = np.array(ckpt["calibrator_std"], dtype=np.float32)
            norm_feat = torch.tensor((feat - mean_v) / np.clip(std_v, 1e-6, None), dtype=torch.float32).unsqueeze(0)
            probs = torch.softmax(cal(norm_feat), dim=1)[0]
        else:
            probs = torch.tensor(base_probs)

        pred_idx = int(probs.argmax().item())

    real_idx = label_map.get("real", 0)
    ai_idx = label_map.get("ai_generated", 1)
    print(f"Image:      {args.image}")
    print(f"Prediction: {idx_to_label[pred_idx]} (class={pred_idx})")
    print(f"Probs:      real={probs[real_idx]:.4f}, ai_generated={probs[ai_idx]:.4f}")


if __name__ == "__main__":
    main()
