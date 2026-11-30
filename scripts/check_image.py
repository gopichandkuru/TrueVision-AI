import argparse
from pathlib import Path
from PIL import Image
import timm
import torch
from torchvision import transforms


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
        x = tfm(im.convert("RGB")).unsqueeze(0)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
        pred_idx = int(probs.argmax().item())

    print(f"Image:      {args.image}")
    print(f"Prediction: {idx_to_label[pred_idx]} (class={pred_idx})")
    print(f"Probs:      real={probs[label_map.get('real', 0)]:.4f}, ai_generated={probs[label_map.get('ai_generated', 1)]:.4f}")


if __name__ == "__main__":
    main()
