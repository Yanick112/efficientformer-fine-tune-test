# basic_test_simple.py - 使用本地 cat.png 测试 EfficientFormerV2 推理

import torch
from PIL import Image, ImageOps
import timm

IMAGE_PATH = "dataset/cat.png"
MODEL_NAME = "efficientformerv2_s0.snap_dist_in1k"
TOPK = 5


def main() -> None:
    img = Image.open(IMAGE_PATH)
    img = ImageOps.exif_transpose(img).convert("RGB")

    model = timm.create_model(MODEL_NAME, pretrained=True)
    model.eval()

    data_config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_config, is_training=False)

    with torch.no_grad():
        inputs = transform(img).unsqueeze(0)
        logits = model(inputs)
        probs, indices = torch.topk(torch.softmax(logits, dim=1) * 100, k=TOPK)

    for rank, (p, idx) in enumerate(zip(probs.squeeze().tolist(), indices.squeeze().tolist()), start=1):
        print(f"Top{rank}: class_id={idx} prob={p:.2f}%")


if __name__ == "__main__":
    main()
