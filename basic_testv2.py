# infer_efficientformerv2.py
import os
from typing import List, Tuple
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms as T
import timm
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

CFG = {
    "model_name": "efficientformerv2_l",  # s0/s1/s2/l
    "image_size": 224,                     # 300 或 450
    "topk": 5,
    "image_path": "dataset/cat.png",

    # B1: 预训练（ImageNet-1K）
    "use_finetuned": False,

    # B2: 你自己微调后的 checkpoint（train_from_config_v2.py 保存的 best.pt）
    "finetuned_ckpt": "./output/outputs-eformerV2-l/best.pt",
}

def build_transform(image_size: int):
    return T.Compose([
        T.Resize(int(image_size / 0.875), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])

@torch.no_grad()
def predict(
    model: nn.Module,
    img: Image.Image,
    tfm: T.Compose,
    id2label: List[str],
    device: torch.device,
    topk: int = 5
) -> List[Tuple[str, float]]:
    model.eval().to(device)
    x = tfm(img).unsqueeze(0).to(device)  # [1,3,H,W]
    logits = model(x)                     # [1,C]
    probs = torch.softmax(logits, dim=-1)[0]
    k = min(topk, probs.numel())
    values, indices = torch.topk(probs, k=k)
    return [(id2label[int(i)], float(v)) for v, i in zip(values.tolist(), indices.tolist())]

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) 构建模型
    if CFG["use_finetuned"]:
        # —— B2: 载入你自己微调的 best.pt —— #
        ckpt = torch.load(CFG["finetuned_ckpt"], map_location="cpu")
        classes = ckpt.get("classes", None)
        if classes is None:
            raise ValueError("checkpoint 中未找到 'classes'，请在训练保存时一并保存。")

        num_classes = len(classes)
        id2label = classes  # list[str]，顺序即类别 id
        model = timm.create_model(
            CFG["model_name"],
            pretrained=False,             # 自己的权重，不用 ImageNet 预训练头
            num_classes=num_classes,
        )
        model.load_state_dict(ckpt["model"], strict=True)

    else:
        # —— B1: 直接用 timm 的 ImageNet-1K 预训练权重 —— #
        model = timm.create_model(
            CFG["model_name"],
            pretrained=True,              # 加载官方预训练
            num_classes=1000
        )
        # ImageNet-1K 类别名（timm 内置的 imagenet 类别文本不统一，这里用一个简单占位）
        try:
            from torchvision.models import ResNet50_Weights
            id2label = ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
        except Exception:
            id2label = [f"CLASS_{i}" for i in range(1000)]

    # 2) 图像与变换
    img = Image.open(CFG["image_path"])
    img = ImageOps.exif_transpose(img).convert("RGB")
    tfm = build_transform(CFG["image_size"])

    # 3) 预测
    results = predict(model, img, tfm, id2label, device, CFG["topk"])

    for name, p in results:
        print(f"{name}: {p:.4f}")

if __name__ == "__main__":
    main()
