# viz_infer_efficientformerv2.py
# 批量可视化推理（EfficientFormerV2 / timm）
# 用法示例：
# 1) 预训练：python viz_infer_efficientformerv2.py --model efficientformerv2_s1 --input_dir /path/images
# 2) 微调权重：python viz_infer_efficientformerv2.py --ckpt ./outputs-eformerV2/best.pt --input_dir /path/images

import argparse, os, csv
from pathlib import Path
from typing import List, Tuple
from PIL import Image, ImageOps, ImageDraw, ImageFont
from collections import defaultdict

import torch
import torch.nn as nn
from torchvision import transforms as T
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
import timm

# 支持的图片后缀
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# 顶部集中默认配置
DEFAULT_CFG = {
    # 二选一：
    # A) 指定 timm 的模型名使用预训练（ImageNet-1K）
    "model": "efficientformerv2_s0",       # s0/s1/s2/l
    # B) 指定你自己训练保存的 best.pt（包含 model.state_dict() 与 classes）

    "ckpt": "/data/MMMMMM/Finetune/EfficientFormer/output/outputs-eformerV2-s0-1013-003/checkpoint-epoch022-best.pt",

    "image_size": 224,

    "input_dir": "/data/MMMMMM/Data-processing/data/collov_user_image/android_vip_1012_extracted/input_classify",

    "out_dir": "./output/viz_preds_v2-s0-1013-003",
    "csv": "./output/viz_preds_v2-s0-1013-003/predictions.csv",

    "batch": 256,
    "topk": 5,
    "font": "",
    "max_side": 1280,                       # 可视化最长边
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# ------------------------
# 字体加载
# ------------------------
def try_load_font(font_path: str | None, size: int):
    candidates = []
    if font_path:
        candidates.append(font_path)
    candidates += [
        "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.otf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for fp in candidates:
        if fp and Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    from PIL import ImageFont as IF
    return IF.load_default()

# ------------------------
# 右侧信息面板
# ------------------------
def draw_panel(img_w, img_h, lines, font, pad=24, gap=10):
    panel_w = max(360, min(520, img_w // 2))
    panel = Image.new("RGB", (panel_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(panel)
    y = pad
    for text, fill in lines:
        draw.text((pad, y), text, font=font, fill=fill)
        y += int(font.size * 1.25) + gap
        if y > img_h - pad:
            break
    return panel

# ------------------------
# 变换（与 timm 预处理对齐）
# ------------------------
def build_transform(image_size: int):
    return T.Compose([
        T.Resize(int(image_size / 0.875), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])

# ------------------------
# 读图 + 预处理
# ------------------------
def load_images(paths: List[Path]) -> List[Image.Image]:
    imgs = []
    for p in paths:
        img = Image.open(p)
        img = ImageOps.exif_transpose(img).convert("RGB")
        imgs.append(img)
    return imgs

def resize_keep_max_side(img: Image.Image, max_side: int):
    w, h = img.size
    m = max(w, h)
    if m <= max_side:
        return img
    scale = max_side / m
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

# ------------------------
# 构建模型 & 类别名
# ------------------------
def build_model_and_labels(cfg) -> tuple[nn.Module, List[str]]:
    device = torch.device(cfg["device"])

    if cfg["ckpt"]:
        # B) 载入你的微调权重 best.pt
        ckpt = torch.load(cfg["ckpt"], map_location="cpu")
        classes = ckpt.get("classes", None)
        if classes is None:
            raise ValueError("微调 checkpoint 中未找到 'classes'。请在训练保存时将 classes 一并保存。")

        num_classes = len(classes)
        id2label = list(classes)
        model = timm.create_model(
            cfg["model"],
            pretrained=False,
            num_classes=num_classes,
        )
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval().to(device)
        return model, id2label

    else:
        # A) 使用 timm 预训练（ImageNet-1K）
        model = timm.create_model(
            cfg["model"],
            pretrained=True,
            num_classes=1000,
        )
        # 尝试取 ImageNet 类别名，失败则占位
        try:
            from torchvision.models import ResNet50_Weights
            id2label = ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
        except Exception:
            id2label = [f"CLASS_{i}" for i in range(1000)]
        model.eval().to(device)
        return model, id2label

# ------------------------
# 批量推理
# ------------------------
@torch.no_grad()
def infer_batch(model: nn.Module, tensors: torch.Tensor) -> torch.Tensor:
    # tensors: [B,3,H,W]
    logits = model(tensors)
    probs = torch.softmax(logits, dim=-1)
    return probs

# ------------------------
# 主程序
# ------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=DEFAULT_CFG["model"], help="timm 模型名（如 efficientformerv2_s1）")
    ap.add_argument("--ckpt", type=str, default=DEFAULT_CFG["ckpt"], help="微调权重 best.pt（含 model/classes）")
    ap.add_argument("--image_size", type=int, default=DEFAULT_CFG["image_size"], help="输入尺寸 300/450")
    ap.add_argument("--input_dir", type=str, default=DEFAULT_CFG["input_dir"], help="待推理图片目录（递归）")
    ap.add_argument("--out_dir", type=str, default=DEFAULT_CFG["out_dir"], help="可视化输出目录")
    ap.add_argument("--csv", type=str, default=DEFAULT_CFG["csv"], help="预测结果 CSV 输出路径")
    ap.add_argument("--batch", type=int, default=DEFAULT_CFG["batch"], help="批大小")
    ap.add_argument("--topk", type=int, default=DEFAULT_CFG["topk"], help="展示前 K 个类别")
    ap.add_argument("--font", type=str, default=DEFAULT_CFG["font"], help="可选：中文字体路径")
    ap.add_argument("--max_side", type=int, default=DEFAULT_CFG["max_side"], help="可视化时最长边")
    ap.add_argument("--device", type=str, default=DEFAULT_CFG["device"], help="cuda 或 cpu")
    args = ap.parse_args()

    cfg = DEFAULT_CFG.copy()
    cfg.update(vars(args))

    # 输入检查
    root = Path(cfg["input_dir"]).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"输入目录不存在：{root}")

    # 模型与类别名
    model, id2label = build_model_and_labels(cfg)
    device = torch.device(cfg["device"])

    # 收集图片
    files = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]
    files.sort()
    if not files:
        print("No images found.")
        return
    print(f"Found {len(files)} images.")

    # 输出初始化
    out_root = Path(cfg["out_dir"]).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = Path(cfg["csv"]).expanduser().resolve()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fcsv = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.writer(fcsv)

    header = ["filepath", "top1_label", "top1_prob"]
    for k in range(cfg["topk"]):
        header += [f"top{k+1}_label", f"top{k+1}_prob"]
    accuracy_enabled = any(len(p.relative_to(root).parts) > 1 for p in files)
    if accuracy_enabled:
        header += ["ground_truth", "is_correct"]
    writer.writerow(header)

    # 字体
    font_title = try_load_font(cfg["font"] or None, 28)
    font_item = try_load_font(cfg["font"] or None, 24)

    # 变换
    tfm = build_transform(cfg["image_size"])

    # 推理循环
    accuracy_total = 0
    accuracy_correct = 0
    per_label_total = defaultdict(int)
    per_label_correct = defaultdict(int)

    with torch.no_grad():
        for i in range(0, len(files), cfg["batch"]):
            batch_paths = files[i : i + cfg["batch"]]
            imgs = load_images(batch_paths)

            # 预处理 -> batch tensor
            tensors = torch.stack([tfm(im) for im in imgs], dim=0).to(device, non_blocking=True)

            probs = infer_batch(model, tensors)  # [B, C]
            topk = min(cfg["topk"], probs.shape[1])
            values, indices = torch.topk(probs, k=topk, dim=-1)

            # 保存可视化 & 记录 CSV
            for j, path in enumerate(batch_paths):
                orig = imgs[j]
                vis_img = resize_keep_max_side(orig, cfg["max_side"])

                # 文本行
                lines = []
                lines.append((str(path.name), (0, 0, 0)))
                lines.append(("", (0, 0, 0)))

                for k in range(topk):
                    cls_idx = int(indices[j, k].item())
                    prob = float(values[j, k].item())
                    label = id2label[cls_idx] if cls_idx < len(id2label) else f"CLASS_{cls_idx}"
                    color = (20, 140, 20) if k == 0 else (50, 50, 50)
                    lines.append((f"Top{k+1}: {label}  {prob:.3f}", color))

                panel = draw_panel(vis_img.width, vis_img.height, lines, font_item)
                merged = Image.new("RGB", (vis_img.width + panel.width, vis_img.height), (255, 255, 255))
                merged.paste(vis_img, (0, 0))
                merged.paste(panel, (vis_img.width, 0))

                # 输出路径（保持子目录层级），统一为 .jpg
                rel = path.relative_to(root)
                out_path = (out_root / rel).with_suffix(".jpg")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                merged.save(out_path, quality=90)

                # 控制台
                top1_idx = int(indices[j, 0].item())
                top1_prob = float(values[j, 0].item())
                top1_label = id2label[top1_idx] if top1_idx < len(id2label) else f"CLASS_{top1_idx}"
                print(f"{rel} -> {top1_label} ({top1_prob:.3f})")

                # CSV 行
                if accuracy_enabled:
                    parts = rel.parts
                    gt_label = parts[0] if len(parts) > 1 else ""
                    normalized_gt = gt_label.strip().lower()
                    normalized_pred = top1_label.strip().lower()
                    match = normalized_gt == normalized_pred and normalized_gt != ""
                    if normalized_gt:
                        accuracy_total += 1
                        per_label_total[normalized_gt] += 1
                        if match:
                            accuracy_correct += 1
                            per_label_correct[normalized_gt] += 1
                row = [str(rel), top1_label, f"{top1_prob:.6f}"]
                for k in range(topk):
                    cls_idx = int(indices[j, k].item())
                    lbl = id2label[cls_idx] if cls_idx < len(id2label) else f"CLASS_{cls_idx}"
                    prob = float(values[j, k].item())
                    row += [lbl, f"{prob:.6f}"]
                if accuracy_enabled:
                    row += [gt_label if len(rel.parts) > 1 else "", "1" if match else "0"]
                writer.writerow(row)

    fcsv.close()
    if accuracy_enabled and accuracy_total:
        accuracy = accuracy_correct / accuracy_total
        print(f"\nAccuracy summary: {accuracy_correct}/{accuracy_total} = {accuracy:.4f}")
        for label, total_count in sorted(per_label_total.items()):
            correct_count = per_label_correct.get(label, 0)
            rate = correct_count / total_count if total_count else 0.0
            print(f"  {label}: {correct_count}/{total_count} = {rate:.4f}")
    else:
        print("\n未检测到标注目录，跳过准确率统计")
    print(f"\nDone. Images saved to: {out_root}\nCSV: {csv_path}")
    return

if __name__ == "__main__":
    main()
