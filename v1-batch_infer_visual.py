import argparse, os, csv
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw, ImageFont
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# 顶部集中定义脚本默认配置，方便统一调整或二次复用
DEFAULT_CFG = {
    "ckpt": "/data/MMMMMM/EfficientFormer/output/outputs-efl2/checkpoint-480",  # 默认使用最新训练权重
    "input_dir": "/data/MMMMMM/EfficientFormer/dataset/【室内标准】测试包精选",  # 必填：待推理图片目录
    "out_dir": "./output/viz_preds_selected",
    "csv": "./output/viz_preds_selected/predictions.csv",
    "batch": 64,
    "topk": 5,
    "font": "",
    "max_side": 1280,
}

def load_images(paths):
    imgs = []
    for p in paths:
        img = Image.open(p)
        img = ImageOps.exif_transpose(img).convert("RGB")
        imgs.append(img)
    return imgs

def try_load_font(font_path: str | None, size: int):
    # 优先用户字体，其次常见中文字体，再退回 PIL 默认字体
    candidates = []
    if font_path:
        candidates.append(font_path)
    candidates += [
        "/usr/share/fonts/truetype/noto/NotoSansSC-Regular.otf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",     # macOS 部分机型
        "C:/Windows/Fonts/msyh.ttc",                   # Windows 微软雅黑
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

def draw_panel(img_w, img_h, lines, font, pad=24, gap=10):
    # 生成右侧信息面板（白底）
    panel_w = max(360, min(520, img_w // 2))  # 自适应宽度
    panel = Image.new("RGB", (panel_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(panel)

    y = pad
    for text, fill in lines:
        draw.text((pad, y), text, font=font, fill=fill)
        y += int(font.size * 1.25) + gap
        if y > img_h - pad:
            break
    return panel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=DEFAULT_CFG["ckpt"], help="模型权重目录（含config.json/model）")
    ap.add_argument("--input_dir", type=str, default=DEFAULT_CFG["input_dir"], help="待测图片目录（递归）")
    ap.add_argument("--out_dir", type=str, default=DEFAULT_CFG["out_dir"], help="可视化输出目录")
    ap.add_argument("--csv", type=str, default=DEFAULT_CFG["csv"], help="预测结果 CSV 输出路径")
    ap.add_argument("--batch", type=int, default=DEFAULT_CFG["batch"], help="单次推理批量大小")
    ap.add_argument("--topk", type=int, default=DEFAULT_CFG["topk"], help="展示前 K 个类别")
    ap.add_argument("--font", type=str, default=DEFAULT_CFG["font"], help="可选：字体路径（中文建议 NotoSansSC / 微软雅黑）")
    ap.add_argument("--max_side", type=int, default=DEFAULT_CFG["max_side"], help="可视化时最长边缩放到此尺寸以内，避免巨图")
    parsed = vars(ap.parse_args())

    cfg = DEFAULT_CFG.copy()
    cfg.update({k: v for k, v in parsed.items() if v is not None})

    if not cfg["ckpt"]:
        raise ValueError("请通过 --ckpt 指定模型权重目录")
    if not cfg["input_dir"]:
        raise ValueError("请通过 --input_dir 指定待推理图片目录")

    ckpt_path = Path(cfg["ckpt"]).expanduser().resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"权重目录不存在：{ckpt_path}")

    # 部分 checkpoint 目录不包含 preprocessor_config.json，此时回退到父目录
    processor_path = ckpt_path if (ckpt_path / "preprocessor_config.json").exists() else ckpt_path.parent
    if not (processor_path / "preprocessor_config.json").exists():
        raise FileNotFoundError(
            f"在 {ckpt_path} 及其父目录未找到 preprocessor_config.json，无法加载图像处理器"
        )

    model_path = ckpt_path
    if not (model_path / "config.json").exists():
        raise FileNotFoundError(f"在 {model_path} 未找到 config.json，请确认权重目录是否正确")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(processor_path)
    model = AutoModelForImageClassification.from_pretrained(model_path).to(device).eval()
    id2label = model.config.id2label

    # 收集图片
    root = Path(cfg["input_dir"])
    files = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]
    files.sort()
    if not files:
        print("No images found.")
        return
    print(f"Found {len(files)} images.")

    out_root = Path(cfg["out_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = Path(cfg["csv"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    writer = csv.writer(open(csv_path, "w", newline="", encoding="utf-8"))
    header = ["filepath", "top1_label", "top1_prob"]
    for k in range(cfg["topk"]):
        header += [f"top{k+1}_label", f"top{k+1}_prob"]
    writer.writerow(header)

    font_title = try_load_font(cfg["font"] or None, 28)
    font_item = try_load_font(cfg["font"] or None, 24)

    def resize_keep_max_side(img: Image.Image, max_side: int):
        w, h = img.size
        m = max(w, h)
        if m <= max_side:
            return img
        scale = max_side / m
        return img.resize((int(w*scale), int(h*scale)), Image.LANCZOS)

    with torch.no_grad():
        for i in range(0, len(files), cfg["batch"]):
            batch_paths = files[i : i + cfg["batch"]]
            imgs = load_images(batch_paths)

            # 推理
            enc = proc(imgs, return_tensors="pt").to(device)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)
            topk = min(cfg["topk"], probs.shape[1])
            values, indices = torch.topk(probs, k=topk, dim=-1)

            # 可视化保存 + CSV
            for j, path in enumerate(batch_paths):
                orig = imgs[j]
                vis_img = resize_keep_max_side(orig, cfg["max_side"])

                # 右侧文本行
                lines = []
                # 标题：文件名
                lines.append((str(path.name), (0, 0, 0)))
                lines.append(("", (0, 0, 0)))  # 空行

                # Top-K 显示
                for k in range(topk):
                    idx = indices[j, k].item()
                    prob = values[j, k].item()
                    label = id2label[idx]
                    color = (20, 140, 20) if k == 0 else (50, 50, 50)  # Top1 绿色加深
                    lines.append((f"Top{k+1}: {label}  {prob:.3f}", color))

                # 面板 & 拼接
                panel = draw_panel(vis_img.width, vis_img.height, lines, font_item)
                merged = Image.new("RGB", (vis_img.width + panel.width, vis_img.height), (255, 255, 255))
                merged.paste(vis_img, (0, 0))
                merged.paste(panel, (vis_img.width, 0))

                # 输出路径（保持子目录层级）
                rel = path.relative_to(root)
                out_path = out_root / rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                # 统一改后缀为 jpg，避免某些格式预览不便
                out_path = out_path.with_suffix(".jpg")
                merged.save(out_path, quality=90)

                # 控制台简要
                top1_idx = indices[j, 0].item()
                top1_prob = values[j, 0].item()
                top1_label = id2label[top1_idx]
                print(f"{rel} -> {top1_label} ({top1_prob:.3f})")

                # CSV
                row = [str(rel), top1_label, f"{top1_prob:.6f}"]
                for k in range(topk):
                    lbl = id2label[indices[j, k].item()]
                    prob = values[j, k].item()
                    row += [lbl, f"{prob:.6f}"]
                writer.writerow(row)

    print(f"\nDone. Images saved to: {out_root}\nCSV: {csv_path}")
    
if __name__ == "__main__":
    main()
