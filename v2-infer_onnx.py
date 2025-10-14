# v2-infer_onnx.py - 使用 ONNX 模型进行推理

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms as T
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

DEFAULT_CONFIG = {
    "onnx_model": "/data/MMMMMM/Finetune/EfficientFormer/output/mobile_models/checkpoint-epoch022-best.onnx",
    "metadata": "/data/MMMMMM/Finetune/EfficientFormer/output/mobile_models/checkpoint-epoch022-best_metadata.json",
    "image": "dataset/cat.png",
    "topk": 5,
}


def load_metadata(metadata_path: str) -> dict:
    """加载模型元数据"""
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def preprocess_image(image_path: str, image_size: int) -> np.ndarray:
    """预处理图像"""
    img = Image.open(image_path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    
    transform = T.Compose([
        T.Resize(int(image_size / 0.875), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])
    
    tensor = transform(img)
    return tensor.unsqueeze(0).numpy()


def infer_onnx(model_path: str, input_data: np.ndarray) -> np.ndarray:
    """使用 ONNX Runtime 推理"""
    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError("请安装 onnxruntime: pip install onnxruntime 或 pip install onnxruntime-gpu")
    
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    
    outputs = session.run([output_name], {input_name: input_data})
    return outputs[0]


def softmax(x: np.ndarray) -> np.ndarray:
    """计算 softmax"""
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description="使用 ONNX 模型进行推理")
    parser.add_argument("--onnx_model", type=str, default=DEFAULT_CONFIG["onnx_model"],
                        help="ONNX 模型路径")
    parser.add_argument("--metadata", type=str, default=DEFAULT_CONFIG["metadata"],
                        help="模型元数据 JSON 路径")
    parser.add_argument("--image", type=str, default=DEFAULT_CONFIG["image"],
                        help="输入图像路径")
    parser.add_argument("--topk", type=int, default=DEFAULT_CONFIG["topk"],
                        help="显示前 K 个预测结果")
    
    args = parser.parse_args()
    
    model_path = Path(args.onnx_model)
    metadata_path = Path(args.metadata)
    
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX 模型不存在: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"元数据文件不存在: {metadata_path}")
    
    # 加载元数据
    metadata = load_metadata(str(metadata_path))
    classes = metadata["classes"]
    image_size = metadata["image_size"]
    
    print(f"模型信息:")
    print(f"  模型名称: {metadata['model_name']}")
    print(f"  类别数量: {metadata['num_classes']}")
    print(f"  输入尺寸: {image_size}x{image_size}")
    print(f"  最佳准确率: {metadata.get('best_acc1', 0):.4f}")
    print()
    
    # 预处理图像
    print(f"处理图像: {args.image}")
    input_data = preprocess_image(args.image, image_size)
    
    # 推理
    print(f"使用 ONNX 模型推理...")
    logits = infer_onnx(str(model_path), input_data)
    probs = softmax(logits)[0]
    
    # 获取 Top-K
    topk_indices = np.argsort(probs)[::-1][:args.topk]
    
    print(f"\n预测结果 (Top-{args.topk}):")
    print("-" * 50)
    for i, idx in enumerate(topk_indices, 1):
        prob = probs[idx]
        label = classes[idx] if idx < len(classes) else f"CLASS_{idx}"
        print(f"  {i}. {label:25s} {prob:.4f} ({prob*100:.2f}%)")
    print("-" * 50)


if __name__ == "__main__":
    main()

