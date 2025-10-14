# v2-convert_to_mobile.py - 将 EfficientFormerV2 PyTorch 模型转换为移动端格式

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import torch
import torch.nn as nn
import timm
import numpy as np

DEFAULT_CONFIG = {
    "ckpt": "/data/MMMMMM/Finetune/EfficientFormer/output/outputs-eformerV2-s0-1013-003/checkpoint-epoch022-best.pt",
    "output_dir": "",  # 默认与 ckpt 同目录
    "image_size": 224,
    "export_onnx": True,
    "export_tflite": False,  # TFLite 导出（默认禁用，ai-edge-torch 版本冲突严重）
    "export_coreml": True,
    "quantize_tflite": False,  # TFLite 量化（int8）
}


def load_model_from_checkpoint(ckpt_path: str) -> Tuple[nn.Module, Dict[str, Any]]:
    """从 checkpoint 加载模型"""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    
    cfg = ckpt.get("cfg", {})
    classes = ckpt.get("classes", [])
    model_name = cfg.get("model_name", "efficientformerv2_s0")
    
    if not classes:
        raise ValueError("Checkpoint 中未找到 'classes' 信息")
    
    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=len(classes),
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    
    metadata = {
        "classes": classes,
        "num_classes": len(classes),
        "model_name": model_name,
        "image_size": cfg.get("image_size", 224),
        "epoch": ckpt.get("epoch", 0),
        "best_acc1": ckpt.get("best_acc1", 0.0),
    }
    
    return model, metadata


def export_to_onnx(model: nn.Module, output_path: Path, image_size: int):
    """导出为 ONNX 格式"""
    print(f"导出 ONNX 到: {output_path}")
    
    dummy_input = torch.randn(1, 3, image_size, image_size)
    
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    
    print(f"✓ ONNX 导出成功: {output_path}")
    return output_path


def export_to_tflite(model: nn.Module, output_path: Path, image_size: int, quantize: bool = False):
    """直接从 PyTorch 转换为 TFLite（通过 ONNX + AI Edge Torch）"""
    try:
        import ai_edge_torch
    except ImportError:
        print(f"✗ TFLite 导出失败: 缺少 ai_edge_torch")
        print("  请安装: pip install ai-edge-torch")
        print("  或者使用 ONNX 格式（已支持 ONNX Runtime Mobile）")
        return None
    
    print(f"导出 TFLite 到: {output_path}")
    
    try:
        # 准备示例输入
        sample_input = (torch.randn(1, 3, image_size, image_size),)
        
        # PyTorch -> TFLite
        edge_model = ai_edge_torch.convert(model.eval(), sample_input)
        edge_model.export(str(output_path))
        
        print(f"✓ TFLite 导出成功: {output_path}")
        return output_path
    except Exception as e:
        print(f"✗ TFLite 导出失败: {str(e)}")
        print("  提示：可以使用 ONNX 格式替代（支持 ONNX Runtime Mobile）")
        return None


def export_to_coreml(model: nn.Module, output_path: Path, image_size: int, classes: list):
    """导出为 Core ML 格式"""
    try:
        import coremltools as ct
    except ImportError:
        print(f"✗ Core ML 导出失败: 缺少依赖库")
        print("  请安装: pip install coremltools")
        return None
    
    print(f"导出 Core ML 到: {output_path}")
    
    # 追踪模型
    dummy_input = torch.randn(1, 3, image_size, image_size)
    traced_model = torch.jit.trace(model, dummy_input)
    
    # 转换为 Core ML
    mlmodel = ct.convert(
        traced_model,
        inputs=[ct.ImageType(
            name="input",
            shape=(1, 3, image_size, image_size),
            scale=1.0/255.0,
            bias=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
        )],
        outputs=[ct.TensorType(name="output")],
        classifier_config=ct.ClassifierConfig(classes),
    )
    
    mlmodel.save(str(output_path))
    
    print(f"✓ Core ML 导出成功: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="转换 EfficientFormerV2 模型到移动端格式")
    parser.add_argument("--ckpt", type=str, default=DEFAULT_CONFIG["ckpt"], 
                        help="PyTorch checkpoint 路径 (.pt)")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_CONFIG["output_dir"],
                        help="输出目录（默认与 checkpoint 同目录）")
    parser.add_argument("--image_size", type=int, default=DEFAULT_CONFIG["image_size"],
                        help="输入图像尺寸")
    parser.add_argument("--export_onnx", action="store_true", default=True,
                        help="导出 ONNX 格式")
    parser.add_argument("--export_tflite", action="store_true", default=False,
                        help="导出 TFLite 格式（需解决 ai-edge-torch 依赖冲突，默认禁用）")
    parser.add_argument("--export_coreml", action="store_true", default=True,
                        help="导出 Core ML 格式（iOS）")
    parser.add_argument("--quantize_tflite", action="store_true",
                        help="TFLite 量化（减小模型大小）")
    parser.add_argument("--no_onnx", action="store_true", help="跳过 ONNX 导出")
    parser.add_argument("--no_tflite", action="store_true", help="跳过 TFLite 导出")
    parser.add_argument("--no_coreml", action="store_true", help="跳过 Core ML 导出")
    
    args = parser.parse_args()
    
    cfg = DEFAULT_CONFIG.copy()
    cfg.update(vars(args))
    
    # 处理禁用选项
    if args.no_onnx:
        cfg["export_onnx"] = False
    if args.no_tflite:
        cfg["export_tflite"] = False
    if args.no_coreml:
        cfg["export_coreml"] = False
    
    ckpt_path = Path(cfg["ckpt"]).expanduser().resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint 不存在: {ckpt_path}")
    
    # 确定输出目录
    if cfg["output_dir"]:
        output_dir = Path(cfg["output_dir"]).expanduser().resolve()
    else:
        output_dir = ckpt_path.parent
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载模型
    print(f"加载 checkpoint: {ckpt_path}")
    model, metadata = load_model_from_checkpoint(str(ckpt_path))
    
    image_size = cfg.get("image_size") or metadata.get("image_size", 224)
    
    print(f"\n模型信息:")
    print(f"  模型名称: {metadata['model_name']}")
    print(f"  类别数量: {metadata['num_classes']}")
    print(f"  输入尺寸: {image_size}x{image_size}")
    print(f"  最佳准确率: {metadata.get('best_acc1', 0):.4f}")
    print()
    
    # 基础文件名
    base_name = ckpt_path.stem
    
    # 保存元数据
    metadata_path = output_dir / f"{base_name}_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"✓ 元数据保存到: {metadata_path}\n")
    
    # 导出 ONNX
    onnx_path = None
    if cfg["export_onnx"]:
        onnx_path = output_dir / f"{base_name}.onnx"
        export_to_onnx(model, onnx_path, image_size)
        print()
    
    # 导出 TFLite
    if cfg["export_tflite"]:
        tflite_path = output_dir / f"{base_name}.tflite"
        export_to_tflite(model, tflite_path, image_size, cfg.get("quantize_tflite", False))
        print()
    
    # 导出 Core ML
    if cfg["export_coreml"]:
        coreml_path = output_dir / f"{base_name}.mlpackage"
        export_to_coreml(model, coreml_path, image_size, metadata["classes"])
        print()
    
    print("=" * 60)
    print("转换完成！输出文件：")
    print(f"  目录: {output_dir}")
    
    # 检查生成的文件
    for ext in [".onnx", ".tflite", ".mlpackage"]:
        path = output_dir / f"{base_name}{ext}"
        if path.exists():
            if path.is_dir():
                # mlpackage 是目录
                total_size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
                size_mb = total_size / (1024 * 1024)
            else:
                size_mb = path.stat().st_size / (1024 * 1024)
            print(f"  - {path.name} ({size_mb:.2f} MB)")
    
    # 元数据文件
    metadata_file = output_dir / f"{base_name}_metadata.json"
    if metadata_file.exists():
        size_mb = metadata_file.stat().st_size / (1024 * 1024)
        print(f"  - {metadata_file.name} ({size_mb:.2f} MB)")
    
    print("=" * 60)


if __name__ == "__main__":
    main()

