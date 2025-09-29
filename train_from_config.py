# train_from_config.py - 使用 JSON 配置驱动 EfficientFormer 训练流程

import argparse
import json
import os
from dataclasses import dataclass
from inspect import signature
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets as tvds, transforms as T

from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    Trainer,
    TrainingArguments,
)


# =========================
# 常量定义
# =========================
DEFAULT_CONFIG: Dict[str, Any] = {
    "model_name": "snap-research/efficientformer-l1-300",
    "output_dir": "./outputs-efl1",
    "epochs": 10,
    "bs": 64,
    "lr": 5e-4,
    "wd": 0.05,
    "num_workers": 8,
    "fp16": False,
    "bf16": False,
    "freeze_backbone": False,
    "seed": 42,
    "dropout": 0.1,
    "image_size": 300,
}

REQUIRED_KEYS = {"model_name", "train_dir", "val_dir"}


# =========================
# 数据集封装
# =========================
class ImageFolderWithPaths(Dataset):
    """薄封装 torchvision ImageFolder 以返回字典格式结果。"""

    def __init__(self, root: str, transform=None):
        self.ds = tvds.ImageFolder(root=root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img, label = self.ds[idx]
        if self.transform:
            img = self.transform(img)
        return {"image": img, "label": label}

    @property
    def classes(self) -> List[str]:
        return self.ds.classes


# =========================
# Batch Collator
# =========================
@dataclass
class Collator:
    processor: AutoImageProcessor

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = [b["image"] for b in batch]
        labels = [b["label"] for b in batch]
        enc = self.processor(images, return_tensors="pt")
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc


# =========================
# 评估指标
# =========================
def build_compute_metrics(id2label: Dict[int, str]):
    from sklearn.metrics import accuracy_score, f1_score

    def compute(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return {
            "acc": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro"),
        }

    return compute


# =========================
# 自定义 Trainer：显式计算交叉熵
# =========================
class CETrainer(Trainer):
    @staticmethod
    def _get_logits(outputs):
        if isinstance(outputs, (tuple, list)):
            return outputs[0]
        if hasattr(outputs, "logits"):
            return outputs.logits
        if isinstance(outputs, dict) and "logits" in outputs:
            return outputs["logits"]
        raise ValueError("无法在模型输出中找到 logits")

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = self._get_logits(outputs)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only: bool, ignore_keys=None):
        labels = inputs.pop("labels", None)
        with torch.no_grad():
            outputs = model(**inputs)
        logits = self._get_logits(outputs)
        return (None, logits, labels)


# =========================
# 配置处理
# =========================
def load_config(path: str) -> Dict[str, Any]:
    """读取 JSON 配置并做基础校验。"""

    if not os.path.exists(path):
        raise FileNotFoundError(f"配置文件不存在: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)

    if not isinstance(raw_cfg, dict):
        raise ValueError("配置文件根对象必须是 JSON 对象")

    missing = REQUIRED_KEYS - raw_cfg.keys()
    if missing:
        raise ValueError(f"配置缺少必填项: {sorted(missing)}")

    cfg = {**DEFAULT_CONFIG, **raw_cfg}

    _ensure_types(cfg)
    _ensure_paths(cfg)

    return cfg


def _ensure_types(cfg: Dict[str, Any]) -> None:
    """验证字段类型，避免隐式错误。"""

    int_keys = {"epochs", "bs", "num_workers", "seed", "image_size"}
    float_keys = {"lr", "wd", "dropout"}
    bool_keys = {"fp16", "bf16", "freeze_backbone"}

    for key in int_keys:
        if not isinstance(cfg[key], int):
            raise TypeError(f"配置项 {key} 需为整数")
    for key in float_keys:
        if not isinstance(cfg[key], (int, float)):
            raise TypeError(f"配置项 {key} 需为浮点数")
    for key in bool_keys:
        if not isinstance(cfg[key], bool):
            raise TypeError(f"配置项 {key} 需为布尔值")

    if not isinstance(cfg["model_name"], str):
        raise TypeError("配置项 model_name 需为字符串")
    if not isinstance(cfg["output_dir"], str):
        raise TypeError("配置项 output_dir 需为字符串")


def _ensure_paths(cfg: Dict[str, Any]) -> None:
    """确保关键路径存在或可以创建。"""

    train_dir = cfg["train_dir"]
    val_dir = cfg["val_dir"]
    if not os.path.isdir(train_dir):
        raise NotADirectoryError(f"训练集目录不存在: {train_dir}")
    if not os.path.isdir(val_dir):
        raise NotADirectoryError(f"验证集目录不存在: {val_dir}")

    output_dir = cfg["output_dir"]
    os.makedirs(output_dir, exist_ok=True)


# =========================
# 主流程
# =========================
def build_datasets(cfg: Dict[str, Any]) -> Dict[str, Dataset]:
    image_size = cfg["image_size"]

    train_tf = T.Compose([
        T.Resize(int(image_size * 1.1)),
        T.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.2, 0.2, 0.2, 0.1),
    ])
    val_tf = T.Compose([
        T.Resize(int(image_size * 1.1)),
        T.CenterCrop(image_size),
    ])

    train_ds = ImageFolderWithPaths(cfg["train_dir"], transform=train_tf)
    val_ds = ImageFolderWithPaths(cfg["val_dir"], transform=val_tf)

    return {"train": train_ds, "val": val_ds}


def build_training_args(cfg: Dict[str, Any]) -> TrainingArguments:
    base_kwargs = dict(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["bs"],
        per_device_eval_batch_size=max(1, cfg["bs"] // 2),
        learning_rate=cfg["lr"],
        weight_decay=cfg["wd"],
        lr_scheduler_type="cosine",
        logging_steps=50,
        dataloader_num_workers=cfg["num_workers"],
        fp16=cfg["fp16"],
        bf16=cfg["bf16"],
    )

    sig = signature(TrainingArguments.__init__)

    if "evaluation_strategy" in sig.parameters:
        base_kwargs["evaluation_strategy"] = "epoch"
    elif "eval_strategy" in sig.parameters:
        base_kwargs["eval_strategy"] = "epoch"
    else:
        base_kwargs["do_eval"] = True
        base_kwargs["eval_steps"] = 500

    if "save_strategy" in sig.parameters:
        base_kwargs["save_strategy"] = "epoch"
    elif "save_steps" in sig.parameters:
        base_kwargs["save_steps"] = 500

    if "remove_unused_columns" in sig.parameters:
        base_kwargs["remove_unused_columns"] = False
    if "load_best_model_at_end" in sig.parameters:
        base_kwargs["load_best_model_at_end"] = True
    if "metric_for_best_model" in sig.parameters:
        base_kwargs["metric_for_best_model"] = "f1_macro"
    if "greater_is_better" in sig.parameters:
        base_kwargs["greater_is_better"] = True
    if "warmup_ratio" in sig.parameters:
        base_kwargs["warmup_ratio"] = 0.05
    if "report_to" in sig.parameters:
        base_kwargs["report_to"] = "none"

    return TrainingArguments(**base_kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=os.path.join("config", "train_config.json"))
    args = parser.parse_args()

    cfg = load_config(args.config)

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    processor = AutoImageProcessor.from_pretrained(cfg["model_name"], use_fast=True)

    datasets = build_datasets(cfg)
    train_ds = datasets["train"]
    val_ds = datasets["val"]

    label2id = {c: i for i, c in enumerate(train_ds.classes)}
    id2label = {i: c for c, i in label2id.items()}

    model = AutoModelForImageClassification.from_pretrained(
        cfg["model_name"],
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
    )

    if cfg["freeze_backbone"]:
        for name, param in model.named_parameters():
            if "classifier" not in name and "score" not in name:
                param.requires_grad = False

    if hasattr(model.config, "hidden_dropout_prob"):
        model.config.hidden_dropout_prob = cfg["dropout"]
    if hasattr(model.config, "attention_probs_dropout_prob"):
        model.config.attention_probs_dropout_prob = cfg["dropout"]

    collator = Collator(processor)
    training_args = build_training_args(cfg)

    trainer = CETrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=build_compute_metrics(id2label),
    )

    trainer.train()
    trainer.save_model(cfg["output_dir"])
    processor.save_pretrained(cfg["output_dir"])

    infer_path = os.path.join(cfg["output_dir"], "infer_example.py")
    with open(infer_path, "w", encoding="utf-8") as f:
        f.write(
            """import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification

ckpt = r"""
            + os.path.abspath(cfg["output_dir"])
            + """"
processor = AutoImageProcessor.from_pretrained(ckpt)
model = AutoModelForImageClassification.from_pretrained(ckpt).eval()

img = Image.open("test.jpg")
img = ImageOps.exif_transpose(img).convert("RGB")
inputs = processor(img, return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
probs = torch.softmax(logits, dim=-1)[0]
topk = torch.topk(probs, k=min(5, logits.shape[-1]))
for p, idx in zip(topk.values.tolist(), topk.indices.tolist()):
    print(f"{model.config.id2label[idx]}: {p:.4f}")
"""
        )


if __name__ == "__main__":
    main()


