import argparse, os, numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset
from torchvision import datasets as tvds, transforms as T

from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    Trainer,
    TrainingArguments,
)
from inspect import signature


# =========================
# Dataset
# =========================
class ImageFolderWithPaths(Dataset):
    def __init__(self, root, transform=None):
        self.ds = tvds.ImageFolder(root=root)
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        img, label = self.ds[idx]
        if self.transform:
            img = self.transform(img)
        return {"image": img, "label": label}

    @property
    def classes(self):
        return self.ds.classes


# =========================
# Collator
# =========================
@dataclass
class Collator:
    processor: AutoImageProcessor

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = [b["image"] for b in batch]
        labels = [b["label"] for b in batch]
        enc = self.processor(images, return_tensors="pt")
        # enc: {"pixel_values": ...}
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc


# =========================
# Metrics
# =========================
def build_compute_metrics(id2label):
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
# Custom Trainer: 手动算 loss（避免把 labels 传进模型）
# =========================
class CETrainer(Trainer):
    @staticmethod
    def _get_logits(outputs):
        # 兼容 tuple/list / HF 输出对象 / dict
        if isinstance(outputs, (tuple, list)):
            return outputs[0]
        if hasattr(outputs, "logits"):
            return outputs.logits
        if isinstance(outputs, dict) and "logits" in outputs:
            return outputs["logits"]
        raise ValueError("Cannot find logits in model outputs")

    # 训练：手动 CE，且不把 labels 传给模型
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)  # 不传 labels
        logits = self._get_logits(outputs)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        return (loss, outputs) if return_outputs else loss

    # 评估/预测：不把 labels 传给模型，但把 labels 返回用于 metrics
    def prediction_step(self, model, inputs, prediction_loss_only: bool, ignore_keys=None):
        labels = inputs.pop("labels", None)
        with torch.no_grad():
            outputs = model(**inputs)
        logits = self._get_logits(outputs)
        loss = None
        return (loss, logits, labels)



# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="snap-research/efficientformer-l1-300")
    parser.add_argument("--train_dir", type=str, required=True)
    parser.add_argument("--val_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs-efl1")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dropout", type=float, default=0.1)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 一些模型权重保存的是 slow 处理器，这里强制 fast 不可用时会自动回退
    processor = AutoImageProcessor.from_pretrained(args.model_name, use_fast=True)

    image_size = 300  # EfficientFormer-L1-300 默认 300x300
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

    train_ds = ImageFolderWithPaths(args.train_dir, transform=train_tf)
    val_ds = ImageFolderWithPaths(args.val_dir, transform=val_tf)

    label2id = {c: i for i, c in enumerate(train_ds.classes)}
    id2label = {i: c for c, i in label2id.items()}

    model = AutoModelForImageClassification.from_pretrained(
        args.model_name,
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True,
    )

    if args.freeze_backbone:
        for name, p in model.named_parameters():
            if "classifier" not in name and "score" not in name:
                p.requires_grad = False

    if hasattr(model.config, "hidden_dropout_prob"):
        model.config.hidden_dropout_prob = args.dropout
    if hasattr(model.config, "attention_probs_dropout_prob"):
        model.config.attention_probs_dropout_prob = args.dropout

    collator = Collator(processor)

    # ---- 兼容不同 transformers 版本的 TrainingArguments ----
    base_kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=max(1, args.bs // 2),
        learning_rate=args.lr,
        weight_decay=args.wd,
        lr_scheduler_type="cosine",
        logging_steps=50,
        dataloader_num_workers=args.num_workers,
        fp16=args.fp16,
        bf16=args.bf16,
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

    training_args = TrainingArguments(**base_kwargs)

    trainer = CETrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        compute_metrics=build_compute_metrics(id2label),
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)

    # 导出推理脚本
    with open(os.path.join(args.output_dir, "infer_example.py"), "w", encoding="utf-8") as f:
        f.write(f'''import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification

ckpt = r"{os.path.abspath(args.output_dir)}"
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
    print(f"{{model.config.id2label[idx]}}: {{p:.4f}}")
''')

if __name__ == "__main__":
    main()
