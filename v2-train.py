# train_from_config_v2.py  ——  timm 版本（EfficientFormerV2）
import os, json, math, random
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets as tvds, transforms as T
import timm
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms_factory import create_transform

# =========================
# 默认配置
# =========================
DEFAULT_CONFIG: Dict[str, Any] = {
    "model_name": "efficientformerv2_l",   # s0/s1/s2/l
    "pretrained": True,                     # 是否用 ImageNet-1K 预训练权重
    "image_size": 224,                      # 300 或 450
    "train_dir": "/data/MMMMMM/EfficientFormer/dataset/indoor67_split/train",
    "val_dir": "/data/MMMMMM/EfficientFormer/dataset/indoor67_split/val",
    "output_dir": "./output/outputs-eformerV2-l",

    # 优化器与超参
    "epochs": 30,
    "bs": 64,
    "lr": 5e-4,
    "wd": 0.05,
    "num_workers": 8,
    "amp": True,          # 混合精度
    "seed": 42,
    "label_smoothing": 0.1,
    "drop": 0.0,          # Dropout / drop_rate
    "drop_path": 0.1,     # Stochastic Depth
    "sched": "cosine",
    "warmup_epochs": 2,
    "color_jitter": 0.4,  # 与 timm 默认相近
    "aa": "rand-m9-mstd0.5",  # RandAugment; 可设为 "none"
    "reprob": 0.25,       # RandomErasing prob
}

# =========================
# 数据集封装（与原版兼容）
# =========================
class ImageFolderWithDict(Dataset):
    def __init__(self, root: str, transform=None):
        self.ds = tvds.ImageFolder(root=root)
        self.transform = transform

    def __len__(self): return len(self.ds)

    def __getitem__(self, idx: int):
        img, label = self.ds[idx]
        if self.transform: img = self.transform(img)
        return {"image": img, "label": label}

    @property
    def classes(self): return self.ds.classes

# =========================
# 构建 transforms（对齐 timm 预处理）
# =========================
def build_transforms(cfg: Dict[str, Any], is_train=True):
    size = cfg.get("image_size", 300)
    if is_train:
        # timm 官方推荐的 create_transform 封装，覆盖大多数增强
        tfm = create_transform(
            input_size=(3, size, size),
            is_training=True,
            color_jitter=cfg.get("color_jitter", 0.4),
            auto_augment=cfg.get("aa", "rand-m9-mstd0.5"),
            re_prob=cfg.get("reprob", 0.25),
            interpolation="bicubic",
            mean=IMAGENET_DEFAULT_MEAN,
            std=IMAGENET_DEFAULT_STD,
        )
    else:
        # 验证：Resize+CenterCrop 并用 ImageNet mean/std
        tfm = T.Compose([
            T.Resize(int(size / 0.875), interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
        ])
    return tfm

# =========================
# 指标
# =========================
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    n, top1, top5 = 0, 0, 0
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        logits = model(x)
        pred = logits.topk(5, dim=1).indices
        n += y.size(0)
        top1 += (pred[:, 0] == y).sum().item()
        top5 += (pred == y.unsqueeze(1)).any(dim=1).sum().item()
    return {"acc1": top1 / n, "acc5": top5 / n}

# =========================
# 训练主流程
# =========================
def main(cfg: Dict[str, Any] = None):
    cfg = {**DEFAULT_CONFIG, **(cfg or {})}
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"]); random.seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据
    train_tf = build_transforms(cfg, True)
    val_tf = build_transforms(cfg, False)
    train_ds = ImageFolderWithDict(cfg["train_dir"], train_tf)
    val_ds = ImageFolderWithDict(cfg["val_dir"], val_tf)

    num_classes = len(train_ds.classes)

    # 模型（timm）
    model = timm.create_model(
        cfg["model_name"],
        pretrained=cfg.get("pretrained", True),
        num_classes=num_classes,
        drop_rate=cfg.get("drop", 0.0),
        drop_path_rate=cfg.get("drop_path", 0.1),
    ).to(device)

    # 优化器 & 调度器
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps_per_epoch = math.ceil(len(train_ds) / cfg["bs"])
    total_steps = cfg["epochs"] * steps_per_epoch
    warmup_steps = int(cfg.get("warmup_epochs", 0) * steps_per_epoch)
    if cfg["sched"] == "cosine":
        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * t))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=30, gamma=0.1)

    # 损失（带 label smoothing）
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))

    # DataLoader
    train_loader = DataLoader(train_ds, batch_size=cfg["bs"], shuffle=True,
                              num_workers=cfg["num_workers"], pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=max(1, cfg["bs"]//2), shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True)

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.get("amp", True))
    best_acc = 0.0

    for epoch in range(cfg["epochs"]):
        model.train()
        for i, batch in enumerate(train_loader):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cfg.get("amp", True)):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            scheduler.step()

        # eval
        metrics = evaluate(model, val_loader, device)
        acc1 = metrics["acc1"]
        print(f"Epoch {epoch+1}/{cfg['epochs']}  acc1={acc1:.4f}")
        if acc1 > best_acc:
            best_acc = acc1
            os.makedirs(cfg["output_dir"], exist_ok=True)
            torch.save({"model": model.state_dict(), "cfg": cfg, "classes": train_ds.classes},
                       os.path.join(cfg["output_dir"], "best.pt"))

    print("Best acc1:", best_acc)

if __name__ == "__main__":
    main()
