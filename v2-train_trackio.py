# trainv2_trackio.py - EfficientFormerV2 训练脚本，集成 Trackio 实验跟踪

import json
import os
import math
import random
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets as tvds, transforms as T
import timm
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms_factory import create_transform

try:
    import trackio  # type: ignore
except ImportError:  # pragma: no cover - 根据配置决定是否必需
    trackio = None


# =========================
# 默认配置
# =========================
DEFAULT_CONFIG: Dict[str, Any] = {
    "model_name": "efficientformerv2_s0",   # 支持 s0/s1/s2/l
    "pretrained": True,
    "image_size": 224,

    # 数据集路径
    "train_dir": "/data/MMMMMM/Data-processing/data/collov_user_image/ios_merged_1013_input_classify",
    
    "val_dir": "/data/MMMMMM/Data-processing/data/collov_user_image/android_vip_1012_extracted/input_classify",

    "output_dir": "./output/outputs-eformerV2-s0-1013-003",

    # 训练超参数
    "epochs": 30,
    "bs": 64,
    "lr": 5e-4,
    "wd": 0.05,
    "num_workers": 8,
    "amp": True,
    "seed": 42,
    "label_smoothing": 0.1,
    "drop": 0.0,
    "drop_path": 0.1,
    "sched": "cosine",
    "warmup_epochs": 2,
    "color_jitter": 0.4,
    "aa": "rand-m9-mstd0.5",
    "reprob": 0.25,
    "checkpoint_interval": 0,

    "drop_last": False,
    "balance_classes": False,
    "balance_beta": 0.9999,

    # Trackio 相关
    "trackio": {
        "enabled": True,
        "project": "efficientformer-v2",
        "run_name": "efficientformerv2-s0-1013-003",
        "space_id": None,
        "log_interval": 50,
        "show_dashboard": True,
    },
}


# =========================
# 数据集封装
# =========================
class ImageFolderWithDict(Dataset):
    def __init__(self, root: str, transform=None):
        self.ds = tvds.ImageFolder(root=root)
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx: int):
        img, label = self.ds[idx]
        if self.transform:
            img = self.transform(img)
        return {"image": img, "label": label}

    @property
    def classes(self):
        return self.ds.classes


# =========================
# 构建 transforms
# =========================
def build_transforms(cfg: Dict[str, Any], is_train: bool):
    size = cfg.get("image_size", 224)
    if is_train:
        return create_transform(
            input_size=(3, size, size),
            is_training=True,
            color_jitter=cfg.get("color_jitter", 0.4),
            auto_augment=cfg.get("aa", "rand-m9-mstd0.5"),
            re_prob=cfg.get("reprob", 0.25),
            interpolation="bicubic",
            mean=IMAGENET_DEFAULT_MEAN,
            std=IMAGENET_DEFAULT_STD,
        )
    return T.Compose([
        T.Resize(int(size / 0.875), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])


# =========================
# 评估
# =========================
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total = 0
    top1 = 0
    top5 = 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        logits = model(images)
        pred = logits.topk(5, dim=1).indices
        total += labels.size(0)
        top1 += (pred[:, 0] == labels).sum().item()
        top5 += (pred == labels.unsqueeze(1)).any(dim=1).sum().item()
    return {
        "acc1": top1 / total if total else 0.0,
        "acc5": top5 / total if total else 0.0,
    }


# =========================
# Trackio 工具函数
# =========================
def setup_trackio(cfg: Dict[str, Any], run_config: Dict[str, Any]):
    trackio_cfg = cfg.get("trackio", {})
    if not trackio_cfg.get("enabled", False):
        return None, trackio_cfg
    if trackio is None:
        raise ImportError("未安装 trackio，请先运行 `pip install trackio` 再启用实验跟踪。")

    init_kwargs = {
        "project": trackio_cfg.get("project") or "efficientformer",
        "config": run_config,
    }
    if trackio_cfg.get("run_name"):
        init_kwargs["name"] = trackio_cfg["run_name"]
    if trackio_cfg.get("space_id"):
        init_kwargs["space_id"] = trackio_cfg["space_id"]

    run = trackio.init(**init_kwargs)
    return run, trackio_cfg


# =========================
# 主流程
# =========================
def main(cfg_override: Optional[Dict[str, Any]] = None):
    cfg = deepcopy(DEFAULT_CONFIG)
    cfg_override = cfg_override or {}

    for key, value in cfg_override.items():
        if key == "trackio" and isinstance(value, dict):
            cfg["trackio"].update(value)
        else:
            cfg[key] = value

    trackio_run, trackio_cfg = setup_trackio(
        cfg,
        {k: v for k, v in cfg.items() if k != "trackio"}
    )

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = cfg.get("amp", True) and device.type == "cuda"

    train_tf = build_transforms(cfg, True)
    val_tf = build_transforms(cfg, False)
    train_ds = ImageFolderWithDict(cfg["train_dir"], train_tf)
    val_ds = ImageFolderWithDict(cfg["val_dir"], val_tf)

    loader_kwargs = {
        "num_workers": cfg.get("num_workers", 8),
        "pin_memory": True,
    }
    sampler = None
    if cfg.get("balance_classes", False):
        target_counts = Counter(train_ds.ds.targets)
        beta = float(cfg.get("balance_beta", 0.9999))
        beta = min(max(beta, 0.0), 0.99999)
        class_weights = {}
        for cls, count in target_counts.items():
            if count <= 0:
                class_weights[cls] = 0.0
            else:
                class_weights[cls] = (1.0 - beta) / (1.0 - beta ** count)
        weights = [class_weights[label] for label in train_ds.ds.targets]
        sampler = WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["bs"],
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=cfg.get("drop_last", True),
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(1, cfg["bs"] // 2),
        shuffle=False,
        **loader_kwargs,
    )

    model = timm.create_model(
        cfg["model_name"],
        pretrained=cfg.get("pretrained", True),
        num_classes=len(train_ds.classes),
        drop_rate=cfg.get("drop", 0.0),
        drop_path_rate=cfg.get("drop_path", 0.1),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * cfg["epochs"]
    warmup_steps = int(cfg.get("warmup_epochs", 0) * steps_per_epoch)

    if cfg["sched"] == "cosine":
        def lr_lambda(step: int):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))
    if device.type == "cuda":
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    else:
        scaler = torch.amp.GradScaler(enabled=False)

    os.makedirs(cfg["output_dir"], exist_ok=True)

    best_acc = 0.0
    best_epoch = 0
    global_step = 0

    def checkpoint_stem(epoch: int) -> str:
        return f"checkpoint-epoch{epoch:03d}"

    def save_checkpoint(epoch: int, is_best: bool = False):
        stem = checkpoint_stem(epoch)
        ckpt_path = Path(cfg["output_dir"]) / f"{stem}.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "cfg": cfg,
                "classes": train_ds.classes,
                "epoch": epoch,
                "best_acc1": best_acc,
                "is_best": is_best,
            },
            ckpt_path,
        )

        cfg_path = Path(cfg["output_dir"]) / f"{stem}.json"
        with cfg_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "epoch": epoch,
                    "best_acc1": best_acc,
                    "cfg": cfg,
                    "classes": train_ds.classes,
                    "is_best": is_best,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    def mark_best_checkpoint(epoch: int):
        stem = checkpoint_stem(epoch)
        base = Path(cfg["output_dir"])
        src_pt = base / f"{stem}.pt"
        src_json = base / f"{stem}.json"
        dst_pt = base / f"{stem}-best.pt"
        dst_json = base / f"{stem}-best.json"

        if dst_pt.exists():
            dst_pt.unlink()
        if dst_json.exists():
            dst_json.unlink()

        if src_pt.exists():
            src_pt.rename(dst_pt)
        if src_json.exists():
            src_json.rename(dst_json)

    try:
        for epoch in range(cfg["epochs"]):
            model.train()
            running_loss = 0.0
            running_count = 0

            for batch_idx, batch in enumerate(train_loader):
                images = batch["image"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                autocast_ctx = torch.amp.autocast("cuda", enabled=amp_enabled) if device.type == "cuda" else nullcontext()
                with autocast_ctx:
                    logits = model(images)
                    loss = criterion(logits, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                batch_size = labels.size(0)
                running_loss += loss.item() * batch_size
                running_count += batch_size
                global_step += 1

                if trackio_run and (batch_idx + 1) % max(1, trackio_cfg.get("log_interval", 50)) == 0:
                    avg_loss = running_loss / max(1, running_count)
                    trackio.log({
                        "phase": "train",
                        "epoch": epoch + 1,
                        "global_step": global_step,
                        "train_loss": avg_loss,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                    })
                    running_loss = 0.0
                    running_count = 0

            if trackio_run and running_count > 0:
                avg_loss = running_loss / max(1, running_count)
                trackio.log({
                    "phase": "train",
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "train_loss": avg_loss,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                })

            metrics = evaluate(model, val_loader, device)
            acc1 = metrics.get("acc1", 0.0)
            acc5 = metrics.get("acc5", 0.0)
            print(f"Epoch {epoch + 1}/{cfg['epochs']} - acc1={acc1:.4f} acc5={acc5:.4f}")

            if trackio_run:
                trackio.log({
                    "phase": "eval",
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "val_acc1": acc1,
                    "val_acc5": acc5,
                })

            is_new_best = False
            if acc1 > best_acc:
                best_acc = acc1
                best_epoch = epoch + 1
                is_new_best = True
                if trackio_run:
                    trackio.log({
                        "phase": "checkpoint",
                        "epoch": epoch + 1,
                        "global_step": global_step,
                        "best_acc1": best_acc,
                    })

            interval = max(0, int(cfg.get("checkpoint_interval", 0)))
            should_save_interval = interval and (epoch + 1) % interval == 0
            if is_new_best or should_save_interval:
                save_checkpoint(epoch + 1, is_best=is_new_best)

        print(f"Best acc1: {best_acc:.4f}")
        if trackio_run:
            trackio.log({"best_acc1": best_acc})
            print("Trackio 日志已写入，可通过 `trackio show` 查看。")
            if trackio_cfg.get("show_dashboard"):
                trackio.show(project=trackio_cfg.get("project"))

        if best_epoch:
            mark_best_checkpoint(best_epoch)

    finally:
        if trackio_run:
            trackio.finish()


if __name__ == "__main__":
    main()
