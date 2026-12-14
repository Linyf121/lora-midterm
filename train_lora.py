#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
期中汇报演示脚本：LoRA 微调 ViT-B/16 的可行性验证
运行环境：Kaggle / Colab，单卡 T4 即可

用法示例：
    python train_lora.py --mode lora   --rank 8 --epochs 2
    python train_lora.py --mode full   --epochs 2
    python train_lora.py --mode linear --epochs 2

输出：
    终端打印：总参数量 / 可训练参数量 / 占比 / 每轮验证 Top-1
    文件：lora_demo_result.json、curve.png
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import timm


# ---------------------------------------------------------------- 基础设置
def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """把已有的 Linear 包一层：W' = W + (alpha/r) * B @ A"""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scaling = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = self.base(x)
        lora = (self.dropout(x) @ self.A.t()) @ self.B.t() * self.scaling
        return out + lora


def inject_lora(module, r, alpha, targets=("qkv", "proj")):
    """递归遍历，把名字命中 targets 的 Linear 换成 LoRALinear。返回替换个数。"""
    count = 0
    for name, child in module.named_children():
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha))
            count += 1
        else:
            count += inject_lora(child, r, alpha, targets)
    return count


# ---------------------------------------------------------------- 数据
def build_dataset(root, image_size=224):
    train_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_set = datasets.Flowers102(root, split="train", transform=train_tf, download=True)
    val_set = datasets.Flowers102(root, split="val", transform=eval_tf, download=True)
    return train_set, val_set


# ---------------------------------------------------------------- 评估
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.numel()
    return correct / max(total, 1)


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lora", "full", "linear"], default="lora")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--data-root", type=str, default="./data")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--model", type=str, default="vit_base_patch16_224")
    ap.add_argument("--num-classes", type=int, default=102)
    ap.add_argument("--out", type=str, default="lora_demo_result.json")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr = args.lr if args.lr is not None else (1e-4 if args.mode == "full" else 1e-3)

    print("=" * 60)
    print(f"mode={args.mode}  rank={args.rank}  alpha={args.alpha}  epochs={args.epochs}")
    print(f"device={device}  lr={lr}  batch={args.batch_size}  seed={args.seed}")
    print("=" * 60)

    # 数据
    train_set, val_set = build_dataset(args.data_root, args.image_size)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    print(f"train={len(train_set)}  val={len(val_set)}  classes={args.num_classes}")

    # 模型
    model = timm.create_model(args.model, pretrained=True, num_classes=args.num_classes)

    # 三种模式的参数开关
    if args.mode == "full":
        for p in model.parameters():
            p.requires_grad = True
    else:
        for p in model.parameters():
            p.requires_grad = False
        if args.mode == "lora":
            n = inject_lora(model, r=args.rank, alpha=args.alpha)
            print(f"[LoRA] injected into {n} Linear layers")
        # 分类头始终可训练
        for p in model.head.parameters():
            p.requires_grad = True

    # 注入 LoRA 会新建参数，必须在注入之后再搬到 GPU
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100.0 * trainable_params / total_params
    print(f"total params     = {total_params:,}")
    print(f"trainable params = {trainable_params:,}  ({pct:.3f}%)")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    history = {"epochs": [], "train_loss": [], "val_acc": []}
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        correct, total = 0, 0
        for step, (imgs, labels) in enumerate(train_loader, 1):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running += loss.item()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.numel()
            if step % 10 == 0 or step == len(train_loader):
                print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss={running / step:.4f} train_acc={correct / total:.4f}")
        scheduler.step()
        val_acc = evaluate(model, val_loader, device)
        train_loss = running / max(len(train_loader), 1)
        history["epochs"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)
        best_acc = max(best_acc, val_acc)
        print(f"epoch {epoch} done in {time.time() - t0:.1f}s  "
              f"loss={train_loss:.4f}  val_top1={val_acc:.4f}")

    result = {
        "mode": args.mode,
        "rank": args.rank if args.mode == "lora" else None,
        "alpha": args.alpha if args.mode == "lora" else None,
        "model": args.model,
        "dataset": "Flowers102",
        "epochs": args.epochs,
        "lr": lr,
        "batch_size": args.batch_size,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(pct, 4),
        "history": history,
        "best_val_acc": best_acc,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(f"\n[saved] {args.out}  best_val_top1={best_acc:.4f}")

    # 画曲线（可选）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax1 = plt.subplots(figsize=(6, 4))
        ax1.plot(history["epochs"], history["train_loss"], "o-", label="train loss")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("train loss")
        ax2 = ax1.twinx()
        ax2.plot(history["epochs"], history["val_acc"], "s--", color="tab:red", label="val top-1")
        ax2.set_ylabel("val top-1")
        ax2.set_ylim(0, 1)
        fig.suptitle(f"{args.mode} (trainable {pct:.2f}%)")
        fig.tight_layout()
        fig.savefig("curve.png", dpi=150)
        print("[saved] curve.png")
    except Exception as exc:  # 画图失败不影响主流程
        print(f"[warn] plot skipped: {exc}")


if __name__ == "__main__":
    main()
