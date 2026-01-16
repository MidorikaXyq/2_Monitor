import argparse
import json
import os
import time
from dataclasses import asdict

import torch
import torch.nn as nn
import torch.optim as optim

from config import TrainConfig
from data.cifar100 import build_cifar100_loaders
from models.resnet_cifar import resnet18_cifar
from models.smallcnn import SmallCNN
from monitor.monitor import Monitor
from utils.seed import seed_everything
from utils.logger import get_logger


def build_model(name: str, num_classes: int = 100) -> nn.Module:
    name = name.lower()
    if name in ["resnet18", "resnet18_cifar", "resnet"]:
        return resnet18_cifar(num_classes=num_classes)
    if name in ["smallcnn", "small_cnn", "cnn"]:
        return SmallCNN(num_classes=num_classes)
    raise ValueError(f"Unknown model: {name}")


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: str) -> dict:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    ce = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += ce(logits, y).item()
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return {
        "loss": loss_sum / max(1, total),
        "acc": correct / max(1, total),
        "n": total,
    }


def cosine_lr(optimizer: optim.Optimizer, base_lr: float, epoch: int, epochs: int, warmup: int = 0):
    # Simple cosine schedule with optional warmup (epoch-based).
    if warmup > 0 and epoch < warmup:
        lr = base_lr * float(epoch + 1) / float(warmup)
    else:
        t = (epoch - warmup) / max(1, (epochs - warmup))
        lr = base_lr * 0.5 * (1.0 + torch.cos(torch.tensor(t * 3.141592653589793)).item())
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="resnet18_cifar")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--run_dir", type=str, default="runs")
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--monitor", action="store_true", help="Enable monitoring hooks & dumps")
    parser.add_argument("--monitor_every", type=int, default=1, help="Accumulate monitor stats every N batches")
    parser.add_argument("--dump_every_epoch", action="store_true", help="Dump monitor stats every epoch")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--save_best", action="store_true")
    args = parser.parse_args()

    cfg = TrainConfig(
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.wd,
        momentum=args.momentum,
        label_smoothing=args.label_smoothing,
        seed=args.seed,
        num_workers=args.num_workers,
        device=args.device,
        monitor=args.monitor,
        monitor_every=args.monitor_every,
        warmup_epochs=args.warmup,
    )

    seed_everything(cfg.seed)

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name.strip() or f"{cfg.model}_cifar100_seed{cfg.seed}_{timestamp}"
    out_dir = os.path.join(args.run_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)

    logger = get_logger(os.path.join(out_dir, "train.log"))
    logger.info(f"Run dir: {out_dir}")
    logger.info(f"Config: {json.dumps(asdict(cfg), indent=2)}")

    # Save config
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    device = cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu"
    logger.info(f"Using device: {device}")

    train_loader, test_loader = build_cifar100_loaders(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=(device.startswith("cuda")),
    )

    model = build_model(cfg.model, num_classes=100).to(device)

    # Optimizer
    optimizer = optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        nesterov=True,
    )

    # Loss
    ce = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    # Monitor
    monitor = None
    if cfg.monitor:
        monitor = Monitor(model, out_dir=out_dir, logger=logger)
        monitor.install()
        logger.info(f"Monitoring enabled. Layers tracked: {len(monitor.tracked_modules)}")

    best_acc = -1.0

    for epoch in range(cfg.epochs):
        t0 = time.time()
        model.train()

        lr_now = cosine_lr(optimizer, cfg.lr, epoch, cfg.epochs, warmup=cfg.warmup_epochs)

        running_loss = 0.0
        correct = 0
        total = 0

        for it, (x, y) in enumerate(train_loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = ce(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()

            if monitor is not None and (it % cfg.monitor_every == 0):
                monitor.step(batch_size=y.size(0))

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        test_stats = evaluate(model, test_loader, device=device)

        dt = time.time() - t0
        logger.info(
            f"Epoch {epoch+1:03d}/{cfg.epochs} | "
            f"lr={lr_now:.5f} | "
            f"train loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"test loss={test_stats['loss']:.4f} acc={test_stats['acc']:.4f} | "
            f"time={dt:.1f}s"
        )

        # Dump monitor stats
        if monitor is not None:
            summary = monitor.summarize(epoch=epoch, lr=lr_now, train_acc=train_acc, test_acc=test_stats["acc"])
            if args.dump_every_epoch:
                monitor.dump_epoch(summary)
            monitor.reset_epoch()

        # Save checkpoints
        ckpt = {
            "epoch": epoch,
            "model": cfg.model,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "cfg": asdict(cfg),
            "test_acc": test_stats["acc"],
        }
        torch.save(ckpt, os.path.join(out_dir, "last.pt"))

        if args.save_best and test_stats["acc"] > best_acc:
            best_acc = test_stats["acc"]
            torch.save(ckpt, os.path.join(out_dir, "best.pt"))
            logger.info(f"New best acc={best_acc:.4f} saved to best.pt")

    if monitor is not None:
        monitor.uninstall()

    logger.info("Done.")


if __name__ == "__main__":
    main()
