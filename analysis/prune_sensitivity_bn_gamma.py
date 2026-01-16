import argparse
import os
from copy import deepcopy
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from data.cifar100 import build_cifar100_loaders
from models.resnet_cifar import resnet18_cifar
from models.smallcnn import SmallCNN


def build_model(name: str, num_classes: int = 100) -> nn.Module:
    name = name.lower()
    if name in ["resnet18", "resnet18_cifar", "resnet"]:
        return resnet18_cifar(num_classes=num_classes)
    if name in ["smallcnn", "cnn", "small_cnn"]:
        return SmallCNN(num_classes=num_classes)
    raise ValueError(f"Unknown model: {name}")


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: str) -> float:
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / max(1, total)


def bn_layers(model: nn.Module) -> List[Tuple[str, nn.BatchNorm2d]]:
    out = []
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            out.append((name, m))
    return out


def apply_bn_gamma_mask(bn: nn.BatchNorm2d, keep_mask: torch.Tensor):
    """
    keep_mask: [C] bool tensor. False means "prune" (set gamma/beta to 0).
    """
    w = bn.weight.data
    b = bn.bias.data
    w[~keep_mask] = 0.0
    b[~keep_mask] = 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="runs/<run>/best.pt or last.pt")
    parser.add_argument("--model", type=str, default="", help="override model name; if empty uses ckpt['model']")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--layer", type=str, default="", help="BN layer name to prune; empty -> prune all BN layers independently")
    parser.add_argument("--prune_frac", type=float, default=0.3, help="fraction of channels to prune (by |gamma|)")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model_name = args.model.strip() or ckpt.get("model", "resnet18_cifar")

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"

    _, test_loader = build_cifar100_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
    )

    model = build_model(model_name, num_classes=100)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)

    base_acc = evaluate(model, test_loader, device)
    print(f"Base acc: {base_acc:.4f}")

    bns = bn_layers(model)
    if args.layer:
        bns = [(n, m) for (n, m) in bns if n == args.layer]
        assert len(bns) == 1, f"BN layer not found: {args.layer}"

    results = []
    for name, bn in bns:
        # Clone model for isolated test
        m2 = deepcopy(model)
        # Find corresponding BN in cloned model
        bn2 = dict(m2.named_modules())[name]

        gamma = bn2.weight.detach().abs().cpu()
        c = gamma.numel()
        k = int(round(c * args.prune_frac))
        k = max(1, min(c - 1, k))

        # prune smallest |gamma|
        thresh = torch.kthvalue(gamma, k).values.item()
        keep = (gamma > thresh)  # strict > to prune about k channels

        apply_bn_gamma_mask(bn2, keep_mask=keep.to(device))

        acc = evaluate(m2, test_loader, device)
        drop = base_acc - acc
        results.append((name, c, float(keep.float().mean().item()), acc, drop))
        print(f"[{name}] C={c:4d} keep={keep.float().mean().item():.2f} acc={acc:.4f} drop={drop:.4f}")

    # If pruning all BN layers independently, summarize the worst offenders
    if len(results) > 1:
        results.sort(key=lambda x: x[4], reverse=True)  # sort by drop
        print("\nTop-10 most sensitive BN layers (largest acc drop):")
        for r in results[:10]:
            print(f"  {r[0]} | C={r[1]} keep={r[2]:.2f} acc={r[3]:.4f} drop={r[4]:.4f}")


if __name__ == "__main__":
    main()
