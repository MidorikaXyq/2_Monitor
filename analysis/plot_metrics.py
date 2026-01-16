import argparse
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import torch


def load_epochs(monitor_dir: str) -> List[dict]:
    pts = []
    for fn in sorted(os.listdir(monitor_dir)):
        if fn.startswith("epoch_") and fn.endswith(".pt"):
            pts.append(os.path.join(monitor_dir, fn))
    data = [torch.load(p, map_location="cpu") for p in pts]
    return data


def pick_layers(summary: dict, pattern: str, max_layers: int = 12) -> List[str]:
    import re
    rgx = re.compile(pattern)
    layers = [k for k in summary["layers"].keys() if rgx.search(k)]
    layers.sort()
    return layers[:max_layers]


def layer_dead_frac(summary: dict, layer: str) -> float:
    d = summary["layers"][layer]
    act_sq = d["act_sq_mean"]
    if not torch.is_tensor(act_sq) or act_sq.numel() == 0:
        return 0.0
    return float((act_sq < 1e-6).float().mean().item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=True, help="e.g., runs/<run_name>")
    parser.add_argument("--layer_pattern", type=str, default=r"layer[1-4]\..*relu$|relu$", help="regex over ReLU module names")
    parser.add_argument("--max_layers", type=int, default=12)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    monitor_dir = os.path.join(args.run_dir, "monitor")
    data = load_epochs(monitor_dir)
    assert len(data) > 0, f"No epoch_*.pt found in {monitor_dir}"

    epochs = [d["epoch"] for d in data]
    train_acc = [d["train_acc"] for d in data]
    test_acc = [d["test_acc"] for d in data]

    # Plot acc
    plt.figure()
    plt.plot([e + 1 for e in epochs], train_acc, label="train_acc")
    plt.plot([e + 1 for e in epochs], test_acc, label="test_acc")
    plt.xlabel("epoch")
    plt.ylabel("acc")
    plt.legend()
    plt.title("Accuracy")
    if args.out:
        plt.savefig(os.path.join(args.out, "acc.png"), dpi=150, bbox_inches="tight")
    else:
        plt.show()

    # Pick layers for dead_frac curves
    layers = pick_layers(data[-1], args.layer_pattern, max_layers=args.max_layers)
    if len(layers) == 0:
        print("No layers matched pattern. Try --layer_pattern 'relu' or check names in latest.pt")
        return

    plt.figure()
    for layer in layers:
        ys = [layer_dead_frac(d, layer) for d in data]
        plt.plot([e + 1 for e in epochs], ys, label=layer)
    plt.xlabel("epoch")
    plt.ylabel("dead_frac (act_sq_mean < 1e-6)")
    plt.legend(fontsize=7)
    plt.title("Per-layer dead channel fraction (proxy)")
    if args.out:
        plt.savefig(os.path.join(args.out, "dead_frac.png"), dpi=150, bbox_inches="tight")
    else:
        plt.show()

    # Histogram for one epoch (latest) of act_sq_mean across a chosen layer
    layer0 = layers[0]
    act_sq = data[-1]["layers"][layer0]["act_sq_mean"]
    plt.figure()
    plt.hist(act_sq.numpy(), bins=50)
    plt.xlabel("act_sq_mean")
    plt.ylabel("count")
    plt.title(f"Channel activation energy histogram @ layer={layer0} (epoch {epochs[-1]+1})")
    if args.out:
        plt.savefig(os.path.join(args.out, "act_sq_hist.png"), dpi=150, bbox_inches="tight")
    else:
        plt.show()


if __name__ == "__main__":
    main()
