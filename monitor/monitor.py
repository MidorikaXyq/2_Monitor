from __future__ import annotations
import os
import re
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from monitor.hooks import collect_named_modules, install_activation_and_grad_hooks, is_tracked_activation_module
from monitor.metrics import BNGammaStats, ChannelStats


class Monitor:
    """
    Tracks:
      - Per tracked activation (ReLU output): act_abs_mean, act_sq_mean, act_zero_frac, grad_sq_mean per channel
      - Per BN2d: gamma abs stats
    Dumps:
      - runs/<run>/monitor/epoch_XXX.pt
    """
    def __init__(self, model: nn.Module, out_dir: str, logger=None):
        self.model = model
        self.out_dir = out_dir
        self.logger = logger

        self.monitor_dir = os.path.join(out_dir, "monitor")
        os.makedirs(self.monitor_dir, exist_ok=True)

        self.stats: Dict[str, ChannelStats] = {}
        self.handles = []

        self.tracked_modules: List[Tuple[str, nn.Module]] = []
        self._steps = 0
        self._seen = 0

    def _log(self, msg: str):
        if self.logger is not None:
            self.logger.info(msg)
        else:
            print(msg)

    def install(self):
        named = collect_named_modules(self.model)

        # Track all ReLU modules
        tracked = []
        for name, m in named.items():
            if name == "":
                continue
            if is_tracked_activation_module(m):
                tracked.append((name, m))

        # Deterministic order
        tracked.sort(key=lambda x: x[0])
        self.tracked_modules = tracked

        self.handles = install_activation_and_grad_hooks(self.model, self.stats, self.tracked_modules)
        self._log(f"[Monitor] Installed hooks on {len(self.tracked_modules)} ReLU modules.")

    def uninstall(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        self._log("[Monitor] Uninstalled hooks.")

    def step(self, batch_size: int):
        self._steps += 1
        self._seen += int(batch_size)

    def reset_epoch(self):
        # Keep allocations but reset accumulators (cheap).
        for k in list(self.stats.keys()):
            c = self.stats[k].act_abs_sum.numel()
            self.stats[k] = ChannelStats.create(num_channels=c)

    def summarize(self, epoch: int, lr: float, train_acc: float, test_acc: float) -> dict:
        # Summarize activation+grad stats
        layer_summaries = {}
        for name, st in self.stats.items():
            s = st.summarize()
            # Store tensors as CPU float tensors (torch.save friendly)
            layer_summaries[name] = {
                "count": s["count"],
                "act_abs_mean": s["act_abs_mean"],
                "act_sq_mean": s["act_sq_mean"],
                "act_zero_frac": s["act_zero_frac"],
                "grad_sq_mean": s["grad_sq_mean"],
            }

        # BN gamma stats
        bn_summaries = {}
        for name, m in self.model.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                bn_summaries[name] = BNGammaStats.from_bn(m.weight).to_dict()

        # A couple global health indicators (optional but handy)
        # - fraction of "nearly-dead" channels per layer by act_sq_mean
        dead_indicators = {}
        for lname, d in layer_summaries.items():
            act_sq = d["act_sq_mean"]
            if torch.is_tensor(act_sq) and act_sq.numel() > 0:
                # threshold chosen to be tiny; you can tune later
                frac_dead = float((act_sq < 1e-6).float().mean().item())
                dead_indicators[lname] = frac_dead

        summary = {
            "epoch": epoch,
            "steps_seen": self._steps,
            "samples_seen": self._seen,
            "lr": float(lr),
            "train_acc": float(train_acc),
            "test_acc": float(test_acc),
            "layers": layer_summaries,
            "bn": bn_summaries,
            "dead_frac_by_layer": dead_indicators,
        }
        return summary

    def dump_epoch(self, summary: dict):
        path = os.path.join(self.monitor_dir, f"epoch_{summary['epoch']:03d}.pt")
        torch.save(summary, path)
        # Also keep a rolling "latest"
        torch.save(summary, os.path.join(self.monitor_dir, "latest.pt"))

        # Quick textual highlight: top-5 layers with most dead channels
        dead = summary.get("dead_frac_by_layer", {})
        if dead:
            top = sorted(dead.items(), key=lambda kv: kv[1], reverse=True)[:5]
            msg = " | ".join([f"{k}: {v:.2f}" for k, v in top])
            self._log(f"[Monitor] dead_frac top5: {msg}")
