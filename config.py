from dataclasses import dataclass


@dataclass
class TrainConfig:
    model: str = "resnet18_cifar"
    epochs: int = 200
    batch_size: int = 128
    lr: float = 0.1
    weight_decay: float = 5e-4
    momentum: float = 0.9
    label_smoothing: float = 0.0
    seed: int = 0
    num_workers: int = 4
    device: str = "cuda"

    monitor: bool = True
    monitor_every: int = 1  # accumulate monitor stats every N batches
    warmup_epochs: int = 5
