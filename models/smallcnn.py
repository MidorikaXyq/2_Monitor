import torch
import torch.nn as nn


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class SmallCNN(nn.Module):
    """
    A small, mainstream-ish CNN baseline (conv-bn-relu blocks + global avg pool).
    Enough capacity to fit CIFAR-100 but also likely to exhibit redundancy/dead channels.
    """
    def __init__(self, num_classes=100, width=64):
        super().__init__()
        c1 = width
        c2 = width
        c3 = width * 2
        c4 = width * 2
        c5 = width * 4
        c6 = width * 4

        self.stem = ConvBNReLU(3, c1, 3, 1, 1)

        self.block1 = nn.Sequential(
            ConvBNReLU(c1, c2, 3, 1, 1),
            nn.MaxPool2d(2),  # 16x16
        )
        self.block2 = nn.Sequential(
            ConvBNReLU(c2, c3, 3, 1, 1),
            ConvBNReLU(c3, c4, 3, 1, 1),
            nn.MaxPool2d(2),  # 8x8
        )
        self.block3 = nn.Sequential(
            ConvBNReLU(c4, c5, 3, 1, 1),
            ConvBNReLU(c5, c6, 3, 1, 1),
            nn.MaxPool2d(2),  # 4x4
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(1),
            nn.Linear(c6, num_classes),
        )

        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.head(x)
        return x
