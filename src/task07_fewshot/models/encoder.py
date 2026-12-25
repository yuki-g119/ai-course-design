import torch.nn as nn

class Encoder(nn.Module):
    """Conv-4 + GroupNorm，无跨任务运行均值或查询批次统计。"""
    def __init__(self, channels=32):
        super().__init__()
        layers = []
        for input_channels in [1, channels, channels, channels]:
            layers.extend([nn.Conv2d(input_channels, channels, 3, padding=1),
                           nn.GroupNorm(4, channels), nn.ReLU(), nn.MaxPool2d(2)])
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x).flatten(1)
