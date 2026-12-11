import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import DepthConvBlock4, subpel_conv1x1

class UNetMasker(nn.Module):
    def __init__(self, channels=16, inplace=False):
        super().__init__()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.depth = 4

        self.conv = nn.ModuleList([DepthConvBlock4(3 if i==0 else channels, channels, inplace=inplace) for i in range(self.depth+1)])
        self.up = nn.ModuleList([subpel_conv1x1(channels if i==self.depth-1 else 2*channels, channels, 2) for i in range(self.depth)])
        self.out = DepthConvBlock4(2*channels, 1, inplace=inplace)

    def forward(self, x):
        skips = (self.depth+1) * [None]
        for i in range(self.depth+1):
            x = self.conv[i](x)
            skips[i] = x
            x = self.max_pool(x)
        x = None
        for i in range(self.depth, -1, -1):
            if x is not None:
                x = torch.cat([x, skips[i]], dim=1)
            else:
                x = skips[i]
            if i > 0:
                x = self.up[i-1](x)
        return F.sigmoid(self.out(x))