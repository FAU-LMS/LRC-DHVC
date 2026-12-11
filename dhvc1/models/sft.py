from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import conv_k3s1


class SFT(nn.Module):
    def __init__(self, channels, cond_channels):
        super().__init__()
        self.gamma = conv_k3s1(cond_channels, channels)
        self.beta = conv_k3s1(cond_channels, channels)
        self.is_sft_block = True
        
    def forward(self, x, cond):
        return self.gamma(cond) * x + self.beta(cond)

class QMapEncoder(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        
    def forward(self, x):
        feature = x
        cond_features = OrderedDict()
        for i, block in enumerate(self.blocks):
            feature = block(feature)
            cond_features[int(feature.shape[2])] = feature
        return cond_features