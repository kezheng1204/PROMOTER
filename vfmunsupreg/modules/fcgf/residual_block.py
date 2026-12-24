import MinkowskiEngine as ME
import MinkowskiEngine.MinkowskiFunctional as MEF
from torch import nn

from .common import get_norm


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, bn_momentum, D):
        super().__init__()
        self.conv1 = ME.MinkowskiConvolution(in_channels, out_channels, kernel_size=3, dimension=D)
        self.norm1 = get_norm(out_channels, bn_momentum)
        self.conv2 = ME.MinkowskiConvolution(out_channels, out_channels, kernel_size=3, dimension=D)
        self.norm2 = get_norm(out_channels, bn_momentum)

    def forward(self, x):
        out = MEF.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return MEF.relu(out + x)
