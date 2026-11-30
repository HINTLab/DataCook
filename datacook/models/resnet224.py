"""High-resolution ResNet-18 with the original 7x7 stem."""

import mlconfig

from .resnet import BasicBlock, _build_resnet


@mlconfig.register
def ResNet18_224(n_channel=3, num_classes=10, pretrained=True):
    return _build_resnet(BasicBlock, [2, 2, 2, 2], n_channel, num_classes,
                         pretrained, name="resnet18", stem_kernel=7)
