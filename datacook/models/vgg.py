"""VGG classifiers adapted to 28x28 inputs.

Adapted from https://github.com/kuangliu/pytorch-cifar.
Copyright (c) 2017 liukuang. See third_party_licenses.txt.
"""

import mlconfig
import torch.nn as nn


# Four reductions leave 1x1 feature maps at the standard MedMNIST resolution.
CONFIGS = {
    'VGG11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512],
    'VGG13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512],
    'VGG16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512],
    'VGG19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512],
}


@mlconfig.register
class VGG(nn.Module):
    def __init__(self, vgg_name, n_channel=3, num_classes=10):
        super().__init__()
        layers = []
        for channels in CONFIGS[vgg_name]:
            if channels == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers.extend([
                    nn.Conv2d(n_channel, channels, kernel_size=3, padding=1),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                ])
                n_channel = channels
        layers.append(nn.AvgPool2d(kernel_size=1, stride=1))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))
