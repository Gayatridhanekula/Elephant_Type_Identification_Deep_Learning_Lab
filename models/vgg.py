
# DEEP LEARNING LAB
# Elephant Type Identification
# VGG16 Model using PyTorch

import torch
import torch.nn as nn
from torchvision import models


class ElephantVGG16(nn.Module):

    def __init__(self, num_classes=2):
        super(ElephantVGG16, self).__init__()

        # Create VGG16 architecture
        base_model = models.vgg16(weights=None)

        # Use direct layer names to match the existing checkpoint
        self.features = base_model.features
        self.avgpool = base_model.avgpool
        self.classifier = base_model.classifier

        # Two output classes: African and Asian
        in_features = self.classifier[6].in_features

        self.classifier[6] = nn.Linear(
            in_features,
            num_classes
        )

    def forward(self, x):

        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)

        return x


if __name__ == "__main__":

    model = ElephantVGG16(num_classes=2)

    sample = torch.randn(1, 3, 112, 112)

    with torch.no_grad():
        output = model(sample)

    print("VGG16 MODEL TEST")
    print("Input Shape:", sample.shape)
    print("Output Shape:", output.shape)
    print("VGG16 architecture working successfully!")
