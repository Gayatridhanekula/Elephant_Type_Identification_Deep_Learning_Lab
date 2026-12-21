
import torch
import torch.nn as nn
from torchvision import models


class ElephantResNet18(nn.Module):

    def __init__(self, num_classes=2):
        super(ElephantResNet18, self).__init__()

        self.model = models.resnet18(weights=None)

        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":

    print("=" * 50)
    print("DEEP LEARNING LAB")
    print("RESNET18 MODEL")
    print("=" * 50)

    device = torch.device("cpu")

    model = ElephantResNet18(num_classes=2).to(device)

    sample = torch.randn(1, 3, 224, 224)

    output = model(sample)

    print("Input Shape:", sample.shape)
    print("Output Shape:", output.shape)
    print("Device:", device)
    print("Classes: African, Asian")
    print("ResNet18 model created successfully!")
