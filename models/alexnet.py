
import torch
import torch.nn as nn
from torchvision import models


class ElephantAlexNet(nn.Module):

    def __init__(self, num_classes=2):
        super(ElephantAlexNet, self).__init__()

        # AlexNet architecture
        self.model = models.alexnet(weights=None)

        # Change final layer for African and Asian elephants
        in_features = self.model.classifier[6].in_features

        self.model.classifier[6] = nn.Linear(
            in_features,
            num_classes
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":

    print("=" * 50)
    print("DEEP LEARNING LAB")
    print("ALEXNET MODEL")
    print("=" * 50)

    device = torch.device("cpu")

    model = ElephantAlexNet(num_classes=2).to(device)

    sample = torch.randn(1, 3, 224, 224)

    output = model(sample)

    print("Input Shape:", sample.shape)
    print("Output Shape:", output.shape)
    print("Device:", device)
    print("Classes: African, Asian")
    print("AlexNet model created successfully!")
