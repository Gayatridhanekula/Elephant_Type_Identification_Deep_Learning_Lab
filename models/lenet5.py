
# DEEP LEARNING LAB
# Elephant Type Identification
# LeNet-5 CNN Architecture using PyTorch

import torch
import torch.nn as nn


class LeNet5(nn.Module):

    def __init__(self, num_classes=2):
        super(LeNet5, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),

            nn.Conv2d(6, 16, kernel_size=5),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2)
        )

        # Convert feature maps to 5 x 5
        # Supports both 32x32 and 224x224 input images
        self.adaptive_pool = nn.AdaptiveAvgPool2d((5, 5))

        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),
            nn.Tanh(),

            nn.Linear(120, 84),
            nn.Tanh(),

            nn.Linear(84, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.adaptive_pool(x)

        x = torch.flatten(x, 1)

        x = self.classifier(x)

        return x


if __name__ == "__main__":

    print("======================================")
    print("          DEEP LEARNING LAB")
    print("          LeNet-5 CNN MODEL")
    print("======================================")

    model = LeNet5(num_classes=2)

    # Test with 32x32 input
    sample_input = torch.randn(1, 3, 32, 32)
    output = model(sample_input)

    print("\n32x32 Input Shape:", sample_input.shape)
    print("32x32 Output Shape:", output.shape)

    # Test with 224x224 input
    sample_input = torch.randn(1, 3, 224, 224)
    output = model(sample_input)

    print("\n224x224 Input Shape:", sample_input.shape)
    print("224x224 Output Shape:", output.shape)

    print("\nLeNet-5 model execution completed!")

