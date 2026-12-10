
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

        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),
            nn.Tanh(),

            nn.Linear(120, 84),
            nn.Tanh(),

            nn.Linear(84, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


if __name__ == "__main__":

    print("======================================")
    print("          DEEP LEARNING LAB")
    print("          LeNet-5 CNN MODEL")
    print("======================================")

    model = LeNet5(num_classes=2)

    # Create one sample image of size 32 x 32
    sample_input = torch.randn(1, 3, 32, 32)

    # Pass the sample image through the model
    output = model(sample_input)

    print("PyTorch Version:", torch.__version__)
    print("\nModel Architecture:")
    print(model)

    print("\nInput Shape:", sample_input.shape)
    print("Output Shape:", output.shape)

    print("\nLeNet-5 model execution completed!")
