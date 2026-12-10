
# DEEP LEARNING LAB
# Elephant Type Identification
# CNN Model using PyTorch

import torch
import torch.nn as nn


class ElephantCNN(nn.Module):

    def __init__(self, num_classes=2):
        super(ElephantCNN, self).__init__()

        self.features = nn.Sequential(

            # Convolution Block 1
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolution Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolution Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Fixed feature size
            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":

    print("DEEP LEARNING LAB")
    print("ELEPHANT CNN MODEL")

    model = ElephantCNN()

    sample = torch.randn(1, 3, 224, 224)
    output = model(sample)

    print("Input Shape:", sample.shape)
    print("Output Shape:", output.shape)
    print("CNN model execution completed!")
