
# ============================================================
# MNIST HANDWRITTEN DIGIT CLASSIFICATION
# DEEP LEARNING LAB - PYTORCH
# MODEL ARCHITECTURES
# ============================================================

import torch
import torch.nn as nn


# ============================================================
# 1. MULTILAYER PERCEPTRON (MLP)
# ============================================================

class MNIST_MLP(nn.Module):

    def __init__(self, num_classes=10):

        super(MNIST_MLP, self).__init__()

        self.flatten = nn.Flatten()

        self.network = nn.Sequential(

            # Input: 28 x 28 = 784
            nn.Linear(784, 512),
            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(512, 256),
            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        x = self.flatten(x)

        output = self.network(x)

        return output


# ============================================================
# 2. CONVOLUTIONAL NEURAL NETWORK (CNN)
# ============================================================

class MNIST_CNN(nn.Module):

    def __init__(self, num_classes=10):

        super(MNIST_CNN, self).__init__()

        # Convolution layers
        self.features = nn.Sequential(

            # Input: 1 x 28 x 28
            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2),

            # Feature maps: 32 x 14 x 14
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(kernel_size=2)

            # Feature maps: 64 x 7 x 7
        )

        # Fully connected layers
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(64 * 7 * 7, 128),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        output = self.classifier(x)

        return output


# ============================================================
# 3. MODEL TEST
# ============================================================

if __name__ == "__main__":

    device = torch.device("cpu")

    mlp = MNIST_MLP(num_classes=10).to(device)

    cnn = MNIST_CNN(num_classes=10).to(device)

    sample = torch.randn(4, 1, 28, 28).to(device)

    mlp_output = mlp(sample)

    cnn_output = cnn(sample)

    print("=" * 55)
    print("MNIST MODEL ARCHITECTURE VERIFICATION")
    print("=" * 55)

    print("\nInput Shape:", tuple(sample.shape))

    print("\nMLP MODEL")
    print("Output Shape:", tuple(mlp_output.shape))
    print("Parameters:", sum(p.numel() for p in mlp.parameters()))

    print("\nCNN MODEL")
    print("Output Shape:", tuple(cnn_output.shape))
    print("Parameters:", sum(p.numel() for p in cnn.parameters()))

    print("\nDevice:", device)
    print("Number of Classes: 10")
    print("Classes: Digits 0 to 9")

    print("\nBoth MNIST models created successfully!")

    print("=" * 55)
