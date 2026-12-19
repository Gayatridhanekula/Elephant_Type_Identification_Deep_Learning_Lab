
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.alexnet import ElephantAlexNet
from utils.pytorch_dataset import get_data_loaders


# Training settings
EPOCHS = 5
LEARNING_RATE = 0.0001

device = torch.device("cpu")
torch.set_num_threads(2)


def train_model():

    print("=" * 55)
    print("DEEP LEARNING LAB")
    print("ELEPHANT ALEXNET TRAINING")
    print("=" * 55)

    # Load dataset
    train_loader, test_loader = get_data_loaders()

    print("\nTraining Images:", len(train_loader.dataset))
    print("Testing Images:", len(test_loader.dataset))
    print("Classes:", train_loader.dataset.classes)
    print("Device:", device)

    # Create model
    model = ElephantAlexNet(num_classes=2).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    train_losses = []
    train_accuracies = []
    test_accuracies = []

    # Training loop
    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            # AlexNet expects 224 x 224 images
            if images.shape[-2:] != (224, 224):
                images = F.interpolate(
                    images,
                    size=(224, 224),
                    mode="bilinear",
                    align_corners=False
                )

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

            predicted = torch.argmax(outputs, dim=1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / total
        epoch_accuracy = 100 * correct / total

        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_accuracy)

        # Testing
        model.eval()

        test_correct = 0
        test_total = 0

        with torch.no_grad():

            for images, labels in test_loader:

                images = images.to(device)
                labels = labels.to(device)

                if images.shape[-2:] != (224, 224):
                    images = F.interpolate(
                        images,
                        size=(224, 224),
                        mode="bilinear",
                        align_corners=False
                    )

                outputs = model(images)
                predicted = torch.argmax(outputs, dim=1)

                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()

        test_accuracy = 100 * test_correct / test_total
        test_accuracies.append(test_accuracy)

        # Live epoch output
        print("\nEpoch [{}/{}]".format(epoch + 1, EPOCHS))
        print("Training Loss: {:.4f}".format(epoch_loss))
        print("Training Accuracy: {:.2f}%".format(epoch_accuracy))
        print("Testing Accuracy: {:.2f}%".format(test_accuracy))

    # Save model without overwriting the earlier checkpoint
    model_path = PROJECT_ROOT / "models" / "alexnet_trained.pth"

    torch.save(model.state_dict(), model_path)

    print("\nAlexNet model saved successfully!")
    print("Model Location:", model_path)

    print(
        "\nFinal Testing Accuracy: {:.2f}%".format(
            test_accuracies[-1]
        )
    )

    # Training graphs
    epochs = range(1, EPOCHS + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, marker="o")
    plt.title("AlexNet Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accuracies, marker="o", label="Training Accuracy")
    plt.plot(epochs, test_accuracies, marker="o", label="Testing Accuracy")
    plt.title("AlexNet Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    graph_path = PROJECT_ROOT / "alexnet_training_graph.png"
    plt.savefig(graph_path)

    print("\nTraining graph saved at:", graph_path)

    plt.show()

    print("\nAlexNet training completed successfully!")


if __name__ == "__main__":
    train_model()
