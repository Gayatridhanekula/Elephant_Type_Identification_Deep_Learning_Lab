
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from resnet.resnet18 import ElephantResNet18
from utils.pytorch_dataset import get_data_loaders

EPOCHS = 3
LEARNING_RATE = 0.0001
IMAGE_SIZE = 112

device = torch.device("cpu")
torch.set_num_threads(2)


def train_model():

    print("=" * 55)
    print("DEEP LEARNING LAB")
    print("ELEPHANT RESNET18 TRAINING")
    print("=" * 55)

    train_loader, test_loader = get_data_loaders()

    print("Training Images:", len(train_loader.dataset))
    print("Testing Images:", len(test_loader.dataset))
    print("Classes:", train_loader.dataset.classes)
    print("Device:", device)
    print("Image Size:", IMAGE_SIZE)

    model = ElephantResNet18(num_classes=2).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_losses = []
    train_accuracies = []
    test_accuracies = []

    for epoch in range(EPOCHS):

        print("\nStarting Epoch {}/{}".format(epoch + 1, EPOCHS),
              flush=True)

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        total_batches = len(train_loader)

        for batch_index, (images, labels) in enumerate(train_loader):

            images = images.to(device)
            labels = labels.to(device)

            images = F.interpolate(
                images,
                size=(IMAGE_SIZE, IMAGE_SIZE),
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

            print(
                "Epoch [{}/{}] Batch [{}/{}] Loss: {:.4f}".format(
                    epoch + 1,
                    EPOCHS,
                    batch_index + 1,
                    total_batches,
                    loss.item()
                ),
                flush=True
            )

        epoch_loss = running_loss / total
        epoch_accuracy = 100 * correct / total

        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_accuracy)

        model.eval()

        test_correct = 0
        test_total = 0

        print("Evaluating testing images...", flush=True)

        with torch.no_grad():

            for images, labels in test_loader:

                images = images.to(device)
                labels = labels.to(device)

                images = F.interpolate(
                    images,
                    size=(IMAGE_SIZE, IMAGE_SIZE),
                    mode="bilinear",
                    align_corners=False
                )

                outputs = model(images)
                predicted = torch.argmax(outputs, dim=1)

                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()

        test_accuracy = 100 * test_correct / test_total

        test_accuracies.append(test_accuracy)

        print("\nEpoch [{}/{}] Completed".format(epoch + 1, EPOCHS))
        print("Training Loss: {:.4f}".format(epoch_loss))
        print("Training Accuracy: {:.2f}%".format(epoch_accuracy))
        print("Testing Accuracy: {:.2f}%".format(test_accuracy))

    model_path = PROJECT_ROOT / "resnet" / "resnet18_trained.pth"

    torch.save(model.state_dict(), model_path)

    print("\nResNet18 model saved successfully!")
    print("Model Location:", model_path)

    print(
        "Final Testing Accuracy: {:.2f}%".format(
            test_accuracies[-1]
        )
    )

    epochs = range(1, EPOCHS + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, marker="o")
    plt.title("ResNet18 Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accuracies, marker="o",
             label="Training Accuracy")
    plt.plot(epochs, test_accuracies, marker="o",
             label="Testing Accuracy")
    plt.title("ResNet18 Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    graph_path = PROJECT_ROOT / "resnet18_training_graph.png"
    plt.savefig(graph_path)

    print("Training graph saved at:", graph_path)

    plt.show()

    print("\nRESNET18 TRAINING COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    train_model()
