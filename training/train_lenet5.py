
# DEEP LEARNING LAB
# Elephant Type Identification
# LeNet-5 Training using PyTorch

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.lenet5 import LeNet5


# Dataset location
DATASET_PATH = r"C:\Users\Gayatri\Downloads\archive\dataset"

# Training settings
IMAGE_SIZE = 32
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001

device = torch.device("cpu")
torch.set_num_threads(2)


def train_lenet5():

    print("=" * 50)
    print("DEEP LEARNING LAB")
    print("LeNet-5 ELEPHANT TRAINING")
    print("=" * 50)

    # Image transformations for LeNet-5
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    test_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # Load datasets
    train_dataset = datasets.ImageFolder(
        root=DATASET_PATH + r"\train",
        transform=train_transform
    )

    test_dataset = datasets.ImageFolder(
        root=DATASET_PATH + r"\test",
        transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("\nClass Mapping:", train_dataset.class_to_idx)
    print("Training Images:", len(train_dataset))
    print("Testing Images:", len(test_dataset))
    print("Image Size:", IMAGE_SIZE)

    # Create LeNet-5 model
    model = LeNet5(num_classes=2).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    train_losses = []
    train_accuracies = []
    test_accuracies = []

    # Training
    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(outputs, dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

        epoch_loss = running_loss / total
        train_accuracy = 100 * correct / total

        # Testing
        model.eval()

        test_correct = 0
        test_total = 0

        with torch.no_grad():

            for images, labels in test_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                predictions = torch.argmax(outputs, dim=1)

                test_total += labels.size(0)
                test_correct += (
                    predictions == labels
                ).sum().item()

        test_accuracy = 100 * test_correct / test_total

        train_losses.append(epoch_loss)
        train_accuracies.append(train_accuracy)
        test_accuracies.append(test_accuracy)

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
        print(f"Training Loss: {epoch_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy:.2f}%")
        print(f"Testing Accuracy: {test_accuracy:.2f}%")

    # Save trained model
    model_path = PROJECT_ROOT / "models" / "lenet5_elephant.pth"

    torch.save(model.state_dict(), model_path)

    print("\nLeNet-5 model saved successfully!")
    print("Model Location:", model_path)

    print(
        "\nFinal Testing Accuracy:",
        f"{test_accuracies[-1]:.2f}%"
    )

    # Generate training graphs
    epochs = range(1, EPOCHS + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, marker="o")
    plt.title("LeNet-5 Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(
        epochs, train_accuracies,
        marker="o", label="Training Accuracy"
    )
    plt.plot(
        epochs, test_accuracies,
        marker="o", label="Testing Accuracy"
    )
    plt.title("LeNet-5 Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    graph_path = PROJECT_ROOT / "lenet5_training_graph.png"
    plt.savefig(graph_path)

    print("\nTraining graph saved:", graph_path)

    plt.show()

    print("\nLeNet-5 training completed successfully!")


if __name__ == "__main__":
    train_lenet5()
