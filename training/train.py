
# DEEP LEARNING LAB
# Elephant Type Identification
# CNN Training using PyTorch

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib.pyplot as plt

# Add project folder to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn import ElephantCNN
from utils.pytorch_dataset import get_data_loaders


# Training settings
EPOCHS = 5
LEARNING_RATE = 0.001

# Use CPU
device = torch.device("cpu")

torch.set_num_threads(2)


def train_model():

    print("=" * 50)
    print("DEEP LEARNING LAB")
    print("ELEPHANT CNN TRAINING")
    print("=" * 50)

    # Load elephant dataset
    train_loader, test_loader = get_data_loaders()

    print("\nTraining Images:", len(train_loader.dataset))
    print("Testing Images:", len(test_loader.dataset))
    print("Device:", device)

    # Create CNN model
    model = ElephantCNN(num_classes=2).to(device)

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Store training results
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

            # Clear previous gradients
            optimizer.zero_grad()

            # Forward propagation
            outputs = model(images)

            # Calculate loss
            loss = criterion(outputs, labels)

            # Backpropagation
            loss.backward()

            # Update model weights
            optimizer.step()

            running_loss += loss.item() * images.size(0)

            # Calculate training accuracy
            _, predicted = torch.max(outputs.data, 1)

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

                outputs = model(images)

                _, predicted = torch.max(outputs, 1)

                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()

        test_accuracy = 100 * test_correct / test_total
        test_accuracies.append(test_accuracy)

        # Display live epoch results
        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
        print(f"Training Loss: {epoch_loss:.4f}")
        print(f"Training Accuracy: {epoch_accuracy:.2f}%")
        print(f"Testing Accuracy: {test_accuracy:.2f}%")

    # Save trained model
    model_path = PROJECT_ROOT / "models" / "elephant_cnn.pth"

    torch.save(model.state_dict(), model_path)

    print("\nTrained model saved successfully!")
    print("Model Location:", model_path)

    # Display final testing accuracy
    print("\nFinal Testing Accuracy:", f"{test_accuracies[-1]:.2f}%")

    # Generate training graphs
    epochs = range(1, EPOCHS + 1)

    plt.figure(figsize=(12, 5))

    # Loss graph
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, marker="o")
    plt.title("CNN Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)

    # Accuracy graph
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accuracies, marker="o", label="Training Accuracy")
    plt.plot(epochs, test_accuracies, marker="o", label="Testing Accuracy")
    plt.title("CNN Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    graph_path = PROJECT_ROOT / "cnn_training_graph.png"
    plt.savefig(graph_path)

    print("\nTraining graph saved at:", graph_path)

    plt.show()

    print("\nCNN training completed successfully!")


if __name__ == "__main__":
    train_model()
