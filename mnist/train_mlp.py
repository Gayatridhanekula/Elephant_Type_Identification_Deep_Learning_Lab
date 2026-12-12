
# ============================================================
# MNIST HANDWRITTEN DIGIT CLASSIFICATION
# MULTILAYER PERCEPTRON TRAINING
# PYTORCH DEEP LEARNING LAB
# ============================================================

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Allow importing model.py from this directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import MNIST_MLP


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
GRAPH_DIR = os.path.join(BASE_DIR, "graphs")
RESULT_DIR = os.path.join(BASE_DIR, "results")

BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

torch.manual_seed(42)
torch.set_num_threads(2)


# ============================================================
# CREATE DIRECTORIES
# ============================================================

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# LOAD MNIST DATASET
# ============================================================

print("=" * 65)
print("MNIST MLP TRAINING")
print("=" * 65)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

print("\nDownloading / Loading MNIST dataset...")

train_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=transform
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

print("\nDATASET INFORMATION")
print("Training Images:", len(train_dataset))
print("Testing Images:", len(test_dataset))
print("Batch Size:", BATCH_SIZE)
print("Training Batches:", len(train_loader))
print("Testing Batches:", len(test_loader))


# ============================================================
# INITIALIZE MODEL
# ============================================================

model = MNIST_MLP(num_classes=10).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nMODEL INFORMATION")
print("Model: MNIST MLP")
print("Device:", DEVICE)
print("Optimizer: Adam")
print("Loss Function: CrossEntropyLoss")
print("Epochs:", EPOCHS)
print("Learning Rate:", LEARNING_RATE)


# ============================================================
# TRAINING AND EVALUATION FUNCTION
# ============================================================

def evaluate_model(model, loader):

    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = torch.argmax(outputs, dim=1)

            total_loss += loss.item()

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    average_loss = total_loss / len(loader)

    accuracy = 100.0 * correct / total

    return average_loss, accuracy


# ============================================================
# TRAINING LOOP
# ============================================================

train_losses = []
train_accuracies = []
test_losses = []
test_accuracies = []

best_accuracy = 0.0

CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR,
    "mnist_mlp.pth"
)

print("\nSTARTING MLP TRAINING")
print("=" * 65)

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

        if (batch_index + 1) % 200 == 0:

            print(
                "Epoch [{}/{}] Batch [{}/{}] Loss: {:.4f}".format(
                    epoch + 1,
                    EPOCHS,
                    batch_index + 1,
                    len(train_loader),
                    loss.item()
                )
            )

    train_loss = running_loss / len(train_loader)

    train_accuracy = 100.0 * correct / total

    test_loss, test_accuracy = evaluate_model(
        model,
        test_loader
    )

    train_losses.append(train_loss)
    train_accuracies.append(train_accuracy)

    test_losses.append(test_loss)
    test_accuracies.append(test_accuracy)

    print("\nEPOCH [{}/{}]".format(epoch + 1, EPOCHS))

    print("Training Loss: {:.4f}".format(train_loss))

    print("Training Accuracy: {:.2f}%".format(train_accuracy))

    print("Testing Loss: {:.4f}".format(test_loss))

    print("Testing Accuracy: {:.2f}%".format(test_accuracy))

    print("-" * 65)

    if test_accuracy > best_accuracy:

        best_accuracy = test_accuracy

        torch.save(
            model.state_dict(),
            CHECKPOINT_PATH
        )

        print("BEST MLP CHECKPOINT SAVED!")


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_path = os.path.join(
    RESULT_DIR,
    "mlp_training_history.pt"
)

torch.save(
    {
        "train_losses": train_losses,
        "train_accuracies": train_accuracies,
        "test_losses": test_losses,
        "test_accuracies": test_accuracies,
        "best_accuracy": best_accuracy
    },
    history_path
)


# ============================================================
# GENERATE TRAINING GRAPHS
# ============================================================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(
    range(1, EPOCHS + 1),
    train_losses,
    marker="o",
    label="Training Loss"
)

plt.plot(
    range(1, EPOCHS + 1),
    test_losses,
    marker="s",
    label="Testing Loss"
)

plt.title("MNIST MLP Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)


plt.subplot(1, 2, 2)

plt.plot(
    range(1, EPOCHS + 1),
    train_accuracies,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    range(1, EPOCHS + 1),
    test_accuracies,
    marker="s",
    label="Testing Accuracy"
)

plt.title("MNIST MLP Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

plt.tight_layout()

GRAPH_PATH = os.path.join(
    GRAPH_DIR,
    "mnist_mlp_training_graph.png"
)

plt.savefig(GRAPH_PATH, dpi=150)

plt.close()


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("MNIST MLP TRAINING COMPLETED")
print("=" * 65)

print("Best Testing Accuracy: {:.2f}%".format(best_accuracy))

print("Checkpoint:", CHECKPOINT_PATH)

print("Training History:", history_path)

print("Training Graph:", GRAPH_PATH)

print("\nMLP TRAINING FINISHED SUCCESSFULLY!")
