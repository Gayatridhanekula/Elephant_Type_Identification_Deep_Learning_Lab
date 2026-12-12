
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from model import MNIST_CNN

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

for folder in [DATA_DIR, CHECKPOINT_DIR, GRAPH_DIR, RESULT_DIR]:
    os.makedirs(folder, exist_ok=True)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

print("=" * 60)
print("MNIST CNN TRAINING")
print("=" * 60)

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

print("Training Images:", len(train_dataset))
print("Testing Images:", len(test_dataset))
print("Device:", DEVICE)

model = MNIST_CNN(num_classes=10).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)


def evaluate_model(model, loader):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            predictions = torch.argmax(outputs, dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    average_loss = total_loss / len(loader)
    accuracy = 100.0 * correct / total

    return average_loss, accuracy


train_losses = []
train_accuracies = []
test_losses = []
test_accuracies = []

best_accuracy = 0.0
checkpoint_path = os.path.join(
    CHECKPOINT_DIR,
    "mnist_cnn.pth"
)

for epoch in range(EPOCHS):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    print("\nEpoch [{}/{}]".format(epoch + 1, EPOCHS))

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
        total += labels.size(0)
        correct += (predictions == labels).sum().item()

        if (batch_index + 1) % 200 == 0:
            print(
                "Batch [{}/{}] Loss: {:.4f}".format(
                    batch_index + 1,
                    len(train_loader),
                    loss.item()
                )
            )

    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = 100.0 * correct / total

    test_loss, test_accuracy = evaluate_model(
        model,
        test_loader
    )

    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_accuracy)
    test_losses.append(test_loss)
    test_accuracies.append(test_accuracy)

    print("Training Loss: {:.4f}".format(epoch_loss))
    print("Training Accuracy: {:.2f}%".format(epoch_accuracy))
    print("Test Loss: {:.4f}".format(test_loss))
    print("Test Accuracy: {:.2f}%".format(test_accuracy))

    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy

        torch.save(
            model.state_dict(),
            checkpoint_path
        )

        print("BEST CNN CHECKPOINT SAVED!")


history = {
    "train_losses": train_losses,
    "train_accuracies": train_accuracies,
    "test_losses": test_losses,
    "test_accuracies": test_accuracies
}

history_path = os.path.join(
    RESULT_DIR,
    "cnn_training_history.pt"
)

torch.save(history, history_path)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(range(1, EPOCHS + 1), train_losses, marker="o", label="Training")
plt.plot(range(1, EPOCHS + 1), test_losses, marker="o", label="Testing")
plt.title("MNIST CNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(range(1, EPOCHS + 1), train_accuracies, marker="o", label="Training")
plt.plot(range(1, EPOCHS + 1), test_accuracies, marker="o", label="Testing")
plt.title("MNIST CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True)

plt.tight_layout()

graph_path = os.path.join(
    GRAPH_DIR,
    "mnist_cnn_training_graph.png"
)

plt.savefig(graph_path, dpi=300)
plt.close()

print("\n" + "=" * 60)
print("MNIST CNN TRAINING FINISHED SUCCESSFULLY!")
print("=" * 60)

print("Best Test Accuracy: {:.2f}%".format(best_accuracy))
print("Checkpoint:", checkpoint_path)
print("Training History:", history_path)
print("Training Graph:", graph_path)
