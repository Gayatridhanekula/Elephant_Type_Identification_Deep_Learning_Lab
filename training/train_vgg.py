
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.vgg import ElephantVGG16
from utils.pytorch_dataset import get_data_loaders


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cpu")

EPOCHS = 3
LEARNING_RATE = 0.00001
NUM_CLASSES = 2
IMAGE_SIZE = 112

MODEL_PATH = PROJECT_ROOT / "models" / "vgg16_trained.pth"

GRAPH_DIR = PROJECT_ROOT / "training" / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

GRAPH_PATH = GRAPH_DIR / "vgg16_training_graph.png"

torch.set_num_threads(2)


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

print("\n======================================")
print("       VGG16 ELEPHANT TRAINING")
print("======================================")

print("\nLoading elephant dataset...")

train_loader, test_loader = get_data_loaders()

print("Training batches:", len(train_loader))
print("Testing batches:", len(test_loader))


# --------------------------------------------------
# INITIALIZE MODEL
# --------------------------------------------------

model = ElephantVGG16(num_classes=NUM_CLASSES)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# --------------------------------------------------
# TRAINING HISTORY
# --------------------------------------------------

train_losses = []
train_accuracies = []
test_accuracies = []

best_accuracy = -1.0


# --------------------------------------------------
# TRAINING LOOP
# --------------------------------------------------

for epoch in range(EPOCHS):

    print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Resize images to reduce CPU memory usage.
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

        running_loss += loss.item()

        predictions = torch.argmax(outputs, dim=1)

        total += labels.size(0)

        correct += (predictions == labels).sum().item()

    epoch_loss = running_loss / max(len(train_loader), 1)

    train_accuracy = (
        correct / total * 100 if total else 0.0
    )

    train_losses.append(epoch_loss)
    train_accuracies.append(train_accuracy)


    # --------------------------------------------------
    # TESTING / VALIDATION
    # --------------------------------------------------

    model.eval()

    test_correct = 0
    test_total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            images = F.interpolate(
                images,
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="bilinear",
                align_corners=False
            )

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            test_total += labels.size(0)

            test_correct += (
                predictions == labels
            ).sum().item()

    test_accuracy = (
        test_correct / test_total * 100
        if test_total else 0.0
    )

    test_accuracies.append(test_accuracy)

    print(f"Training Loss: {epoch_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Testing Accuracy: {test_accuracy:.2f}%")


    # --------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------

    if test_accuracy > best_accuracy:

        best_accuracy = test_accuracy

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("Best VGG16 checkpoint saved.")


# --------------------------------------------------
# SAVE TRAINING GRAPH
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, EPOCHS + 1),
    train_losses,
    marker="o",
    label="Training Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("VGG16 Training Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(GRAPH_PATH)
plt.close()


# --------------------------------------------------
# FINAL RESULTS
# --------------------------------------------------

print("\n======================================")
print("       VGG16 TRAINING COMPLETED")
print("======================================")

print(f"Best Testing Accuracy: {best_accuracy:.2f}%")
print("Model saved at:", MODEL_PATH)
print("Graph saved at:", GRAPH_PATH)
