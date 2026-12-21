
import random
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.rnn import ElephantRNN


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = BASE_DIR / "dataset" / "train"
RESULTS_DIR = BASE_DIR / "results"

CHECKPOINT_PATH = BASE_DIR / "models" / "rnn_elephant.pth"
GRAPH_PATH = RESULTS_DIR / "rnn_training_graph.png"

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.20

DEVICE = torch.device("cpu")

torch.set_num_threads(2)

random.seed(42)
torch.manual_seed(42)


# --------------------------------------------------
# DATASET TRANSFORMATIONS
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

validation_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

def load_data():

    print("\nLoading Elephant Dataset...")

    train_dataset = datasets.ImageFolder(
        DATASET_PATH,
        transform=train_transform
    )

    validation_dataset = datasets.ImageFolder(
        DATASET_PATH,
        transform=validation_transform
    )

    print("Classes:", train_dataset.classes)
    print("Class Mapping:", train_dataset.class_to_idx)
    print("Total Images:", len(train_dataset))

    if train_dataset.classes != ["African", "Asian"]:
        raise ValueError(
            "Unexpected class folders or class order!"
        )

    validation_size = int(
        len(train_dataset) * VALIDATION_SPLIT
    )

    training_size = len(train_dataset) - validation_size

    generator = torch.Generator().manual_seed(42)

    train_subset, validation_subset = torch.utils.data.random_split(
        range(len(train_dataset)),
        [training_size, validation_size],
        generator=generator
    )

    train_data = Subset(
        train_dataset,
        train_subset.indices
    )

    validation_data = Subset(
        validation_dataset,
        validation_subset.indices
    )

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    validation_loader = DataLoader(
        validation_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Training Images:", training_size)
    print("Validation Images:", validation_size)

    return train_loader, validation_loader


# --------------------------------------------------
# TRAIN RNN MODEL
# --------------------------------------------------

def train_model():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_loader, validation_loader = load_data()

    model = ElephantRNN(num_classes=2).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    train_losses = []
    train_accuracies = []
    validation_accuracies = []

    best_accuracy = -1.0

    print("\n" + "=" * 60)
    print("VANILLA RNN ELEPHANT TRAINING")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Batch Size:", BATCH_SIZE)

    # --------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        training_correct = 0
        training_total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item() * images.size(0)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            training_total += labels.size(0)

            training_correct += (
                predictions == labels
            ).sum().item()

        epoch_loss = running_loss / training_total

        train_accuracy = (
            training_correct / training_total * 100
        )

        train_losses.append(epoch_loss)
        train_accuracies.append(train_accuracy)

        # --------------------------------------------------
        # VALIDATION
        # --------------------------------------------------

        model.eval()

        validation_correct = 0
        validation_total = 0

        with torch.no_grad():

            for images, labels in validation_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)

                predictions = torch.argmax(
                    outputs,
                    dim=1
                )

                validation_total += labels.size(0)

                validation_correct += (
                    predictions == labels
                ).sum().item()

        validation_accuracy = (
            validation_correct / validation_total * 100
            if validation_total else 0
        )

        validation_accuracies.append(validation_accuracy)

        print("\nEPOCH {}/{}".format(epoch + 1, EPOCHS))
        print("Training Loss: {:.4f}".format(epoch_loss))
        print("Training Accuracy: {:.2f}%".format(train_accuracy))
        print("Validation Accuracy: {:.2f}%".format(validation_accuracy))

        # --------------------------------------------------
        # SAVE BEST CHECKPOINT
        # --------------------------------------------------

        if validation_accuracy > best_accuracy:

            best_accuracy = validation_accuracy

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH
            )

            print("\nBEST RNN CHECKPOINT SAVED!")
            print("Path:", CHECKPOINT_PATH)

    # --------------------------------------------------
    # SAVE TRAINING GRAPH
    # --------------------------------------------------

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.plot(
        range(1, EPOCHS + 1),
        train_losses,
        marker="o"
    )

    plt.title("Vanilla RNN Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.subplot(1, 2, 2)

    plt.plot(
        range(1, EPOCHS + 1),
        train_accuracies,
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        range(1, EPOCHS + 1),
        validation_accuracies,
        marker="o",
        label="Validation Accuracy"
    )

    plt.title("Vanilla RNN Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()

    plt.tight_layout()

    plt.savefig(GRAPH_PATH)

    plt.close()

    # --------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------

    history = {
        "model": "Vanilla RNN",
        "classes": ["African", "Asian"],
        "epochs": EPOCHS,
        "best_validation_accuracy": best_accuracy,
        "training_losses": train_losses,
        "training_accuracies": train_accuracies,
        "validation_accuracies": validation_accuracies
    }

    history_path = RESULTS_DIR / "rnn_training_history.json"

    with open(history_path, "w") as file:
        json.dump(history, file, indent=4)

    # --------------------------------------------------
    # COMPLETION
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("VANILLA RNN TRAINING COMPLETED!")
    print("=" * 60)

    print("Best Validation Accuracy: {:.2f}%".format(best_accuracy))
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Training Graph:", GRAPH_PATH)
    print("Training History:", history_path)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    train_model()
