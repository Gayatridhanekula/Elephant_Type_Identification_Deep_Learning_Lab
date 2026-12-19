
# ==========================================================
# DEEP LEARNING LAB
# ELEPHANT TYPE IDENTIFICATION
# LSTM TRAINING USING PYTORCH
# ==========================================================

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from models.lstm import ElephantLSTM
from utils.pytorch_dataset import get_data_loaders


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 10
LEARNING_RATE = 0.0005

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

GRAPH_DIR = PROJECT_ROOT / "training" / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = MODEL_DIR / "lstm_elephant.pth"
GRAPH_PATH = GRAPH_DIR / "lstm_training_graph.png"


# --------------------------------------------------
# TRAINING FUNCTION
# --------------------------------------------------

def train_model():

    print("=" * 60)
    print("DEEP LEARNING LAB")
    print("ELEPHANT TYPE IDENTIFICATION")
    print("LSTM MODEL TRAINING")
    print("=" * 60)

    print("\nDevice:", DEVICE)

    train_loader, test_loader = get_data_loaders()

    print("Training Images:", len(train_loader.dataset))
    print("Testing Images:", len(test_loader.dataset))

    model = ElephantLSTM(num_classes=2).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    train_losses = []
    train_accuracies = []
    validation_accuracies = []

    best_accuracy = 0.0

    # --------------------------------------------------
    # EPOCH TRAINING
    # --------------------------------------------------

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        print("\n" + "-" * 55)
        print("EPOCH [{}/{}]".format(epoch + 1, EPOCHS))
        print("-" * 55)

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

            print(
                "Batch [{}/{}] | Loss: {:.4f}".format(
                    batch_index + 1,
                    len(train_loader),
                    loss.item()
                )
            )

        epoch_loss = running_loss / len(train_loader)

        train_accuracy = (
            correct / total * 100
            if total else 0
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

            for images, labels in test_loader:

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

        print("\nEPOCH RESULTS")
        print("Training Loss: {:.4f}".format(epoch_loss))
        print("Training Accuracy: {:.2f}%".format(train_accuracy))
        print("Validation Accuracy: {:.2f}%".format(validation_accuracy))

        # Save the best checkpoint
        if validation_accuracy > best_accuracy:

            best_accuracy = validation_accuracy

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH
            )

            print("\nBEST LSTM CHECKPOINT SAVED!")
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

    plt.title("LSTM Training Loss")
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

    plt.title("LSTM Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()

    plt.tight_layout()

    plt.savefig(GRAPH_PATH)

    plt.show()
    plt.close()

    print("\n" + "=" * 60)
    print("LSTM TRAINING COMPLETED!")
    print("=" * 60)

    print("Best Validation Accuracy: {:.2f}%".format(best_accuracy))
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Training Graph:", GRAPH_PATH)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    train_model()
