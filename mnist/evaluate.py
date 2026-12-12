
import os
import sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from model import MNIST_MLP, MNIST_CNN

DATA_DIR = os.path.join(BASE_DIR, "data")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
GRAPH_DIR = os.path.join(BASE_DIR, "graphs")
RESULT_DIR = os.path.join(BASE_DIR, "results")

DEVICE = torch.device("cpu")
BATCH_SIZE = 64
CLASS_NAMES = [str(i) for i in range(10)]

torch.set_num_threads(2)

os.makedirs(GRAPH_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

test_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


def calculate_metrics(confusion):
    results = []

    total_correct = np.trace(confusion)
    total_samples = np.sum(confusion)

    accuracy = (
        100.0 * total_correct / total_samples
        if total_samples else 0.0
    )

    for class_index in range(10):
        true_positive = confusion[class_index, class_index]
        false_positive = (
            np.sum(confusion[:, class_index]) - true_positive
        )
        false_negative = (
            np.sum(confusion[class_index, :]) - true_positive
        )

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0.0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative else 0.0
        )

        f1_score = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        results.append({
            "class": class_index,
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1_score), 4)
        })

    macro_precision = np.mean(
        [item["precision"] for item in results]
    )
    macro_recall = np.mean(
        [item["recall"] for item in results]
    )
    macro_f1 = np.mean(
        [item["f1_score"] for item in results]
    )

    return {
        "accuracy": round(float(accuracy), 2),
        "macro_precision": round(float(macro_precision), 4),
        "macro_recall": round(float(macro_recall), 4),
        "macro_f1_score": round(float(macro_f1), 4),
        "class_metrics": results
    }


def evaluate_model(model, checkpoint_path, model_name):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            "Checkpoint not found: " + checkpoint_path
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint, strict=True)
    model.to(DEVICE)
    model.eval()

    confusion = np.zeros((10, 10), dtype=np.int64)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    criterion = torch.nn.CrossEntropyLoss()

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            predictions = torch.argmax(outputs, dim=1)

            total_loss += loss.item()
            total_correct += (
                predictions == labels
            ).sum().item()
            total_samples += labels.size(0)

            for actual, predicted in zip(
                labels.cpu().numpy(),
                predictions.cpu().numpy()
            ):
                confusion[actual, predicted] += 1

    average_loss = total_loss / len(test_loader)
    metrics = calculate_metrics(confusion)

    metrics["test_loss"] = round(float(average_loss), 4)
    metrics["correct_predictions"] = int(total_correct)
    metrics["total_samples"] = int(total_samples)
    metrics["confusion_matrix"] = confusion.tolist()

    print("\n" + "=" * 55)
    print(model_name + " EVALUATION")
    print("=" * 55)
    print("Accuracy: {:.2f}%".format(metrics["accuracy"]))
    print("Test Loss:", metrics["test_loss"])
    print("Macro Precision:", metrics["macro_precision"])
    print("Macro Recall:", metrics["macro_recall"])
    print("Macro F1-Score:", metrics["macro_f1_score"])
    print(
        "Correct Predictions: {}/{}".format(
            total_correct, total_samples
        )
    )

    return metrics, confusion


models = {
    "MLP": (
        MNIST_MLP(num_classes=10),
        os.path.join(CHECKPOINT_DIR, "mnist_mlp.pth")
    ),
    "CNN": (
        MNIST_CNN(num_classes=10),
        os.path.join(CHECKPOINT_DIR, "mnist_cnn.pth")
    )
}

all_results = {}
confusion_matrices = {}

for model_name, (model, checkpoint_path) in models.items():
    metrics, confusion = evaluate_model(
        model,
        checkpoint_path,
        model_name
    )

    all_results[model_name] = metrics
    confusion_matrices[model_name] = confusion


# SAVE EVALUATION RESULTS

json_path = os.path.join(
    RESULT_DIR,
    "model_evaluation.json"
)

with open(json_path, "w", encoding="utf-8") as file:
    json.dump(all_results, file, indent=4)


# PLOT CONFUSION MATRICES

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

for axis, model_name in zip(axes, ["MLP", "CNN"]):
    matrix = confusion_matrices[model_name]

    image = axis.imshow(matrix, cmap="Blues")

    axis.set_title(
        model_name + " Confusion Matrix",
        fontsize=14
    )
    axis.set_xlabel("Predicted Label")
    axis.set_ylabel("Actual Label")

    axis.set_xticks(range(10))
    axis.set_yticks(range(10))

    for row in range(10):
        for column in range(10):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                fontsize=7
            )

    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

plt.tight_layout()

graph_path = os.path.join(
    GRAPH_DIR,
    "mnist_model_confusion_matrices.png"
)

plt.savefig(graph_path, dpi=300)
plt.close()

print("\n" + "=" * 55)
print("MNIST MODEL EVALUATION COMPLETED!")
print("=" * 55)
print("Evaluation Results:", json_path)
print("Confusion Matrix Graph:", graph_path)
