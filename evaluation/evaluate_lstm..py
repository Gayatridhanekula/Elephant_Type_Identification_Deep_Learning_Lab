
# ==========================================================
# DEEP LEARNING LAB
# ELEPHANT TYPE IDENTIFICATION
# LSTM MODEL EVALUATION
# ==========================================================

import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import matplotlib.pyplot as plt

from models.lstm import ElephantLSTM
from utils.pytorch_dataset import get_data_loaders


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT / "models" / "lstm_elephant.pth"
)

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(matrix, class_names):

    total = sum(sum(row) for row in matrix)

    correct = sum(
        matrix[i][i]
        for i in range(len(class_names))
    )

    accuracy = correct / total * 100 if total else 0

    class_metrics = {}

    for i, name in enumerate(class_names):

        tp = matrix[i][i]

        fp = sum(
            matrix[row][i]
            for row in range(len(class_names))
        ) - tp

        fn = sum(matrix[i]) - tp

        precision = (
            tp / (tp + fp)
            if tp + fp else 0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn else 0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        class_metrics[name] = {
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1_score": round(f1 * 100, 2)
        }

    return accuracy, class_metrics


# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

def save_confusion_matrix(matrix, class_names):

    plt.figure(figsize=(6, 5))

    plt.imshow(matrix, interpolation="nearest")
    plt.title("LSTM Confusion Matrix")
    plt.colorbar()

    positions = range(len(class_names))

    plt.xticks(positions, class_names)
    plt.yticks(positions, class_names)

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    for i in range(len(class_names)):
        for j in range(len(class_names)):

            plt.text(
                j,
                i,
                str(matrix[i][j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()

    path = RESULTS_DIR / "lstm_confusion_matrix.png"

    plt.savefig(path)
    plt.close()

    print("Confusion matrix saved:", path)


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_lstm():

    print("=" * 60)
    print("DEEP LEARNING LAB")
    print("ELEPHANT TYPE IDENTIFICATION")
    print("LSTM MODEL EVALUATION")
    print("=" * 60)

    print("\nDevice:", DEVICE)

    if not CHECKPOINT_PATH.exists():

        print("LSTM checkpoint not found!")
        return

    train_loader, test_loader = get_data_loaders()

    class_names = test_loader.dataset.classes

    model = ElephantLSTM(num_classes=2).to(DEVICE)

    state_dict = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    print("\nLSTM checkpoint loaded successfully!")
    print("Classes:", class_names)
    print("Testing Images:", len(test_loader.dataset))

    matrix = [
        [0 for _ in class_names]
        for _ in class_names
    ]

    total = 0
    correct = 0

    with torch.no_grad():

        for batch_index, (images, labels) in enumerate(test_loader):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            total += labels.size(0)

            correct += (
                predictions == labels
            ).sum().item()

            for actual, predicted in zip(
                labels.cpu().tolist(),
                predictions.cpu().tolist()
            ):

                matrix[actual][predicted] += 1

            print(
                "Batch [{}/{}] evaluated".format(
                    batch_index + 1,
                    len(test_loader)
                )
            )

    accuracy, class_metrics = calculate_metrics(
        matrix,
        class_names
    )

    save_confusion_matrix(matrix, class_names)

    result = {
        "model": "LSTM",
        "testing_images": total,
        "correct_predictions": correct,
        "accuracy": round(accuracy, 2),
        "confusion_matrix": matrix,
        "class_metrics": class_metrics
    }

    json_path = RESULTS_DIR / "lstm_evaluation_results.json"

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(result, file, indent=4)

    print("\n" + "=" * 60)
    print("LSTM EVALUATION RESULTS")
    print("=" * 60)

    print("Testing Images:", total)
    print("Correct Predictions:", correct)
    print("Testing Accuracy: {:.2f}%".format(accuracy))

    for name, metrics in class_metrics.items():

        print("\nClass:", name)
        print("Precision:", metrics["precision"], "%")
        print("Recall:", metrics["recall"], "%")
        print("F1 Score:", metrics["f1_score"], "%")

    print("\nJSON Results:", json_path)
    print("\nLSTM EVALUATION COMPLETED!")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":
    evaluate_lstm()
