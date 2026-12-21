import json
import sys
from pathlib import Path

import torch
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.pytorch_dataset import get_data_loaders
from models.rnn import ElephantRNN
from models.gru import ElephantGRU
from models.lstm import ElephantLSTM

DEVICE = torch.device("cpu")
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("RNN", ElephantRNN, PROJECT_ROOT / "models" / "rnn_elephant.pth"),
    ("GRU", ElephantGRU, PROJECT_ROOT / "models" / "gru_trained.pth"),
    ("LSTM", ElephantLSTM, PROJECT_ROOT / "models" / "lstm_elephant.pth")
]


def evaluate(name, model_class, checkpoint, test_loader, classes):
    print("\n" + "=" * 55)
    print("Evaluating:", name)
    print("=" * 55)

    model = model_class(num_classes=2).to(DEVICE)
    state = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    matrix = [[0, 0], [0, 0]]
    total = 0

    with torch.no_grad():
        for batch_no, (images, labels) in enumerate(test_loader, 1):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            total += labels.size(0)

            for actual, predicted in zip(
                labels.cpu().tolist(),
                predictions.cpu().tolist()
            ):
                matrix[actual][predicted] += 1

            print("Batch", batch_no, "/", len(test_loader), "completed")

    correct = matrix[0][0] + matrix[1][1]
    accuracy = correct / total * 100

    class_metrics = {}

    for i, class_name in enumerate(classes):
        tp = matrix[i][i]
        fp = matrix[0][i] + matrix[1][i] - tp
        fn = sum(matrix[i]) - tp

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        class_metrics[class_name] = {
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1_score": round(f1 * 100, 2)
        }

    result = {
        "model": name,
        "testing_images": total,
        "correct_predictions": correct,
        "accuracy": round(accuracy, 2),
        "confusion_matrix": matrix,
        "class_metrics": class_metrics
    }

    json_path = RESULTS_DIR / (
        "recurrent_" + name.lower() + "_evaluation_results.json"
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    plt.figure(figsize=(6, 5))
    plt.imshow(matrix, interpolation="nearest")
    plt.title(name + " Confusion Matrix")
    plt.colorbar()
    plt.xticks([0, 1], classes)
    plt.yticks([0, 1], classes)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(matrix[i][j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / ("recurrent_" + name.lower() + "_confusion_matrix.png"))
    plt.close()

    print("\nModel:", name)
    print("Testing images:", total)
    print("Correct predictions:", correct)
    print("Test accuracy: {:.2f}%".format(accuracy))
    print("Confusion matrix:", matrix)
    print("Class metrics:", class_metrics)
    print("Saved:", json_path.name)

    return result


def main():
    print("=" * 55)
    print("ELEPHANT TYPE IDENTIFICATION")
    print("RNN - GRU - LSTM EVALUATION")
    print("=" * 55)

    _, test_loader = get_data_loaders()
    classes = test_loader.dataset.classes

    if classes != ["African", "Asian"]:
        raise ValueError("Unexpected dataset classes: " + str(classes))

    print("Test images:", len(test_loader.dataset))
    print("Classes:", classes)

    results = []

    for name, model_class, checkpoint in MODELS:
        if not checkpoint.exists():
            raise FileNotFoundError(str(checkpoint))

        results.append(
            evaluate(name, model_class, checkpoint, test_loader, classes)
        )

    combined = RESULTS_DIR / "recurrent_model_evaluation_results.json"

    with open(combined, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    names = [item["model"] for item in results]
    accuracies = [item["accuracy"] for item in results]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, accuracies)
    plt.title("RNN vs GRU vs LSTM - Test Accuracy")
    plt.xlabel("Recurrent Models")
    plt.ylabel("Test Accuracy (%)")
    plt.ylim(0, 100)

    for bar, accuracy in zip(bars, accuracies):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            str(accuracy) + "%",
            ha="center"
        )

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "recurrent_model_comparison.png")
    plt.close()

    print("\n" + "=" * 55)
    print("FINAL RECURRENT MODEL COMPARISON")
    print("=" * 55)

    for item in results:
        print(item["model"], ":", item["accuracy"], "%")

    best = max(results, key=lambda item: item["accuracy"])
    print("\nBest model:", best["model"])
    print("Best accuracy:", best["accuracy"], "%")
    print("\nSUCCESS: ALL THREE RECURRENT MODELS EVALUATED.")


if __name__ == "__main__":
    main()
