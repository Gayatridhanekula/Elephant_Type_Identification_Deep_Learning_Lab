
import json
import sys
from pathlib import Path

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from utils.pytorch_dataset import get_data_loaders

from models.cnn import ElephantCNN
from models.lenet5 import LeNet5
from models.alexnet import ElephantAlexNet
from models.vgg import ElephantVGG16
from models.gru import ElephantGRU
from models.lstm import ElephantLSTM
from resnet.resnet18 import ElephantResNet18


# --------------------------------------------------
# PROJECT SETTINGS
# --------------------------------------------------

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Model name, architecture, checkpoint path, input size
MODEL_CONFIGS = [
    (
        "CNN",
        ElephantCNN,
        PROJECT_ROOT / "models" / "elephant_cnn.pth",
        224
    ),
    (
        "LeNet-5",
        LeNet5,
        PROJECT_ROOT / "models" / "lenet5_elephant.pth",
        224
    ),
    (
        "AlexNet",
        ElephantAlexNet,
        PROJECT_ROOT / "models" / "alexnet_trained.pth",
        224
    ),
    (
        "VGG16",
        ElephantVGG16,
        PROJECT_ROOT / "models" / "vgg16_elephant.pth",
        112
    ),
    (
        "ResNet18",
        ElephantResNet18,
        PROJECT_ROOT / "resnet" / "resnet18_trained.pth",
        112
    ),
    (
        "GRU",
        ElephantGRU,
        PROJECT_ROOT / "models" / "gru_trained.pth",
        224
    ),
    (
        "LSTM",
        ElephantLSTM,
        PROJECT_ROOT / "models" / "lstm_elephant.pth",
        224
    ),
]


# --------------------------------------------------
# CONFUSION MATRIX AND METRICS
# --------------------------------------------------

def calculate_metrics(confusion_matrix, class_names):

    total = sum(sum(row) for row in confusion_matrix)

    correct = sum(
        confusion_matrix[i][i]
        for i in range(len(class_names))
    )

    accuracy = (correct / total * 100) if total else 0

    class_metrics = {}

    for i, class_name in enumerate(class_names):

        true_positive = confusion_matrix[i][i]

        false_positive = sum(
            confusion_matrix[row][i]
            for row in range(len(class_names))
        ) - true_positive

        false_negative = sum(confusion_matrix[i]) - true_positive

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative else 0
        )

        f1_score = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        class_metrics[class_name] = {
            "precision": round(precision * 100, 2),
            "recall": round(recall * 100, 2),
            "f1_score": round(f1_score * 100, 2)
        }

    return accuracy, class_metrics


# --------------------------------------------------
# SAVE CONFUSION MATRIX GRAPH
# --------------------------------------------------

def save_confusion_matrix(matrix, class_names, model_name):

    plt.figure(figsize=(6, 5))

    plt.imshow(matrix, interpolation="nearest")
    plt.title(model_name + " Confusion Matrix")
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

    filename = (
        model_name.lower()
        .replace("-", "")
        .replace(" ", "_")
    )

    save_path = RESULTS_DIR / (filename + "_confusion_matrix.png")

    plt.savefig(save_path)
    plt.close()

    print("Confusion matrix saved:", save_path.name)


# --------------------------------------------------
# EVALUATE ONE MODEL
# --------------------------------------------------

def evaluate_model(
    model_name,
    model_class,
    checkpoint,
    image_size,
    test_loader,
    class_names
):

    print("\n" + "=" * 55)
    print("EVALUATING:", model_name)
    print("=" * 55)

    if not checkpoint.exists():

        print("CHECKPOINT NOT FOUND:", checkpoint)
        return None

    print("Loading checkpoint:", checkpoint.name)

    model = model_class(num_classes=2).to(DEVICE)

    state_dict = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    print("Checkpoint loaded successfully!")

    confusion_matrix = [
        [0 for _ in class_names]
        for _ in class_names
    ]

    total_images = 0
    correct_images = 0

    with torch.no_grad():

        for batch_index, (images, labels) in enumerate(test_loader):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            # Resize images for models trained at 112 x 112.
            # LSTM performs its own resizing internally.

            if image_size != 224 and model_name != "LSTM":

                images = F.interpolate(
                    images,
                    size=(image_size, image_size),
                    mode="bilinear",
                    align_corners=False
                )

            outputs = model(images)

            predictions = torch.argmax(outputs, dim=1)

            total_images += labels.size(0)

            correct_images += (
                predictions == labels
            ).sum().item()

            for actual, predicted in zip(
                labels.cpu().tolist(),
                predictions.cpu().tolist()
            ):

                confusion_matrix[actual][predicted] += 1

            print(
                "Batch [{}/{}] evaluated".format(
                    batch_index + 1,
                    len(test_loader)
                )
            )

    accuracy, class_metrics = calculate_metrics(
        confusion_matrix,
        class_names
    )

    save_confusion_matrix(
        confusion_matrix,
        class_names,
        model_name
    )

    print("\nModel:", model_name)
    print("Testing Images:", total_images)
    print("Correct Predictions:", correct_images)
    print("Testing Accuracy: {:.2f}%".format(accuracy))

    for class_name, metrics in class_metrics.items():

        print("\nClass:", class_name)
        print("Precision:", metrics["precision"], "%")
        print("Recall:", metrics["recall"], "%")
        print("F1 Score:", metrics["f1_score"], "%")

    return {
        "model": model_name,
        "testing_images": total_images,
        "correct_predictions": correct_images,
        "accuracy": round(accuracy, 2),
        "confusion_matrix": confusion_matrix,
        "class_metrics": class_metrics
    }


# --------------------------------------------------
# MODEL ACCURACY COMPARISON GRAPH
# --------------------------------------------------

def save_comparison_graph(results):

    if not results:

        print("No models were successfully evaluated.")
        return

    names = [
        item["model"]
        for item in results
    ]

    accuracies = [
        item["accuracy"]
        for item in results
    ]

    plt.figure(figsize=(11, 6))

    bars = plt.bar(names, accuracies)

    plt.title(
        "Elephant Type Identification - Model Comparison"
    )

    plt.xlabel("Deep Learning Models")
    plt.ylabel("Testing Accuracy (%)")
    plt.ylim(0, 100)

    plt.xticks(rotation=20)

    for bar, accuracy in zip(bars, accuracies):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            "{:.2f}%".format(accuracy),
            ha="center"
        )

    plt.tight_layout()

    graph_path = (
        RESULTS_DIR / "model_accuracy_comparison.png"
    )

    plt.savefig(graph_path)
    plt.close()

    print("\nComparison graph saved:", graph_path)


# --------------------------------------------------
# MAIN PROGRAM
# --------------------------------------------------

def main():

    print("=" * 60)
    print("DEEP LEARNING LAB")
    print("ELEPHANT TYPE IDENTIFICATION")
    print("SEVEN MODEL EVALUATION AND COMPARISON")
    print("=" * 60)

    print("\nDevice:", DEVICE)

    train_loader, test_loader = get_data_loaders()

    class_names = test_loader.dataset.classes

    print("Classes:", class_names)
    print("Testing Images:", len(test_loader.dataset))
    print("Models to evaluate:", len(MODEL_CONFIGS))

    all_results = []

    for model_name, model_class, checkpoint, image_size in MODEL_CONFIGS:

        try:

            result = evaluate_model(
                model_name,
                model_class,
                checkpoint,
                image_size,
                test_loader,
                class_names
            )

            if result is not None:
                all_results.append(result)

        except Exception as error:

            print("\nERROR evaluating", model_name)
            print("Reason:", str(error))
            print("Continuing with the next model.")

    # Save JSON evaluation results

    json_path = (
        RESULTS_DIR / "model_evaluation_results.json"
    )

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            all_results,
            file,
            indent=4
        )

    print("\nJSON results saved:", json_path)

    # Save model comparison graph

    save_comparison_graph(all_results)

    # Final summary

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    for result in all_results:

        print(
            "{}: {:.2f}%".format(
                result["model"],
                result["accuracy"]
            )
        )

    if all_results:

        best_model = max(
            all_results,
            key=lambda item: item["accuracy"]
        )

        print("\nBest evaluated model:", best_model["model"])

        print(
            "Best testing accuracy:",
            best_model["accuracy"],
            "%"
        )

    print(
        "\nSuccessfully evaluated:",
        len(all_results),
        "models"
    )

    print("Results folder:", RESULTS_DIR)
    print("\nMODEL EVALUATION COMPLETED!")


if __name__ == "__main__":
    main()
