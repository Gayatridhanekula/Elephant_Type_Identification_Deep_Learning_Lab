
import os
import json
import csv
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RESULT_DIR = os.path.join(BASE_DIR, "results")
GRAPH_DIR = os.path.join(BASE_DIR, "graphs")

EVALUATION_FILE = os.path.join(
    RESULT_DIR,
    "model_evaluation.json"
)

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)

if not os.path.exists(EVALUATION_FILE):
    raise FileNotFoundError(
        "Run evaluate.py first. Evaluation JSON was not found."
    )

with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)

model_names = ["MLP", "CNN"]

comparison = {}

for model_name in model_names:
    if model_name not in evaluation_data:
        raise KeyError(
            "Missing evaluation results for " + model_name
        )

    result = evaluation_data[model_name]

    comparison[model_name] = {
        "accuracy": result["accuracy"],
        "test_loss": result["test_loss"],
        "precision": round(
            result["macro_precision"] * 100, 2
        ),
        "recall": round(
            result["macro_recall"] * 100, 2
        ),
        "f1_score": round(
            result["macro_f1_score"] * 100, 2
        ),
        "correct_predictions": result["correct_predictions"],
        "total_samples": result["total_samples"]
    }


# DISPLAY COMPARISON TABLE

print("\n" + "=" * 75)
print("MNIST MLP vs CNN MODEL COMPARISON")
print("=" * 75)

print(
    "{:<12} {:>12} {:>12} {:>12} {:>12} {:>12}".format(
        "MODEL",
        "ACCURACY",
        "PRECISION",
        "RECALL",
        "F1-SCORE",
        "TEST LOSS"
    )
)

print("-" * 75)

for model_name in model_names:
    result = comparison[model_name]

    print(
        "{:<12} {:>11.2f}% {:>11.2f}% {:>11.2f}% {:>11.2f}% {:>12.4f}".format(
            model_name,
            result["accuracy"],
            result["precision"],
            result["recall"],
            result["f1_score"],
            result["test_loss"]
        )
    )

print("-" * 75)


# DETERMINE BEST MODEL BY ACCURACY

best_model = max(
    model_names,
    key=lambda name: comparison[name]["accuracy"]
)

print("\nBest Model by Test Accuracy:", best_model)
print(
    "Best Accuracy: {:.2f}%".format(
        comparison[best_model]["accuracy"]
    )
)


# SAVE COMPARISON JSON

comparison_json = os.path.join(
    RESULT_DIR,
    "model_comparison.json"
)

with open(
    comparison_json,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        {
            "models": comparison,
            "best_model_by_accuracy": best_model
        },
        file,
        indent=4
    )


# SAVE COMPARISON CSV

comparison_csv = os.path.join(
    RESULT_DIR,
    "model_comparison.csv"
)

with open(
    comparison_csv,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    fieldnames = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "test_loss",
        "correct_predictions",
        "total_samples"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for model_name in model_names:
        row = {
            "model": model_name,
            **comparison[model_name]
        }

        writer.writerow(row)


# CREATE PERFORMANCE COMPARISON GRAPH

metrics = [
    "accuracy",
    "precision",
    "recall",
    "f1_score"
]

metric_labels = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
]

mlp_values = [
    comparison["MLP"][metric] for metric in metrics
]

cnn_values = [
    comparison["CNN"][metric] for metric in metrics
]

positions = range(len(metrics))
bar_width = 0.35

plt.figure(figsize=(11, 6))

plt.bar(
    [position - bar_width / 2 for position in positions],
    mlp_values,
    bar_width,
    label="MLP"
)

plt.bar(
    [position + bar_width / 2 for position in positions],
    cnn_values,
    bar_width,
    label="CNN"
)

plt.title("MNIST MLP vs CNN Performance Comparison")
plt.xlabel("Evaluation Metrics")
plt.ylabel("Score (%)")
plt.xticks(list(positions), metric_labels)
plt.ylim(0, 105)
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

comparison_graph = os.path.join(
    GRAPH_DIR,
    "mnist_model_comparison.png"
)

plt.savefig(comparison_graph, dpi=300)
plt.close()


# CREATE LOSS COMPARISON GRAPH

plt.figure(figsize=(8, 5))

loss_values = [
    comparison["MLP"]["test_loss"],
    comparison["CNN"]["test_loss"]
]

plt.bar(
    model_names,
    loss_values
)

plt.title("MNIST MLP vs CNN Test Loss")
plt.xlabel("Model")
plt.ylabel("Test Loss")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

loss_graph = os.path.join(
    GRAPH_DIR,
    "mnist_model_loss_comparison.png"
)

plt.savefig(loss_graph, dpi=300)
plt.close()


print("\n" + "=" * 75)
print("MNIST MODEL COMPARISON COMPLETED SUCCESSFULLY!")
print("=" * 75)

print("Comparison JSON:", comparison_json)
print("Comparison CSV:", comparison_csv)
print("Performance Graph:", comparison_graph)
print("Loss Graph:", loss_graph)
