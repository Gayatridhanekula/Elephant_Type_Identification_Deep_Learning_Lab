
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from PIL import Image
from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_from_directory
)

from werkzeug.utils import secure_filename
from torchvision import transforms

# --------------------------------------------------
# ELEPHANT MODEL IMPORTS
# --------------------------------------------------

from models.cnn import ElephantCNN
from models.lenet5 import LeNet5
from models.alexnet import ElephantAlexNet
from models.vgg import ElephantVGG16
from resnet.resnet18 import ElephantResNet18
from models.gru import ElephantGRU
from models.lstm import ElephantLSTM

# --------------------------------------------------
# MNIST DASHBOARD IMPORTS
# --------------------------------------------------

from mnist_dashboard import mnist_bp, load_mnist_models


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)

app.register_blueprint(mnist_bp)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = str(
    BASE_DIR / "static" / "uploads"
)

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

DEVICE = torch.device("cpu")

CLASS_NAMES = ["African", "Asian"]

DATASET_ROOT = Path(
    r"C:\Users\Gayatri\Downloads\archive\dataset"
)


# --------------------------------------------------
# ELEPHANT IMAGE TRANSFORMATION
# --------------------------------------------------

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# ELEPHANT MODEL REGISTRY
# --------------------------------------------------

MODEL_CONFIG = {

    "CNN": {
        "class": ElephantCNN,
        "checkpoint": "models/elephant_cnn.pth",
        "accuracy": 64.02
    },

    "LeNet-5": {
        "class": LeNet5,
        "checkpoint": "models/lenet5_elephant.pth",
        "accuracy": 61.90
    },

    "AlexNet": {
        "class": ElephantAlexNet,
        "checkpoint": "models/alexnet_trained.pth",
        "accuracy": 64.02
    },

    "VGG16": {
        "class": ElephantVGG16,
        "checkpoint": "models/vgg16_elephant.pth",
        "accuracy": 51.32
    },

    "ResNet18": {
        "class": ElephantResNet18,
        "checkpoint": "resnet/resnet18_trained.pth",
        "accuracy": 62.96
    },

    "GRU": {
        "class": ElephantGRU,
        "checkpoint": "models/gru_trained.pth",
        "accuracy": 67.72
    },

    "LSTM": {
        "class": ElephantLSTM,
        "checkpoint": "models/lstm_elephant.pth",
        "accuracy": 58.20
    }
}


LOADED_MODELS = {}
MODEL_STATUS = {}


# --------------------------------------------------
# LOAD ALL SEVEN ELEPHANT MODELS
# --------------------------------------------------

def load_models():

    print("\n" + "=" * 55)
    print("ELEPHANT TYPE IDENTIFICATION")
    print("Loading Deep Learning Models")
    print("=" * 55)

    for model_name, config in MODEL_CONFIG.items():

        checkpoint_path = BASE_DIR / config["checkpoint"]

        try:

            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {checkpoint_path}"
                )

            model = config["class"](num_classes=2)

            checkpoint = torch.load(
                checkpoint_path,
                map_location=DEVICE,
                weights_only=True
            )

            if (
                isinstance(checkpoint, dict)
                and "state_dict" in checkpoint
            ):
                checkpoint = checkpoint["state_dict"]

            model.load_state_dict(checkpoint, strict=True)

            model.to(DEVICE)
            model.eval()

            LOADED_MODELS[model_name] = model
            MODEL_STATUS[model_name] = "Loaded"

            print(f"[SUCCESS] {model_name} loaded")

        except Exception as error:

            MODEL_STATUS[model_name] = "Unavailable"

            print(
                f"[ERROR] {model_name}: {error}"
            )

    print("-" * 55)

    print(
        "Successfully loaded:",
        len(LOADED_MODELS),
        "/",
        len(MODEL_CONFIG)
    )

    print("=" * 55)


# --------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------

def get_dataset_info():

    class_counts = {
        "African": 0,
        "Asian": 0
    }

    if DATASET_ROOT.exists():

        for class_name in class_counts:

            for folder in DATASET_ROOT.rglob("*"):

                if (
                    folder.is_dir()
                    and folder.name.lower() == class_name.lower()
                ):

                    class_counts[class_name] += sum(
                        1
                        for file in folder.rglob("*")
                        if (
                            file.is_file()
                            and file.suffix.lower() in {
                                ".jpg",
                                ".jpeg",
                                ".png",
                                ".bmp",
                                ".webp"
                            }
                        )
                    )

    total = sum(class_counts.values())

    return {
        "dataset_path": str(DATASET_ROOT),
        "classes": class_counts,
        "total_images": total,
        "class_names": CLASS_NAMES
    }


# --------------------------------------------------
# PAGE ROUTES
# --------------------------------------------------

@app.route("/")
def index():

    return render_template("index.html")


@app.route("/elephant")
def elephant():

    return render_template("elephant.html")


@app.route("/dataset")
def dataset():

    return render_template("dataset.html")


@app.route("/comparison")
def comparison():

    return render_template("comparison.html")


@app.route("/experiments")
def experiments():

    return render_template("experiments.html")


@app.route("/prediction")
def prediction():

    return render_template("prediction.html")


@app.route("/nlp")
def nlp():

    return render_template("nlp.html")


# --------------------------------------------------
# ELEPHANT MODEL PREDICTION
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    uploaded_file = request.files.get("elephant_image")

    if uploaded_file is None:
        uploaded_file = request.files.get("image")

    if uploaded_file is None or uploaded_file.filename == "":
        return jsonify({
            "error": "Please select an image."
        }), 400

    if not LOADED_MODELS:
        return jsonify({
            "error": "Elephant models are not loaded."
        }), 503

    try:

        image = Image.open(
            uploaded_file.stream
        ).convert("RGB")

        image_tensor = IMAGE_TRANSFORM(
            image
        ).unsqueeze(0).to(DEVICE)

        filename = secure_filename(
            uploaded_file.filename
        )

        if not filename:
            filename = "uploaded_elephant.jpg"

        save_path = (
            Path(app.config["UPLOAD_FOLDER"]) / filename
        )

        image.save(save_path)

        results = {}

        with torch.no_grad():

            for model_name, model in LOADED_MODELS.items():

                try:

                    outputs = model(image_tensor)

                    probabilities = F.softmax(
                        outputs,
                        dim=1
                    )[0]

                    predicted_index = int(
                        torch.argmax(probabilities).item()
                    )

                    results[model_name] = {

                        "prediction": CLASS_NAMES[predicted_index],

                        "confidence": round(
                            float(
                                probabilities[predicted_index].item()
                            ) * 100,
                            2
                        ),

                        "african_probability": round(
                            float(probabilities[0].item()) * 100,
                            2
                        ),

                        "asian_probability": round(
                            float(probabilities[1].item()) * 100,
                            2
                        )
                    }

                except Exception as error:

                    results[model_name] = {
                        "error": str(error)
                    }

        return jsonify({

            "success": True,

            "image": "/static/uploads/" + filename,

            "results": results,

            "models_used": sum(
                1 for result in results.values()
                if "prediction" in result
            )
        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 500


# --------------------------------------------------
# ELEPHANT API ROUTES
# --------------------------------------------------

@app.route("/api/status")
def api_status():

    return jsonify({

        "application": "Elephant Intelligence Lab",

        "status": "Running",

        "device": str(DEVICE),

        "loaded_models": len(LOADED_MODELS),

        "total_models": len(MODEL_CONFIG)
    })


@app.route("/api/models")
@app.route("/api/model-status")
def api_models():

    return jsonify({

        name: {

            "status": MODEL_STATUS.get(
                name,
                "Not loaded"
            ),

            "accuracy": config["accuracy"]

        }

        for name, config in MODEL_CONFIG.items()
    })


@app.route("/api/dataset")
def api_dataset():

    return jsonify(
        get_dataset_info()
    )


@app.route("/api/evaluation")
def api_evaluation():

    return jsonify({

        name: {

            "accuracy": config["accuracy"],

            "status": MODEL_STATUS.get(
                name,
                "Not loaded"
            )

        }

        for name, config in MODEL_CONFIG.items()
    })


# --------------------------------------------------
# GRAPH ROUTES
# --------------------------------------------------

@app.route("/graphs/<path:filename>")
def graphs(filename):

    allowed_folders = [

        BASE_DIR,

        BASE_DIR / "training" / "graphs",

        BASE_DIR / "evaluation" / "results",

        BASE_DIR / "mnist" / "graphs"
    ]

    for folder in allowed_folders:

        file_path = folder / filename

        if file_path.is_file():

            return send_from_directory(
                str(folder),
                filename
            )

    return "Graph not found", 404


# --------------------------------------------------
# UPLOAD ROUTE
# --------------------------------------------------

@app.route("/uploads/<filename>")
def uploads(filename):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# --------------------------------------------------
# APPLICATION START
# --------------------------------------------------

if __name__ == "__main__":

    # Load seven elephant models
    load_models()

    # Load MNIST MLP and CNN models
    load_mnist_models()

    print("\nDEEP LEARNING LAB STARTING")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )

