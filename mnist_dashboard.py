
import json
import uuid
from pathlib import Path

import torch
import torch.nn.functional as F

from PIL import Image, ImageOps
from flask import (
    Blueprint,
    current_app,
    jsonify,
    render_template,
    request
)
from torchvision import transforms
from werkzeug.utils import secure_filename

from mnist.model import MNIST_MLP, MNIST_CNN


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MNIST_DIR = BASE_DIR / "mnist"

CHECKPOINT_DIR = MNIST_DIR / "checkpoints"
RESULTS_FILE = MNIST_DIR / "results" / "model_evaluation.json"
GRAPHS_DIR = MNIST_DIR / "graphs"

DEVICE = torch.device("cpu")

MNIST_MODELS = {}
MNIST_MODEL_STATUS = {
    "MLP": "Not loaded",
    "CNN": "Not loaded"
}

MNIST_MODEL_CONFIG = {
    "MLP": {
        "class": MNIST_MLP,
        "checkpoint": "mnist_mlp.pth"
    },
    "CNN": {
        "class": MNIST_CNN,
        "checkpoint": "mnist_cnn.pth"
    }
}

MNIST_TRANSFORM = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.1307,),
        std=(0.3081,)
    )
])

mnist_bp = Blueprint("mnist", __name__)


# --------------------------------------------------
# LOAD TRAINED MNIST MODELS
# --------------------------------------------------

def load_mnist_models():

    print("\n" + "=" * 55)
    print("MNIST DIGIT RECOGNITION")
    print("Loading MLP and CNN checkpoints")
    print("=" * 55)

    for name, config in MNIST_MODEL_CONFIG.items():

        checkpoint_path = CHECKPOINT_DIR / config["checkpoint"]

        try:
            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {checkpoint_path}"
                )

            model = config["class"](num_classes=10)

            checkpoint = torch.load(
                checkpoint_path,
                map_location=DEVICE,
                weights_only=True
            )

            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]

            model.load_state_dict(checkpoint, strict=True)
            model.to(DEVICE)
            model.eval()

            MNIST_MODELS[name] = model
            MNIST_MODEL_STATUS[name] = "Loaded"

            print(f"[SUCCESS] MNIST {name} loaded")

        except Exception as error:
            MNIST_MODEL_STATUS[name] = "Unavailable"
            print(f"[ERROR] MNIST {name}: {error}")

    print(
        "Successfully loaded:",
        len(MNIST_MODELS),
        "/",
        len(MNIST_MODEL_CONFIG)
    )
    print("=" * 55)


# --------------------------------------------------
# LOAD REAL EVALUATION RESULTS
# --------------------------------------------------

def get_mnist_evaluation():

    if not RESULTS_FILE.exists():
        return {}

    try:
        with open(RESULTS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError) as error:
        print("[ERROR] MNIST evaluation JSON:", error)
        return {}


# --------------------------------------------------
# MNIST DASHBOARD
# --------------------------------------------------

@mnist_bp.route("/mnist")
def mnist_dashboard():

    evaluation = get_mnist_evaluation()

    return render_template(
        "mnist.html",
        evaluation=evaluation,
        model_status=MNIST_MODEL_STATUS
    )


# --------------------------------------------------
# MNIST MODEL STATUS API
# --------------------------------------------------

@mnist_bp.route("/api/mnist/status")
def mnist_status():

    return jsonify({
        "device": str(DEVICE),
        "loaded_models": len(MNIST_MODELS),
        "total_models": len(MNIST_MODEL_CONFIG),
        "models": MNIST_MODEL_STATUS
    })


# --------------------------------------------------
# MNIST EVALUATION API
# --------------------------------------------------

@mnist_bp.route("/api/mnist/evaluation")
def mnist_evaluation():

    evaluation = get_mnist_evaluation()

    if not evaluation:
        return jsonify({
            "success": False,
            "error": "MNIST evaluation results are unavailable."
        }), 404

    return jsonify(evaluation)


# --------------------------------------------------
# HANDWRITTEN DIGIT PREDICTION
# --------------------------------------------------

@mnist_bp.route("/mnist/predict", methods=["POST"])
def mnist_predict():

    uploaded_file = request.files.get("mnist_image")

    if uploaded_file is None:
        uploaded_file = request.files.get("image")

    if uploaded_file is None or uploaded_file.filename == "":
        return jsonify({
            "success": False,
            "error": "Please select a handwritten digit image."
        }), 400

    if not MNIST_MODELS:
        return jsonify({
            "success": False,
            "error": "MNIST models are not loaded."
        }), 503

    try:
        image = Image.open(uploaded_file.stream).convert("L")

        # Match the preprocessing used by the MNIST CLI predictor.
        background_pixel = image.resize((1, 1)).getpixel((0, 0))

        if background_pixel > 127:
            image = ImageOps.invert(image)

        image_tensor = MNIST_TRANSFORM(image)
        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        filename = secure_filename(uploaded_file.filename)

        if not filename:
            filename = "digit.png"

        filename = f"{uuid.uuid4().hex}_{filename}"

        upload_folder = Path(
            current_app.config["UPLOAD_FOLDER"]
        )

        upload_folder.mkdir(parents=True, exist_ok=True)

        preview_path = upload_folder / filename

        image.convert("RGB").save(preview_path)

        results = {}

        with torch.no_grad():

            for model_name, model in MNIST_MODELS.items():

                outputs = model(image_tensor)
                probabilities = F.softmax(outputs, dim=1)[0]

                predicted_digit = int(
                    torch.argmax(probabilities).item()
                )

                results[model_name] = {
                    "prediction": predicted_digit,
                    "confidence": round(
                        float(probabilities[predicted_digit].item()) * 100,
                        2
                    ),
                    "probabilities": [
                        round(float(value.item()) * 100, 2)
                        for value in probabilities
                    ]
                }

        return jsonify({
            "success": True,
            "image": "/static/uploads/" + filename,
            "results": results,
            "models_used": len(results)
        })

    except Exception as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 500
