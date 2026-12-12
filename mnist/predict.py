
import os
import sys
import argparse

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from model import MNIST_MLP, MNIST_CNN

CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")

DEVICE = torch.device("cpu")
CLASS_NAMES = [str(i) for i in range(10)]

torch.set_num_threads(2)


def load_models():
    models = {
        "MLP": MNIST_MLP(num_classes=10),
        "CNN": MNIST_CNN(num_classes=10)
    }

    checkpoint_files = {
        "MLP": "mnist_mlp.pth",
        "CNN": "mnist_cnn.pth"
    }

    for name, model in models.items():
        checkpoint_path = os.path.join(
            CHECKPOINT_DIR,
            checkpoint_files[name]
        )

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

    return models


def preprocess_image(image_path):
    if not os.path.exists(image_path):
        raise FileNotFoundError(
            "Image file not found: " + image_path
        )

    image = Image.open(image_path).convert("L")

    # Detect white-background images and invert them.
    grayscale = ImageOps.grayscale(image)
    background = grayscale.resize((1, 1)).getpixel((0, 0))

    if background > 127:
        grayscale = ImageOps.invert(grayscale)

    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    image_tensor = transform(grayscale)
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor.to(DEVICE)


def predict_digit(model, image_tensor):
    model.eval()

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    return (
        predicted_class.item(),
        confidence.item() * 100,
        probabilities.squeeze(0).cpu().tolist()
    )


def main():
    parser = argparse.ArgumentParser(
        description="MNIST Handwritten Digit Prediction"
    )

    parser.add_argument(
        "image",
        help="Path to the handwritten digit image"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("MNIST HANDWRITTEN DIGIT IDENTIFICATION")
    print("=" * 60)

    models = load_models()
    image_tensor = preprocess_image(args.image)

    print("\nImage:", os.path.abspath(args.image))
    print("Input Shape:", tuple(image_tensor.shape))
    print("Device:", DEVICE)

    print("\n" + "-" * 60)
    print("PREDICTION RESULTS")
    print("-" * 60)

    for model_name, model in models.items():
        digit, confidence, probabilities = predict_digit(
            model,
            image_tensor
        )

        print("\nModel:", model_name)
        print("Predicted Digit:", digit)
        print("Confidence: {:.2f}%".format(confidence))

        print("Digit Probabilities:")

        for class_index, probability in enumerate(probabilities):
            print(
                "Digit {}: {:.2f}%".format(
                    class_index,
                    probability * 100
                )
            )

    print("\n" + "=" * 60)
    print("DIGIT PREDICTION COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
