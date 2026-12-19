
# ============================================================
# ELEPHANT TYPE IDENTIFICATION
# TEST FORWARD PASS FOR ALL SEVEN PYTORCH MODELS
# ============================================================

from pathlib import Path
import torch
import gc

from models.cnn import ElephantCNN
from models.alexnet import ElephantAlexNet
from models.lenet5 import LeNet5
from models.vgg import ElephantVGG16
from models.gru import ElephantGRU
from models.lstm import ElephantLSTM
from resnet.resnet18 import ElephantResNet18

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cpu")

MODELS = {
    "CNN": (ElephantCNN, "models/elephant_cnn.pth"),
    "AlexNet": (ElephantAlexNet, "models/alexnet_trained.pth"),
    "LeNet-5": (LeNet5, "models/lenet5_elephant.pth"),
    "VGG16": (ElephantVGG16, "models/vgg16_trained.pth"),
    "ResNet18": (ElephantResNet18, "resnet/resnet18_trained.pth"),
    "GRU": (ElephantGRU, "models/gru_trained.pth"),
    "LSTM": (ElephantLSTM, "models/lstm_elephant.pth"),
}


def load_checkpoint(path):
    state = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(state, dict):
        if "state_dict" in state:
            state = state["state_dict"]
        elif "model_state_dict" in state:
            state = state["model_state_dict"]

    return state


def test_model(name, model_class, checkpoint_path):

    model = None
    state = None

    try:
        print(f"\nTesting {name}...")

        path = ROOT / checkpoint_path

        if not path.exists():
            raise FileNotFoundError(path)

        model = model_class(num_classes=2).to(DEVICE)
        state = load_checkpoint(path)

        if name == "VGG16":
            if all(key.startswith("model.") for key in state):
                state = {
                    key[len("model."):]: value
                    for key, value in state.items()
                }

        model.load_state_dict(state, strict=True)
        model.eval()

        # Dummy image for forward-pass testing.
        sample = torch.randn(1, 3, 224, 224)

        with torch.inference_mode():
            output = model(sample)

        if not isinstance(output, torch.Tensor):
            raise TypeError(
                f"Expected Tensor output, got {type(output).__name__}"
            )

        print("STATUS: FORWARD PASS SUCCESSFUL")
        print("Input shape:", tuple(sample.shape))
        print("Output shape:", tuple(output.shape))

        if output.shape[-1] != 2:
            print("WARNING: Expected two class scores.")

        return True

    except Exception as error:
        print("STATUS: FORWARD PASS FAILED")
        print("ERROR:", error)
        return False

    finally:
        if model is not None:
            del model

        if state is not None:
            del state

        gc.collect()


def main():

    print("=" * 65)
    print("ELEPHANT DEEP LEARNING LAB")
    print("SEVEN MODEL FORWARD PASS TEST")
    print("=" * 65)

    results = {}

    for name, (model_class, checkpoint_path) in MODELS.items():
        results[name] = test_model(
            name,
            model_class,
            checkpoint_path
        )

    print("\n" + "=" * 65)
    print("FORWARD PASS SUMMARY")
    print("=" * 65)

    for name, success in results.items():
        print(
            f"{name:<15}: "
            f"{'SUCCESS' if success else 'FAILED'}"
        )

    print("=" * 65)
    print(
        "Successful:",
        sum(results.values()),
        "out of",
        len(results)
    )


if __name__ == "__main__":
    main()
