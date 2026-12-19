
# ============================================================
# ELEPHANT TYPE IDENTIFICATION
# DEEP LEARNING LAB
# COMPLETE PYTORCH MODEL CHECKPOINT VERIFICATION
# ============================================================

from pathlib import Path
import torch
import gc
import traceback

# ------------------------------------------------------------
# IMPORT MODEL ARCHITECTURES
# ------------------------------------------------------------

from models.cnn import ElephantCNN
from models.alexnet import ElephantAlexNet
from models.lenet5 import LeNet5
from models.vgg import ElephantVGG16
from models.gru import ElephantGRU
from models.lstm import ElephantLSTM
from resnet.resnet18 import ElephantResNet18


# ------------------------------------------------------------
# PROJECT CONFIGURATION
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parent

DEVICE = torch.device("cpu")

CLASS_NAMES = ["African", "Asian"]

# ------------------------------------------------------------
# MODEL CONFIGURATION
# ------------------------------------------------------------

MODELS = {
    "CNN": (
        ElephantCNN,
        "models/elephant_cnn.pth"
    ),

    "AlexNet": (
        ElephantAlexNet,
        "models/alexnet_trained.pth"
    ),

    "LeNet-5": (
        LeNet5,
        "models/lenet5_elephant.pth"
    ),

    "VGG16": (
        ElephantVGG16,
        "models/vgg16_trained.pth"
    ),

    "ResNet18": (
        ElephantResNet18,
        "resnet/resnet18_trained.pth"
    ),

    "GRU": (
        ElephantGRU,
        "models/gru_trained.pth"
    ),

    "LSTM": (
        ElephantLSTM,
        "models/lstm_elephant.pth"
    )
}


# ------------------------------------------------------------
# CHECKPOINT STATE EXTRACTION
# ------------------------------------------------------------

def extract_state_dict(checkpoint):

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "Checkpoint is not a valid dictionary."
        )

    # Handle common checkpoint wrappers.
    for key in ("state_dict", "model_state_dict"):
        if key in checkpoint:
            checkpoint = checkpoint[key]
            break

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "Could not extract model state dictionary."
        )

    return checkpoint


# ------------------------------------------------------------
# VGG16 CHECKPOINT KEY CORRECTION
# ------------------------------------------------------------

def correct_vgg16_keys(state):

    keys = list(state.keys())

    if keys and all(
        key.startswith("model.")
        for key in keys
    ):

        corrected_state = {
            key[len("model."):]: value
            for key, value in state.items()
        }

        print(
            "VGG16: Removed outer model. key prefix."
        )

        return corrected_state

    return state


# ------------------------------------------------------------
# VERIFY INDIVIDUAL MODEL
# ------------------------------------------------------------

def verify_model(name, model_class, checkpoint_path):

    print("\n" + "-" * 60)
    print("CHECKING:", name)
    print("-" * 60)

    model = None
    state = None

    try:

        checkpoint_file = ROOT / checkpoint_path

        # Check checkpoint existence.
        if not checkpoint_file.exists():

            print("STATUS: CHECKPOINT NOT FOUND")
            print("Expected:", checkpoint_file)

            return False

        print("Checkpoint:", checkpoint_path)

        # Create model architecture.
        model = model_class(
            num_classes=2
        ).to(DEVICE)

        # Load saved checkpoint.
        state = torch.load(
            checkpoint_file,
            map_location=DEVICE,
            weights_only=True
        )

        # Extract state dictionary.
        state = extract_state_dict(state)

        # Correct VGG16 checkpoint prefix.
        if name == "VGG16":

            state = correct_vgg16_keys(state)

        # Strict architecture compatibility check.
        model.load_state_dict(
            state,
            strict=True
        )

        model.eval()

        print("Architecture:", model_class.__name__)
        print("Device:", DEVICE)
        print("Classes:", CLASS_NAMES)
        print("STATUS: CHECKPOINT LOADED SUCCESSFULLY")

        return True

    except Exception as error:

        print("STATUS: VERIFICATION FAILED")
        print("Error:", str(error))

        return False

    finally:

        if model is not None:
            del model

        if state is not None:
            del state

        gc.collect()


# ------------------------------------------------------------
# MAIN VERIFICATION
# ------------------------------------------------------------

def main():

    print("\n" + "=" * 65)
    print("ELEPHANT TYPE IDENTIFICATION")
    print("DEEP LEARNING LAB")
    print("PYTORCH MODEL VERIFICATION")
    print("=" * 65)

    print("\nProject:", ROOT)
    print("Device:", DEVICE)
    print("Classes:", CLASS_NAMES)
    print("Total Models:", len(MODELS))

    results = {}

    # Verify all models.
    for name, (model_class, checkpoint_path) in MODELS.items():

        results[name] = verify_model(
            name,
            model_class,
            checkpoint_path
        )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n\n" + "=" * 65)
    print("FINAL MODEL VERIFICATION REPORT")
    print("=" * 65)

    successful = 0
    failed = 0

    for name, status in results.items():

        if status:

            print(f"{name:<15} : SUCCESS")
            successful += 1

        else:

            print(f"{name:<15} : FAILED")
            failed += 1

    print("\n" + "-" * 65)

    print("Total Models :", len(MODELS))
    print("Successful   :", successful)
    print("Failed       :", failed)

    print("-" * 65)

    if failed == 0:

        print("\nALL SEVEN MODEL CHECKPOINTS LOADED SUCCESSFULLY!")

    else:

        print(
            f"\n{failed} MODEL(S) NEED FURTHER INSPECTION."
        )

    print("\nMODEL VERIFICATION COMPLETED.")
    print("=" * 65)


# ------------------------------------------------------------
# PROGRAM ENTRY POINT
# ------------------------------------------------------------

if __name__ == "__main__":

    main()


