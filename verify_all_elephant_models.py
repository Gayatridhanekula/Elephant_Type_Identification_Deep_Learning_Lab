import os
import torch

from models.cnn import ElephantCNN
from models.lenet5 import LeNet5
from models.alexnet import ElephantAlexNet
from models.vgg import ElephantVGG16
from resnet.resnet18 import ElephantResNet18
from models.gru import ElephantGRU
from models.lstm import ElephantLSTM


torch.set_num_threads(2)

DEVICE = torch.device("cpu")

MODEL_CONFIGS = [
    ("CNN", ElephantCNN, "models/elephant_cnn.pth"),
    ("LeNet-5", LeNet5, "models/lenet5_elephant.pth"),
    ("AlexNet", ElephantAlexNet, "models/alexnet_trained.pth"),
    ("VGG16", ElephantVGG16, "models/vgg16_elephant.pth"),
    ("ResNet18", ElephantResNet18, "resnet/resnet18_trained.pth"),
    ("GRU", ElephantGRU, "models/gru_trained.pth"),
    ("LSTM", ElephantLSTM, "models/lstm_elephant.pth"),
]


def verify_model(name, model_class, checkpoint_path):

    print("\n" + "=" * 60)
    print("VERIFYING:", name)
    print("=" * 60)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            "Checkpoint not found: " + checkpoint_path
        )

    model = model_class(num_classes=2).to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint, strict=True)
    model.eval()

    sample = torch.randn(1, 3, 224, 224).to(DEVICE)

    with torch.no_grad():
        output = model(sample)

    print("Checkpoint:", checkpoint_path)
    print("Input Shape:", tuple(sample.shape))
    print("Output Shape:", tuple(output.shape))
    print("Device:", DEVICE)
    print("Strict Checkpoint Loading: SUCCESS")

    if tuple(output.shape) != (1, 2):
        raise RuntimeError(
            name + " produced an unexpected output shape."
        )

    print(name, "VERIFIED SUCCESSFULLY!")


def main():

    print("=" * 60)
    print("ELEPHANT TYPE IDENTIFICATION")
    print("SEVEN MODEL CHECKPOINT VERIFICATION")
    print("=" * 60)

    successful = []
    failed = []

    for name, model_class, checkpoint_path in MODEL_CONFIGS:

        try:
            verify_model(name, model_class, checkpoint_path)
            successful.append(name)

        except Exception as error:
            failed.append((name, str(error)))

            print("\nVERIFICATION FAILED:", name)
            print("Reason:", error)

    print("\n" + "=" * 60)
    print("FINAL VERIFICATION REPORT")
    print("=" * 60)

    print("Successful Models:", len(successful), "/ 7")

    for name in successful:
        print("[SUCCESS]", name)

    for name, error in failed:
        print("[FAILED]", name, "-", error)

    if len(successful) == 7:
        print("\nALL SEVEN MODELS VERIFIED SUCCESSFULLY!")
    else:
        print("\nSOME MODELS NEED ATTENTION.")


if __name__ == "__main__":
    main()