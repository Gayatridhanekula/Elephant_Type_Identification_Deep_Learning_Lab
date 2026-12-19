
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.vgg import ElephantVGG16


def check_checkpoint():

    model_path = PROJECT_ROOT / "models" / "vgg16_elephant.pth"

    print("=" * 50)
    print("VGG16 CHECKPOINT VERIFICATION")
    print("=" * 50)

    if not model_path.exists():
        print("Checkpoint not found:", model_path)
        return

    try:
        model = ElephantVGG16(num_classes=2)

        state_dict = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(state_dict)
        model.eval()

        sample = torch.randn(1, 3, 112, 112)

        with torch.no_grad():
            output = model(sample)

        print("\nCHECKPOINT LOADED SUCCESSFULLY!")
        print("Input Shape:", sample.shape)
        print("Output Shape:", output.shape)
        print("Classes: African, Asian")
        print("VGG16 MODEL IS READY!")

    except Exception as error:
        print("\nCHECKPOINT VERIFICATION FAILED!")
        print("Reason:", error)


if __name__ == "__main__":
    check_checkpoint()
