
import torch
import torch.nn as nn


class ElephantGRU(nn.Module):

    def __init__(self, num_classes=2):
        super(ElephantGRU, self).__init__()

        self.gru = nn.GRU(
            input_size=336,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):

        # Resize images to 112 x 112
        x = torch.nn.functional.interpolate(
            x,
            size=(112, 112),
            mode="bilinear",
            align_corners=False
        )

        # Convert image into a sequence
        batch_size = x.size(0)

        x = x.permute(0, 2, 1, 3)
        x = x.reshape(batch_size, 112, 336)

        # GRU processing
        output, hidden = self.gru(x)

        # Use final sequence output
        features = output[:, -1, :]

        features = self.dropout(features)

        return self.fc(features)


if __name__ == "__main__":

    print("=" * 50)
    print("DEEP LEARNING LAB")
    print("ELEPHANT GRU MODEL")
    print("=" * 50)

    device = torch.device("cpu")

    model = ElephantGRU(num_classes=2).to(device)

    sample = torch.randn(1, 3, 224, 224)

    output = model(sample)

    print("Input Shape:", sample.shape)
    print("Output Shape:", output.shape)
    print("Device:", device)
    print("Classes: African, Asian")
    print("GRU model created successfully!")
