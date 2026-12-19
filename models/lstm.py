
# ==========================================================
# DEEP LEARNING LAB
# ELEPHANT TYPE IDENTIFICATION
# LSTM MODEL USING PYTORCH
# ==========================================================

import torch
import torch.nn as nn


class ElephantLSTM(nn.Module):

    def __init__(
        self,
        num_classes=2,
        input_size=64,
        hidden_size=128,
        num_layers=2,
        dropout=0.3
    ):

        super(ElephantLSTM, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Extract a compact feature vector from each image row.
        # Input images are resized to 112 x 112.
        self.row_feature_extractor = nn.Sequential(

            nn.Linear(112, input_size),
            nn.ReLU(),

            nn.Linear(input_size, input_size),
            nn.ReLU()
        )

        # LSTM processes the sequence of image rows.
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        # Classification layers
        self.classifier = nn.Sequential(

            nn.Linear(hidden_size, 64),
            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        # Expected input: [batch, channels, height, width]
        # Convert RGB images to grayscale.
        x = x.mean(dim=1)

        # Resize images to 112 x 112 if necessary.
        x = nn.functional.interpolate(
            x.unsqueeze(1),
            size=(112, 112),
            mode="bilinear",
            align_corners=False
        ).squeeze(1)

        # Each image row becomes one sequence step.
        # Shape: [batch, 112, 112]
        x = self.row_feature_extractor(x)

        # Shape: [batch, 112, input_size]
        lstm_output, (hidden_state, cell_state) = self.lstm(x)

        # Use the final layer's hidden state.
        final_hidden = hidden_state[-1]

        # Predict African or Asian.
        output = self.classifier(final_hidden)

        return output


# ==========================================================
# MODEL TEST
# ==========================================================

if __name__ == "__main__":

    model = ElephantLSTM(num_classes=2)

    sample_images = torch.randn(4, 3, 112, 112)

    with torch.no_grad():

        predictions = model(sample_images)

    print("=" * 55)
    print("ELEPHANT LSTM MODEL TEST")
    print("=" * 55)

    print("Input Shape:", sample_images.shape)
    print("Output Shape:", predictions.shape)

    print("Classes: African, Asian")
    print("LSTM Layers:", model.num_layers)
    print("Hidden Size:", model.hidden_size)

    print("\nLSTM MODEL WORKING SUCCESSFULLY!")
