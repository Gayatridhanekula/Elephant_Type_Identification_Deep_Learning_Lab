
import torch
import torch.nn as nn


class ElephantRNN(nn.Module):

    def __init__(self, num_classes=2):

        super(ElephantRNN, self).__init__()

        # Vanilla RNN layer
        self.rnn = nn.RNN(
            input_size=672,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            nonlinearity="tanh"
        )

        # Fully connected classification layer
        self.fc = nn.Linear(
            128,
            num_classes
        )

    def forward(self, x):

        # Input shape:
        # (batch_size, 3, 224, 224)

        batch_size = x.size(0)

        # Convert image into sequence
        # (B, 3, 224, 224) -> (B, 224, 672)

        x = x.permute(0, 2, 1, 3)

        x = x.reshape(
            batch_size,
            224,
            672
        )

        # Process sequence through Vanilla RNN
        output, hidden = self.rnn(x)

        # Get the final hidden state
        final_hidden = hidden[-1]

        # Classification
        output = self.fc(final_hidden)

        return output


# Test model independently
if __name__ == "__main__":

    DEVICE = torch.device("cpu")

    model = ElephantRNN(num_classes=2).to(DEVICE)

    dummy_input = torch.randn(
        1, 3, 224, 224
    ).to(DEVICE)

    output = model(dummy_input)

    print("Vanilla RNN Model Verification")
    print("-" * 40)
    print("Input Shape:", dummy_input.shape)
    print("Output Shape:", output.shape)
    print("Model:", model)
    print("Classes: African, Asian")
    print("RNN verification completed!")
