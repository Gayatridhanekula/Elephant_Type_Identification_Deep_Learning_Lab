
# DEEP LEARNING LAB
# Elephant Type Identification
# XOR Gate using Multi-Layer Perceptron (PyTorch)

import torch
import torch.nn as nn

# Set random seed for repeatable results
torch.manual_seed(42)

print("PyTorch Version:", torch.__version__)

# XOR gate input combinations
inputs = torch.tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
])

# Expected XOR outputs
expected = torch.tensor([
    [0.0],
    [1.0],
    [1.0],
    [0.0]
])

# Create the MLP model
class XORModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 4),
            nn.Tanh(),
            nn.Linear(4, 1)
        )

    def forward(self, x):
        return self.network(x)


# Create model
model = XORModel()

# Loss function and optimizer
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.03)

print("\n======================================")
print("          DEEP LEARNING LAB")
print("       XOR GATE USING MLP")
print("======================================")

# Train the model
epochs = 3000

for epoch in range(epochs):
    # Forward pass
    outputs = model(inputs)
    loss = criterion(outputs, expected)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Display training progress
    if (epoch + 1) % 500 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {loss.item():.6f}"
        )

# Test the trained model
print("\n========== XOR PREDICTIONS ==========")

model.eval()

with torch.no_grad():
    predictions = torch.sigmoid(model(inputs))

    for i in range(len(inputs)):
        predicted_value = predictions[i].item()
        predicted_class = 1 if predicted_value >= 0.5 else 0

        print(
            f"Input: {inputs[i].tolist()} | "
            f"Expected: {int(expected[i].item())} | "
            f"Predicted: {predicted_class} | "
            f"Confidence: {predicted_value:.4f}"
        )

print("======================================")
print("XOR Gate training and testing completed!")
