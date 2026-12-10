
# DEEP LEARNING LAB
# Elephant Type Identification
# OR Gate using PyTorch Perceptron

try:
    import torch
except ImportError:
    print("PyTorch is not installed!")
    print("Install using: python -m pip install torch torchvision")
    raise SystemExit

print("PyTorch Version:", torch.__version__)

# OR gate input combinations
inputs = torch.tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
])

# Expected outputs
expected = torch.tensor([0, 1, 1, 1])

# Perceptron weights and bias
weights = torch.tensor([1.0, 1.0])
bias = -0.5

print("\n======================================")
print("          DEEP LEARNING LAB")
print("        OR GATE PERCEPTRON")
print("======================================")

# Calculate predictions
for i in range(len(inputs)):
    total = torch.dot(inputs[i], weights) + bias

    prediction = 1 if total >= 0 else 0

    print(
        f"Input: {inputs[i].tolist()} | "
        f"Expected: {expected[i].item()} | "
        f"Predicted: {prediction}"
    )

print("======================================")
print("OR Gate execution completed!")
