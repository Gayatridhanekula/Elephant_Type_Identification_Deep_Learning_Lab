# Save trained model safely
model_path = PROJECT_ROOT / "models" / "vgg16_trained.pth"
temp_path = PROJECT_ROOT / "models" / "vgg16_trained_temp.pth"

model_path.parent.mkdir(parents=True, exist_ok=True)

print("\nSaving VGG16 model...")

try:
    torch.save(model.state_dict(), temp_path)
    temp_path.replace(model_path)

    print("\nVGG16 model saved successfully!")
    print("Model Location:", model_path)
    print("Model Size: {:.2f} MB".format(
        model_path.stat().st_size / (1024 * 1024)
    ))

except Exception as error:
    print("\nMODEL SAVING FAILED!")
    print("Reason:", error)

    if temp_path.exists():
        temp_path.unlink()

    raise