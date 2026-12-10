
# DEEP LEARNING LAB
# Elephant Type Identification
# PyTorch Dataset Loader

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Original elephant dataset location
DATASET_PATH = r"C:\Users\Gayatri\Downloads\archive\dataset"

# Image settings
IMAGE_SIZE = 224
BATCH_SIZE = 16

# Training image transformations
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Testing image transformations
test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def get_data_loaders():

    train_dataset = datasets.ImageFolder(
        root=DATASET_PATH + r"\train",
        transform=train_transform
    )

    test_dataset = datasets.ImageFolder(
        root=DATASET_PATH + r"\test",
        transform=test_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    return train_loader, test_loader


if __name__ == "__main__":

    print("======================================")
    print("          DEEP LEARNING LAB")
    print("       ELEPHANT DATASET LOADER")
    print("======================================")

    train_loader, test_loader = get_data_loaders()

    print("\nClass Mapping:", train_loader.dataset.class_to_idx)

    print("\nTraining Images:", len(train_loader.dataset))
    print("Testing Images:", len(test_loader.dataset))

    print("\nTraining Batches:", len(train_loader))
    print("Testing Batches:", len(test_loader))

    images, labels = next(iter(train_loader))

    print("\nSample Image Shape:", images.shape)
    print("Sample Labels:", labels)

    print("\nDataset loading completed successfully!")
