from torchvision import transforms


def get_train_transforms(image_size=224):
    """
    Data augmentation for training.
    Compatible with:
    - VGG16
    - ResNet50
    - DenseNet121
    - InceptionV3 (utiliser image_size=299)
    """

    train_transform = transforms.Compose([

        # Resize
        transforms.Resize((image_size, image_size)),

        # Data augmentation
        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomRotation(degrees=10),

        transforms.RandomAffine(
            degrees=0,
            translate=(0.05, 0.05)
        ),

        # Convert to tensor
        transforms.ToTensor(),

        # ImageNet normalization
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_transform


def get_val_transforms(image_size=224):
    """
    Validation/Test transformations.
    No augmentation.
    """

    val_transform = transforms.Compose([

        transforms.Resize((image_size, image_size)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return val_transform