from torch.utils.data import DataLoader

from .dataset import RSNABoneAgeDataset



def create_dataloaders(
    train_csv,
    val_csv,
    image_dir,
    train_transform,
    val_transform,
    batch_size=16
):


    train_dataset = RSNABoneAgeDataset(
        csv_file=train_csv,
        image_dir=image_dir,
        transform=train_transform
    )


    val_dataset = RSNABoneAgeDataset(
        csv_file=val_csv,
        image_dir=image_dir,
        transform=val_transform
    )



    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )


    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )


    return (
        train_loader,
        val_loader
    )