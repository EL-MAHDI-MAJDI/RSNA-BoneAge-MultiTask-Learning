import torch

from src.models.multitask_model import MultiTaskModel
from src.models.losses import MultiTaskLoss

from src.data.dataloader import create_dataloaders

from src.training.train import train_one_epoch
from src.training.validate import validate


device = "cuda" if torch.cuda.is_available() else "cpu"


model = MultiTaskModel(
    backbone="vgg16"
)

model.to(device)



criterion = MultiTaskLoss()


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0001
)



train_loader, val_loader, test_loader = create_dataloaders(
    "dataset/metadata/train.csv",
    "dataset/metadata/val.csv",
    "dataset/metadata/test.csv",
    model_name="vgg16",
    batch_size=32
)



epochs = 30


best_loss = float("inf")



for epoch in range(epochs):


    train_loss = train_one_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
        device
    )


    val_loss = validate(
        model,
        val_loader,
        criterion,
        device
    )


    print(
        f"""
        Epoch {epoch+1}/{epochs}
        Train Loss : {train_loss:.4f}
        Val Loss   : {val_loss:.4f}
        """
    )


    if val_loss < best_loss:

        best_loss = val_loss

        torch.save(
            model.state_dict(),
            "checkpoints/vgg16_best.pth"
        )
