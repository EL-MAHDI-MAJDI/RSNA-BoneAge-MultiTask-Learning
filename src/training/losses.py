import torch.nn as nn


class MultiTaskLoss(nn.Module):

    def __init__(
        self,
        gender_weight=1.0,
        race_weight=1.0,
        age_weight=1.0
    ):

        super().__init__()


        self.gender_loss = nn.CrossEntropyLoss()

        self.race_loss = nn.CrossEntropyLoss()

        self.age_loss = nn.MSELoss()


        self.gender_weight = gender_weight
        self.race_weight = race_weight
        self.age_weight = age_weight



    def forward(
        self,
        gender_pred,
        race_pred,
        age_pred,
        gender_true,
        race_true,
        age_true
    ):


        loss_gender = self.gender_loss(
            gender_pred,
            gender_true
        )


        loss_race = self.race_loss(
            race_pred,
            race_true
        )


        loss_age = self.age_loss(
            age_pred.squeeze(),
            age_true
        )


        total_loss = (
            self.gender_weight * loss_gender
            +
            self.race_weight * loss_race
            +
            self.age_weight * loss_age
        )


        return total_loss, {
            "gender_loss": loss_gender.item(),
            "race_loss": loss_race.item(),
            "age_loss": loss_age.item()
        }