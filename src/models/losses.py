import torch.nn as nn



class MultiTaskLoss(nn.Module):

    """
    Multi-task loss for RSNA Bone Age Dataset

    Tasks:
        1. Sex Classification
        2. Bone Age Regression
    """


    def __init__(
        self,
        sex_weight=1.0,
        bone_age_weight=1.0
    ):

        super().__init__()


        # Classification loss

        self.sex_loss_fn = nn.CrossEntropyLoss()


        # Regression loss

        self.bone_age_loss_fn = nn.MSELoss()


        # Weights

        self.sex_weight = sex_weight

        self.bone_age_weight = bone_age_weight



    def forward(
        self,
        sex_pred,
        bone_age_pred,
        sex_true,
        bone_age_true
    ):


        # Sex classification

        sex_loss = self.sex_loss_fn(
            sex_pred,
            sex_true
        )


        # Bone age regression

        bone_age_pred = bone_age_pred.squeeze(1)

        bone_age_true = bone_age_true.float()


        bone_age_loss = self.bone_age_loss_fn(
            bone_age_pred,
            bone_age_true
        )



        # Total loss

        total_loss = (
            self.sex_weight * sex_loss
            +
            self.bone_age_weight * bone_age_loss
        )



        losses = {

            "sex_loss": sex_loss.item(),

            "bone_age_loss": bone_age_loss.item(),

            "total_loss": total_loss.item()
        }


        return total_loss, losses