import torch.nn as nn
from .backbones import get_backbone
class MultiTaskModel(nn.Module):

    """
    Multi-task CNN model for RSNA Bone Age Dataset

    Tasks:
        1. Sex Classification
        2. Bone Age Regression
    """


    def __init__(
        self,
        backbone="resnet50",
        num_sex_classes=2
    ):

        super().__init__()



        # Load CNN backbone

        self.backbone, features = get_backbone(
            backbone
        )



        # =========================
        # Sex Classification Head
        # =========================

        self.sex_head = nn.Sequential(

            nn.Linear(
                features,
                512
            ),

            nn.ReLU(),

            nn.Dropout(0.3),


            nn.Linear(
                512,
                num_sex_classes
            )
        )



        # =========================
        # Bone Age Regression Head
        # =========================

        self.bone_age_head = nn.Sequential(

            nn.Linear(
                features,
                512
            ),

            nn.ReLU(),

            nn.Dropout(0.3),


            nn.Linear(
                512,
                1
            )
        )



    def forward(self, x):


        # Extract CNN features

        features = self.backbone(x)



        # Classification output

        sex = self.sex_head(
            features
        )



        # Regression output

        bone_age = self.bone_age_head(
            features
        )



        return sex, bone_age