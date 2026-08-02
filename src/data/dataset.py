import os

import pandas as pd

from PIL import Image

from torch.utils.data import Dataset



class RSNABoneAgeDataset(Dataset):

    """
    RSNA Pediatric Bone Age Dataset

    Output:
        image
        sex
        bone_age

    sex:
        0 = Male
        1 = Female
    """

    def __init__(
        self,
        csv_file,
        image_dir,
        transform=None
    ):

        self.data = pd.read_csv(csv_file)

        self.image_dir = image_dir

        self.transform = transform



    def __len__(self):

        return len(self.data)



    def __getitem__(self, index):

        row = self.data.iloc[index]


        # ==========================
        # Image loading
        # ==========================

        image_id = row["pid"]


        image_path = os.path.join(
            self.image_dir,
            f"{image_id}.png"
        )


        image = Image.open(
            image_path
        ).convert("RGB")



        # ==========================
        # Transform
        # ==========================

        if self.transform:

            image = self.transform(image)



        # ==========================
        # Labels
        # ==========================

        sex = row["female"]

        bone_age = row["bone_age"]



        sex = int(sex)

        bone_age = float(bone_age)



        return (
            image,
            sex,
            bone_age
        )