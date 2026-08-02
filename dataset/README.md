# Dataset

This project uses the **RSNA Pediatric Bone Age Challenge Dataset**, which is **not included** in this repository due to its size.

## Download

You can download the dataset from:

- Kaggle: https://www.kaggle.com/datasets/vaillant/rsna-pediatric-bone-age-challenge-n1200

## Folder Structure

After downloading, organize the dataset as follows:

```text
dataset/
│
├── metadata/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
│
└── RSNA_BoneAge/
    └── images/
        ├── 1.png
        ├── 2.png
        ├── ...
```

The metadata files (`train.csv`, `val.csv`, and `test.csv`) are generated during the preprocessing step.