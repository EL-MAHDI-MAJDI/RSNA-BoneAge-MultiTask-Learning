import pandas as pd
from sklearn.model_selection import train_test_split

def split_dataset(metadata_path, test_size=0.2, val_size=0.1):
    data = pd.read_csv(metadata_path)
    train_val, test = train_test_split(data, test_size=test_size, random_state=42)
    train, val = train_test_split(train_val, test_size=val_size/(1-test_size), random_state=42)
    
    train.to_csv('dataset/metadata/train.csv', index=False)
    val.to_csv('dataset/metadata/val.csv', index=False)
    test.to_csv('dataset/metadata/test.csv', index=False)
    return train, val, test