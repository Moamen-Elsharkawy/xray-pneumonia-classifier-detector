import os
import pandas as pd
from src.config import INPUT_DIR, LABEL_PATH

def explore_dataset():
    files = os.listdir(INPUT_DIR)

    print("Total images:", len(files))
    print("First file:", files[0])

    df = pd.read_csv(LABEL_PATH)

    print(df.head())
    print(df["Target"].value_counts())

    return df