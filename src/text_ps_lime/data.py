import os

import pandas as pd
from datasets import load_dataset

from .config import RAW_DATA_DIR

DATASET_NAME = "dair-ai/emotion"
SPLITS = ["train", "validation", "test"]


def download_dataset(dataset_name=DATASET_NAME, cache_dir=RAW_DATA_DIR):
    dataset = load_dataset(dataset_name, cache_dir=cache_dir)

    df = pd.concat(
        {split: ds.to_pandas() for split, ds in dataset.items()},
        names=["split"],
    ).reset_index(level=0)

    return df


def save_dataset(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_parquet(path)


def split_dataset(df):
    return tuple(df[df.split == split].reset_index(drop=True) for split in SPLITS)
