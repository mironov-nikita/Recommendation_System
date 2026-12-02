import io
import requests
from pathlib import Path
import zipfile

import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = Path(__file__).resolve().parent / "data"

GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
    "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


def download_movielens() -> Path:
    data_file = DATA_DIR / "ml-100k"
    if data_file.exists():
        return data_file

    DATA_DIR.mkdir(exist_ok=True)
    response = requests.get(URL)
    response.raise_for_status()

    zipfile.ZipFile(io.BytesIO(response.content)).extractall(DATA_DIR)
    return data_file


def load_ratings() -> pd.DataFrame:
    path = download_movielens() / "u.data"
    df = pd.read_csv(path, sep="\t", names=["user", "item", "ratings", "timestamp"])

    # ids in the dataset start from 1
    df["user"] -= 1
    df["item"] -= 1
    return df


def load_items() -> pd.DataFrame:
    # item | title | release date | video release date | url | 19 genre flags
    path = download_movielens() / "u.item"
    columns = ["item", "title", "release", "video_release", "url"] + GENRES
    df = pd.read_csv(path, sep="|", names=columns, encoding="latin-1")
    df["item"] -= 1
    return df[["item", "title"] + GENRES]


def load_users() -> pd.DataFrame:
    # user | age | gender | occupation | zip code
    path = download_movielens() / "u.user"
    df = pd.read_csv(path, sep="|", names=["user", "age", "gender", "occupation", "zip"])
    df["user"] -= 1

    # turn everything into small integer ids for embeddings
    df["age_group"] = pd.cut(df["age"], bins=[0, 18, 25, 35, 45, 50, 56, 100], labels=False)
    df["gender"] = (df["gender"] == "F").astype(int)
    df["occupation"] = df["occupation"].astype("category").cat.codes
    return df[["user", "age_group", "gender", "occupation"]]


def leave_one_out_split(df: pd.DataFrame):
    # the last rated movie of every user goes to test
    df = df.sort_values(["user", "timestamp"])
    test = df.groupby("user").tail(1)
    train = df.drop(test.index)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def train_val_test_split(df: pd.DataFrame):
    # last movie -> test, the one before it -> validation (to choose the epoch without looking at test)
    train, test = leave_one_out_split(df)
    train, val = leave_one_out_split(train)
    return train, val, test


if __name__ == "__main__":
    train, val, test = train_val_test_split(load_ratings())
    print(len(train), len(val), len(test))
    print(load_items().head())
    print(load_users().head())
