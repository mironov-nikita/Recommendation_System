import pandas as pd

from Data import load_ratings, train_val_test_split
from Metrics import evaluate


class PopularityRecommender:
    # recommends the most popular movies the user hasn't watched yet
    def __init__(self, train: pd.DataFrame, seen: pd.DataFrame):
        self.ranking = train["item"].value_counts().index.tolist()
        self.seen = seen.groupby("user")["item"].apply(set).to_dict()

    def recommend(self, user, k=10):
        seen = self.seen.get(user, set())
        result = []
        for item in self.ranking:
            if item not in seen:
                result.append(item)
                if len(result) == k:
                    break
        return result


if __name__ == "__main__":
    # same split as in train.py, so the numbers can be compared
    train, val, test = train_val_test_split(load_ratings())
    test_relevant = test.groupby("user")["item"].apply(set).to_dict()

    model = PopularityRecommender(train, seen=pd.concat([train, val]))
    for k in (10, 20):
        scores = evaluate(model.recommend, test_relevant, k=k)
        print(f"K={k}: " + "  ".join(f"{n}={v:.4f}" for n, v in scores.items()))
