import torch
import pandas as pd

from Data import GENRES, load_items, load_users


class BPRDataset(torch.utils.data.Dataset):
    # (user, movie he watched, random movie he didn't watch)
    # the rating itself is not used: for top-K recommendations it's enough to know that the user watched the movie
    def __init__(self, data: pd.DataFrame, seen: torch.Tensor):
        self.users = torch.tensor(data["user"].values, dtype=torch.long)
        self.items = torch.tensor(data["item"].values, dtype=torch.long)
        self.seen = seen
        self.n_items = seen.shape[1]
        self.sample_negatives()

    def sample_negatives(self):
        # called before every epoch so the model sees different negatives
        negatives = torch.randint(0, self.n_items, (len(self.users),))
        # resample the ones that the user actually watched (a few tries is enough, collisions are rare)
        for _ in range(10):
            bad = self.seen[self.users, negatives]
            if not bad.any():
                break
            negatives[bad] = torch.randint(0, self.n_items, (int(bad.sum()),))
        self.negatives = negatives

    def __len__(self):
        return len(self.users)

    def __getitem__(self, index):
        return self.users[index], self.items[index], self.negatives[index]


def seen_matrix(data: pd.DataFrame, n_users, n_items) -> torch.Tensor:
    # seen[u, i] = True if user u rated movie i
    seen = torch.zeros(n_users, n_items, dtype=torch.bool)
    seen[torch.tensor(data["user"].values), torch.tensor(data["item"].values)] = True
    return seen


def item_features():
    # genres as multi-hot vector, shape (n_items, 19)
    items = load_items().sort_values("item")
    return torch.tensor(items[GENRES].values, dtype=torch.float32)


def user_features():
    # (age_group, gender, occupation) for every user, shape (n_users, 3)
    users = load_users().sort_values("user")
    return torch.tensor(users[["age_group", "gender", "occupation"]].values, dtype=torch.long)
