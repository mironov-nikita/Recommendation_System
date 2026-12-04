import torch
import pandas as pd

from Data import GENRES, load_items, load_users


class BPRDataset(torch.utils.data.Dataset):
    def __init__(self, data: pd.DataFrame, seen: torch.Tensor):
        self.users = torch.tensor(data["user"].values, dtype=torch.long)
        self.items = torch.tensor(data["item"].values, dtype=torch.long)
        self.seen = seen
        self.n_items = seen.shape[1]
        self.sample_negatives()

    def sample_negatives(self):
        negatives = torch.randint(0, self.n_items, (len(self.users),))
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
    seen = torch.zeros(n_users, n_items, dtype=torch.bool)
    seen[torch.tensor(data["user"].values), torch.tensor(data["item"].values)] = True
    return seen


def item_features():
    items = load_items().sort_values("item")
    return torch.tensor(items[GENRES].values, dtype=torch.float32)


def user_features():
    users = load_users().sort_values("user")
    return torch.tensor(users[["age_group", "gender", "occupation"]].values, dtype=torch.long)
