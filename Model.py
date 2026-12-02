import torch
from torch import nn


class Recommender(nn.Module):
    # score(u, i) = <user vector, item vector> + item bias
    # (user bias doesn't change the order of movies for one user, so it's useless for ranking)
    # subclasses only say where the vectors come from
    def user_vectors(self, users):
        raise NotImplementedError

    def item_vectors(self, items):
        raise NotImplementedError

    def forward(self, users, items):
        u = self.user_vectors(users)
        i, bias = self.item_vectors(items)
        return (u * i).sum(-1) + bias

    def score_for_all(self, users):
        # scores for all movies at once, shape (len(users), n_items)
        i, bias = self.item_vectors(torch.arange(self.n_items))
        return self.user_vectors(users) @ i.T + bias


class MatrixFactorization(Recommender):
    def __init__(self, n_users, n_items, dim=64):
        super().__init__()
        self.n_items = n_items
        self.users_emb = nn.Embedding(n_users, dim)
        self.items_emb = nn.Embedding(n_items, dim)
        self.items_bias = nn.Embedding(n_items, 1)
        nn.init.normal_(self.users_emb.weight, std=0.01)
        nn.init.normal_(self.items_emb.weight, std=0.01)
        nn.init.zeros_(self.items_bias.weight)

    def user_vectors(self, users):
        return self.users_emb(users)

    def item_vectors(self, items):
        return self.items_emb(items), self.items_bias(items).squeeze(-1)


class UsersTower(nn.Module):
    # user id + age group + gender + occupation -> vector
    def __init__(self, n_users, user_features, dim=64):
        super().__init__()
        self.register_buffer("features", user_features)
        self.id_emb = nn.Embedding(n_users, dim)
        self.age_emb = nn.Embedding(int(user_features[:, 0].max()) + 1, 16)
        self.gender_emb = nn.Embedding(2, 4)
        self.occupation_emb = nn.Embedding(int(user_features[:, 2].max()) + 1, 16)
        self.mlp = nn.Sequential(
            nn.Linear(dim + 16 + 4 + 16, 128),
            nn.ReLU(),
            nn.Linear(128, dim),
        )

    def forward(self, users):
        f = self.features[users]
        x = torch.cat([
            self.id_emb(users),
            self.age_emb(f[:, 0]),
            self.gender_emb(f[:, 1]),
            self.occupation_emb(f[:, 2]),
        ], dim=-1)
        return self.mlp(x)


class ItemsTower(nn.Module):
    # movie id + genres -> vector
    def __init__(self, n_items, item_features, dim=64):
        super().__init__()
        self.register_buffer("features", item_features)
        self.id_emb = nn.Embedding(n_items, dim)
        self.genres = nn.Linear(item_features.shape[1], 16)
        self.mlp = nn.Sequential(
            nn.Linear(dim + 16, 128),
            nn.ReLU(),
            nn.Linear(128, dim),
        )
        self.bias = nn.Embedding(n_items, 1)
        nn.init.zeros_(self.bias.weight)

    def forward(self, items):
        x = torch.cat([self.id_emb(items), self.genres(self.features[items])], dim=-1)
        return self.mlp(x), self.bias(items).squeeze(-1)


class TwoTowersModel(Recommender):
    # same scoring as MF, only vectors come from towers with features
    def __init__(self, n_users, n_items, user_features, item_features, dim=64):
        super().__init__()
        self.users_tower = UsersTower(n_users, user_features, dim)
        self.items_tower = ItemsTower(n_items, item_features, dim)
        self.n_items = n_items

    def user_vectors(self, users):
        return self.users_tower(users)

    def item_vectors(self, items):
        return self.items_tower(items)


if __name__ == "__main__":
    model = MatrixFactorization(10, 20)
    print(model.score_for_all(torch.tensor([1, 2])).shape)
