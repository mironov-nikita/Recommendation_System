import argparse
import copy
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from Data import load_ratings, train_val_test_split
from DataPreparation import BPRDataset, seen_matrix, item_features, user_features
from Metrics import evaluate
from Model import MatrixFactorization, TwoTowersModel

CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"


def top_k_for_all(model, seen, k):
    # top-k movies for every user, without movies the user already watched
    model.eval()
    with torch.no_grad():
        scores = model.score_for_all(torch.arange(seen.shape[0]))
        scores[seen] = -float("inf")
        return scores.topk(k, dim=1).indices.tolist()


def run_metrics(model, seen, relevant, k):
    top = top_k_for_all(model, seen, k)
    return evaluate(lambda user, k: top[user], relevant, k=k)


def train_one_epoch(model, loader, optimizer):
    model.train()
    loader.dataset.sample_negatives()
    total = 0.0
    for users, pos, neg in loader:
        optimizer.zero_grad()
        # BPR: the watched movie should get a higher score than a random one
        loss = -F.logsigmoid(model(users, pos) - model(users, neg)).mean()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


def build_model(name, n_users, n_items, dim):
    if name == "mf":
        return MatrixFactorization(n_users, n_items, dim)
    return TwoTowersModel(n_users, n_items, user_features(), item_features(), dim)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mf", "twotower"], default="mf")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    ratings = load_ratings()
    n_users, n_items = ratings["user"].max() + 1, ratings["item"].max() + 1
    train, val, test = train_val_test_split(ratings)

    seen_train = seen_matrix(train, n_users, n_items)
    seen_train_val = seen_matrix(pd.concat([train, val]), n_users, n_items)
    val_relevant = val.groupby("user")["item"].apply(set).to_dict()
    test_relevant = test.groupby("user")["item"].apply(set).to_dict()

    loader = DataLoader(BPRDataset(train, seen_train), batch_size=1024, shuffle=True)
    model = build_model(args.model, n_users, n_items, args.dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_ndcg, best_state, best_epoch = -1, None, 0
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, loader, optimizer)
        val_scores = run_metrics(model, seen_train, val_relevant, k=10)
        print(f"Epoch {epoch:2d} | loss {loss:.4f} | val HR@10 {val_scores['hit_rate']:.4f} NDCG@10 {val_scores['ndcg']:.4f}")
        # keep the epoch with the best validation NDCG, test is not used for any decisions
        if val_scores["ndcg"] > best_ndcg:
            best_ndcg, best_epoch = val_scores["ndcg"], epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_DIR / f"{args.model}.pt")

    print(f"\nBest epoch: {best_epoch}. Test:")
    for k in (10, 20):
        scores = run_metrics(model, seen_train_val, test_relevant, k=k)
        print(f"K={k}: " + "  ".join(f"{n}={v:.4f}" for n, v in scores.items()))


if __name__ == "__main__":
    main()
