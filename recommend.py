# python recommend.py --user 42   (train the model first: python train.py)
import argparse

import torch

from Data import load_ratings, load_items
from DataPreparation import seen_matrix
from train import build_model, CHECKPOINT_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", type=int, default=0)
    parser.add_argument("--model", choices=["mf", "twotower"], default="mf")
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()

    ratings = load_ratings()
    titles = load_items().set_index("item")["title"]
    n_users, n_items = ratings["user"].max() + 1, ratings["item"].max() + 1

    model = build_model(args.model, n_users, n_items, args.dim)
    model.load_state_dict(torch.load(CHECKPOINT_DIR / f"{args.model}.pt"))
    model.eval()

    history = ratings[ratings["user"] == args.user].sort_values("timestamp")
    print(f"User {args.user} rated {len(history)} movies, the last ones:")
    for _, row in history.tail(5).iterrows():
        print(f"  {row['ratings']}/5  {titles[row['item']]}")

    with torch.no_grad():
        scores = model.score_for_all(torch.tensor([args.user]))[0]
    scores[seen_matrix(ratings, n_users, n_items)[args.user]] = -float("inf")

    print("\nRecommended:")
    for item in scores.topk(args.k).indices.tolist():
        print(f"  {titles[item]}")


if __name__ == "__main__":
    main()
