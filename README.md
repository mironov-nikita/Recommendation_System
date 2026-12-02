# Recommendation System

Movie recommendations on MovieLens-100k (943 users, 1682 movies, 100k ratings), built with PyTorch.
The task is top-K: for every user, pick 10 movies he hasn't watched yet that he is most likely to watch next.

```text
$ python recommend.py --user 42
User 42 rated 221 movies, the last ones:
  5/5  Full Monty, The (1997)
  4/5  Wedding Singer, The (1998)
  4/5  Lone Star (1996)
  5/5  As Good As It Gets (1997)
  1/5  Dracula: Dead and Loving It (1995)

Recommended:
  Pretty Woman (1990)
  Grease (1978)
  Phenomenon (1996)
  First Wives Club, The (1996)
  Mary Poppins (1964)
  ...
```

## Results

Leave-one-out: the last movie of every user (by time) is the test, the one before it is validation.
Movies the user already watched are removed from recommendations.

| Model | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---|---|---|---|
| Popularity (baseline) | 0.0859 | 0.0439 | 0.1273 | 0.0542 |
| Two towers (lr 1e-3, not tuned) | 0.1050 | 0.0503 | 0.1697 | 0.0666 |
| **Matrix factorization + BPR** | **0.1304** | **0.0697** | **0.2047** | **0.0881** |

MF is ~50% better than the baseline. Two towers with user features (age, gender, occupation) and movie genres
didn't beat plain MF: on this dataset ids already tell more than these features. Probably they would help
with cold start (new users and movies), but that's not what this split checks.

The epoch and hyperparameters are chosen on validation, test is used only for the final numbers.

## How it works

- **Data** (`Data.py`): downloads MovieLens, loads ratings, users and movies, splits train / val / test.
- **Training** (`train.py`): BPR loss. For every (user, watched movie) a random movie the user didn't watch is sampled,
  and the model learns to give the watched one a higher score. Ratings themselves are not used, only the fact that the user watched the movie.
- **Models** (`Model.py`):
  - `MatrixFactorization`: user vector · movie vector + movie bias
  - `TwoTowersModel`: the same, but vectors come from two small networks (towers). User tower gets id + age group + gender + occupation, movie tower gets id + genres.
- **Metrics** (`Metrics.py`): HitRate, Precision, Recall, NDCG @K.
- **Baseline** (`Baseline.py`): the most popular movies the user hasn't watched.

## Usage

```
pip install -r requirements.txt
python Baseline.py
python train.py                    # matrix factorization
python train.py --model twotower   # two towers
python recommend.py --user 42
```

Training takes ~1.5 min on a laptop CPU.

## Ideas

- tune two towers properly (it's slower, so I didn't do the full search)
- hard negatives instead of random ones
- check cold start: users with only a few ratings
