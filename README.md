# Recommendation System

Movie recommendations on MovieLens-100k (943 users, 1682 movies, 100k ratings) with pytorch. For every user it picks 10 movies he hasnt watched yet that he will most likely watch next.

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

Results, leave-one-out (last movie of every user by time is test, the one before is validation, movies he already watched are removed):

| Model | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
|---|---|---|---|---|
| Popularity (baseline) | 0.0859 | 0.0439 | 0.1273 | 0.0542 |
| Two towers (lr 1e-3, not tuned) | 0.1050 | 0.0503 | 0.1697 | 0.0666 |
| Matrix factorization + BPR | 0.1304 | 0.0697 | 0.2047 | 0.0881 |

MF is ~50% better than baseline. Two towers with user features (age, gender, occupation) and genres didnt beat plain MF, on this dataset ids already tell more. Maybe they would help with cold start but this split doesnt check it. Epoch and params are chosen on validation, test only for the final numbers.

Training is BPR loss: for every (user, watched movie) a random movie he didnt watch is sampled and the model learns to score the watched one higher. Ratings itself are not used, only the fact that he watched. Model.py has MatrixFactorization (user vector · movie vector + movie bias) and TwoTowersModel (same but vectors come from two small networks, user tower gets id + age + gender + occupation, movie tower id + genres). Metrics.py is HitRate, Precision, Recall, NDCG @K, Baseline.py just recommends most popular movies.

```
pip install -r requirements.txt
python Baseline.py
python train.py
python train.py --model twotower
python recommend.py --user 42
```

Training takes ~1.5 min on laptop cpu.

TODO: tune two towers properly, hard negatives instead of random, check cold start
