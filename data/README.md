# Ratings for the ranking engine

| File | What it contains | Where to find it |
| --- | --- | --- |
| [`example_ratings.csv`](example_ratings.csv) | Fictional ratings for Alice and Ben to demonstrate the engine | GitHub and the private evaluation package |
| `prepared_ratings.csv` | Individual ratings and preferred ranks from the study | Private evaluation package only, to protect participants’ privacy |

The [notebook](../urban_computing.ipynb) uses `prepared_ratings.csv` when available. Otherwise it runs the example. Its first line of output identifies the file.

Both files use one row per participant and improvement. Keep the survey responses in `prepared_ratings.csv` so they stay out of Git.
