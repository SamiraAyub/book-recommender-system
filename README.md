# Book Recommendation System

A hybrid book recommender built on the [Book-Crossing dataset](https://www.kaggle.com/datasets/arashnic/book-recommendation-dataset), combining **SVD-based collaborative filtering** with **TF-IDF content-based filtering** and an interactive Jupyter dashboard.

---

## Features

- **Collaborative Filtering** — Matrix factorization via SVD (Surprise library) for users with rating history
- **Content-Based Filtering** — TF-IDF cosine similarity on book title + author for cold-start users
- **Hybrid Mode** — SVD predictions re-ranked with a content similarity bonus when both a user ID and seed book are provided
- **Interactive Dashboard** — ipywidgets UI to get recommendations, search books by title, and explore user history

---

## Dataset

Download from Kaggle using the provided setup cells:

```bash
kaggle datasets download -d arashnic/book-recommendation-dataset
```

Three CSV files are used: `Books.csv`, `Users.csv`, and `Ratings.csv`.

---

## Requirements

```bash
pip install scikit-surprise pandas numpy matplotlib seaborn scikit-learn ipywidgets kaggle
pip install "numpy<2" --force-reinstall --no-deps
```

> Developed and tested on **Google Colab**.

---

## Usage

Run the notebook cells in order (Steps 1–10):

| Step | Description |
|------|-------------|
| 1 | Install libraries & imports |
| 2 | Load dataset |
| 3 | Exploratory data analysis |
| 4 | Preprocessing & density filtering |
| 5 | Train SVD model + evaluate |
| 6 | Build TF-IDF content model |
| 7 | Hybrid recommender logic |
| 8 | Demo recommendations |
| 9 | Evaluation summary (RMSE, MAE, Precision@10, Recall@10) |
| 10 | Interactive dashboard |

### Getting Recommendations

```python
# Collaborative filtering (existing user)
hybrid_recommend(user_id=277427, n=10)

# Content-based (cold start)
hybrid_recommend(seed_isbn="0316769177", n=10)

# Hybrid
hybrid_recommend(user_id=277427, seed_isbn="0316769177", n=10)
```

---

## Evaluation

| Metric | Description |
|--------|-------------|
| RMSE / MAE | Prediction accuracy on 20% test split |
| Precision@10 | Fraction of top-10 recs rated ≥ 7 |
| Recall@10 | Coverage of relevant books in top-10 |

5-fold cross-validation is also included for robust RMSE/MAE estimates.

---

## Project Structure

```
book_recommender_system.ipynb   # Main notebook
```
