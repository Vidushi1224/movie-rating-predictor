# Movie Rating Predictor

Live app: https://movie-rating-predictor-k97cij9wzejv3ifarevtpv.streamlit.app

Predicts a movie's rating (0-10) from its runtime, release year, budget and genres.

## Dataset
TMDB 5000 Movie Dataset from Kaggle. Download `tmdb_5000_movies.csv` and place it in a `data/` folder.

## What I did
- Cleaned the data: removed movies with fewer than 10 votes and replaced zero budgets and runtimes
- Built features: release year, one-hot encoded genres, language and text length
- Compared Linear Regression with Random Forest

## Results
| Model | MAE | R2 |
|---|---|---|
| Baseline (average) | 0.700 | 0.00 |
| Linear Regression | 0.701 | -0.001 |
| Random Forest (tuned, 5-fold CV) | 0.552 | 0.368 |

Cross-validated MAE: 0.567 (5 folds). Best settings: max_features=sqrt, min_samples_leaf=3.
## Charts
![Rating distribution](images/rating_distribution.png)

![Feature importance](images/feature_importance.png)

![Predicted vs actual](images/predicted_vs_actual.png)

## Run it
```
pip install -r requirements.txt
streamlit run app.py
```

Built by Vidushi Sehrawat