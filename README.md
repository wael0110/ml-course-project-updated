# RealEstateIQ — Property Price Prediction & Market Segmentation

Machine Learning course project (team of 6). Using Property Finder Egypt listings we answer two questions:

1. **Regression:** can we predict a property's sale price from its features?
2. **Clustering:** can we discover groups (segments) of similar properties?

## Final deliverables

| Notebook | Goal | Models | Metrics |
|---|---|---|---|
| `notebooks/final/NB1_Clustering.ipynb` | Market segmentation | K-Means, Agglomerative Clustering (Ward), Gaussian Mixture, DBSCAN | Silhouette Score, Davies–Bouldin Index |
| `notebooks/final/NB2_Regression.ipynb` | Sale-price prediction | Linear Regression, Ridge, Lasso, Elastic Net, KNN, Decision Tree, SVR, Random Forest; bonus: Histogram Gradient Boosting, XGBoost | MAE, MSE, RMSE, R² |
| `app.py` (bonus) | Simple GUI: enter a property, get a price estimate | Final XGBoost and K-Means models | |

Both notebooks follow the same nine sections (objective, dataset, EDA, preprocessing, Model 1, Model 2, comparison,
conclusion/limitations, individual contribution notes) and run from the first cell to the last.

## Dataset

* **Source:** Property Finder Egypt listings (`propertyfinder_egypt.csv`), from the public repository
  `Waddah0-0/real-estate-price-prediction` on GitHub (https://github.com/Waddah0-0/real-estate-price-prediction).
* **Shared cleaned dataset** (`data/processed/buy_clean_shared.csv`, 17,865 listings): Buy listings only, missing price/area
  and repeated listings removed, areas under 20 m² and the extreme 0.5% of price per m² on each side removed.
* **Unreliable listings:** 1,171 listings have a placeholder area of exactly 20 m². Their price per m² is about a quarter of the
  normal level (probably a down payment), so both final notebooks remove them: **16,694 listings** are used.
* **Train/test split** for regression: `data/processed/train_ids.csv` and `test_ids.csv` (80/20), shared by every regression model.
  After the removal above: 13,339 training and 3,355 test listings.
* **Clustering dataset** (`data/processed/buy_area_extended_736.csv`): the cleaned dataset with the placeholder area of
  20 m² corrected from the listing text for 736 listings (435 remain flagged as unresolved).
* The raw file is **not** stored in the repository (it is too large for GitHub). Download it into `data/raw/` only if you
  want to re-run Member 1's cleaning or Member 2's area audit; the final notebooks do not need it.

## Results

**Clustering (same 3,000-listing sample for all models)**

| Model | Clusters | Silhouette (higher is better) | Davies–Bouldin (lower is better) | Largest cluster |
|---|---:|---:|---:|---:|
| K-Means | 4 | 0.255 | 1.353 | 55% |
| Agglomerative (Ward) | 4 | 0.227 | 1.408 | 54% |
| Gaussian Mixture (tied) | 4 | 0.203 | 1.708 | 56% |
| DBSCAN (noise ignored) | 2 | 0.403 | 0.876 | 89% |

**K-Means (K = 4)** is the final model. DBSCAN has better numbers only because it puts about 90% of the listings in one cluster.
K-Means on all 16,694 listings: Silhouette 0.253, Davies–Bouldin 1.362. The four segments are Cairo apartments, Cairo villas,
North Coast chalets and Red Sea (Hurghada) apartments. They overlap and are exploratory.

**Regression (same 3,355 test listings, best model first)**

| Model | CV RMSE (log) | R² (log price) | R² (EGP) | MAE (M EGP) | RMSE (M EGP) |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.315 | 0.870 | 0.858 | 3.65 | 9.34 |
| Hist Gradient Boosting | 0.320 | 0.860 | 0.744 | 3.88 | 12.53 |
| Random Forest (tuned) | 0.339 | 0.855 | 0.814 | 3.90 | 10.68 |
| Random Forest (default) | 0.345 | 0.850 | 0.814 | 3.99 | 10.68 |
| SVR (RBF) | 0.356 | 0.826 | 0.791 | 4.43 | 11.34 |
| K-Nearest Neighbours | 0.400 | 0.783 | 0.803 | 4.81 | 11.01 |
| Ridge | 0.406 | 0.771 | 0.654 | 5.23 | 14.59 |
| Elastic Net | 0.406 | 0.771 | 0.653 | 5.23 | 14.60 |
| Lasso | 0.406 | 0.771 | 0.653 | 5.23 | 14.60 |
| Linear Regression | 0.406 | 0.771 | 0.655 | 5.23 | 14.57 |
| Decision Tree | 0.427 | 0.772 | 0.727 | 4.93 | 12.94 |
| Baseline (mean) | - | 0.000 | -0.047 | 10.27 | 25.37 |

**XGBoost** is the final model: it is chosen by the lowest cross-validation error on the training set, and the test set confirms it.
Every model with settings to tune uses `GridSearchCV` (3-fold, training data only). Models are trained on `log1p(price)`, so
metrics are reported on the log scale and in EGP. The individual notebooks used all 17,865 listings, so their numbers are
not directly comparable with this table.

## Project structure

```
data/
  raw/                  original dataset (not in git; download it here if needed)
  processed/            shared cleaned data, split IDs and clustering outputs
notebooks/
  Member_1_Data_Understanding_EDA.ipynb
  individual/           notebooks of Members 2-5 (and Member 6's validation notebook)
  final/                NB1_Clustering.ipynb, NB2_Regression.ipynb  <-- final submission
app.py                  the GUI (Streamlit)
src/realestate.py       data loading, model building and prediction used by the GUI
src/places.py           place names (English and Arabic) for the search, and the governorate cards
assets/areas/           photos of the governorate cards and their credits (credits.csv)
models/                 settings of the final price model (written by NB2) and the cached models
reports/
  figures/final/        plots saved by the notebooks (nb1_*, nb2_*, and the members' plots)
  figures/tables/       result tables (CSV)
requirements.txt
```

## How to run

1. Install Python 3.12 and the packages (on Windows use `py -3.12 -m pip install -r requirements.txt`).
2. Open the project folder in VS Code or Jupyter.
3. Open `notebooks/final/NB1_Clustering.ipynb` (about a minute) and `NB2_Regression.ipynb` (10 to 15 minutes, mostly the
   grid searches) and choose **Restart & Run All**. The project folder is found automatically.

### Run the GUI

```
py -3.12 -m pip install -r requirements.txt
py -3.12 -m streamlit run app.py
```

The browser opens the app by itself (http://localhost:8501). The first start trains the final models and takes one or two minutes;
after that they are loaded from `models/`. The map background needs an internet connection.

* **Price estimate:** type or pick the details of a property and see the predicted price, its likely range and similar listings.
* **Explore listings:** search by governorate or area (English or Arabic) and filter by price range, size range and type.
* **Governorates:** a click on a card fills the search and the location of the price form; a second click clears the search.
* **Dark mode:** the switch at the top right.
* The photos are from Wikimedia Commons under free licences; photographers and licences are in `assets/areas/credits.csv` and in
  the app under **About the model**. If you replace a photo, keep the file name and update that table.

Random seed: `42` everywhere. The final notebooks and the app were last run with pandas 3.0, numpy 2.5,
scikit-learn 1.9, xgboost 3.5 and streamlit 1.69.

## Team

| Member | Role |
|---|---|
| Member 1 — Basmala | Dataset & Data Lead |
| Member 2 — Raheel | Clustering preprocessing & K-Means |
| Member 3 — Mohamed | Agglomerative Clustering & interpretation |
| Member 4 — Habiba | Regression preprocessing & Linear Regression |
| Member 5 — Peter | Random Forest Regressor |
| Member 6 — Dema | Integration, evaluation & quality lead |

## References

* Property Finder Egypt dataset: https://github.com/Waddah0-0/real-estate-price-prediction
* scikit-learn documentation: https://scikit-learn.org/stable/
* XGBoost documentation: https://xgboost.readthedocs.io/
* Streamlit documentation: https://docs.streamlit.io/
