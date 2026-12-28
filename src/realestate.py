"""Shared code for the app: loads the cleaned data and builds the two final models.

The price model repeats the final model of NB2 (same rows, features, preprocessing and settings);
the segment model repeats the final K-Means of NB1. Both are trained once and cached in models/.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "buy_area_extended_736.csv"
TRAIN_IDS_FILE = ROOT / "data" / "processed" / "train_ids.csv"
CONFIG_FILE = ROOT / "models" / "price_model_config.json"
MODEL_FILE = ROOT / "models" / "app_models.joblib"
RANDOM_STATE = 42

NUMERIC = ["area_value", "bedrooms_num", "bathrooms_num", "amenities_count",
           "images_count", "lat", "lon", "is_premium"]
CATEGORICAL = ["property_type", "completion_status", "city", "town", "district", "furnished"]
FEATURES = NUMERIC + CATEGORICAL

SEG_LOG = ["price_egp", "area_value"]
SEG_NUMERIC = ["bedrooms_num", "bathrooms_num", "amenities_count", "lat", "lon"]
SEG_CATEGORICAL = ["property_type", "furnished", "completion_status"]


def load_config():
    return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))


def load_listings():
    """Cleaned listings without the 1,171 records whose area was entered as exactly 20 m²."""
    df = pd.read_csv(DATA_FILE, low_memory=False)
    df = df[df["area_value_original"] != 20].reset_index(drop=True)
    df["is_premium"] = df["is_premium"].astype(int)
    for col in CATEGORICAL:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    return df


def _numeric(log=False):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if log:
        steps.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")))
    return Pipeline(steps + [("sc", StandardScaler())])


def _categorical(**encoder_options):
    return Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                     ("ohe", OneHotEncoder(**encoder_options))])


def build_price_model(params):
    prep = ColumnTransformer([
        ("area", _numeric(log=True), ["area_value"]),
        ("num", _numeric(), [c for c in NUMERIC if c != "area_value"]),
        ("cat", _categorical(handle_unknown="infrequent_if_exist", min_frequency=20), CATEGORICAL)])
    return Pipeline([("prep", prep), ("model", XGBRegressor(**params))])


def build_segment_model():
    prep = ColumnTransformer([
        ("log", _numeric(log=True), SEG_LOG),
        ("num", _numeric(), SEG_NUMERIC),
        ("cat", _categorical(handle_unknown="ignore", sparse_output=False), SEG_CATEGORICAL)])
    return Pipeline([("prep", prep), ("model", KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=10))])


def _signature(config):
    """Changes when the settings or the library versions change, so old cached models are never reused."""
    return json.dumps([config["xgb_params"], sklearn.__version__, xgboost.__version__, np.__version__], sort_keys=True)


def get_models(df=None):
    """Return the trained models, training them on the first run (one or two minutes)."""
    config = load_config()
    if MODEL_FILE.exists():
        try:
            saved = joblib.load(MODEL_FILE)
            if saved["signature"] == _signature(config):
                return saved
        except Exception:
            pass  # file from another library version: train again
    df = load_listings() if df is None else df
    train_ids = set(pd.read_csv(TRAIN_IDS_FILE)["listing_id"])
    train = df[df["listing_id"].isin(train_ids)]
    price_model = build_price_model(config["xgb_params"]).fit(train[FEATURES], np.log1p(train["price_egp"]))

    segment_model = build_segment_model()
    labels = segment_model.fit_predict(df[SEG_LOG + SEG_NUMERIC + SEG_CATEGORICAL])
    names = {}
    for cluster, group in df.groupby(labels):
        names[int(cluster)] = f"{group['city'].mode()[0]} {group['property_type'].mode()[0]}s"
    saved = {"signature": _signature(config), "price": price_model, "segment": segment_model,
             "segment_names": names, "labels": labels}
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(saved, MODEL_FILE, compress=3)
    return saved


def predict_price(models, config, listing):
    """Predicted price with its 80% range, in EGP. `listing` is a dict of FEATURES."""
    row = pd.DataFrame([listing])[FEATURES]
    row[CATEGORICAL] = row[CATEGORICAL].astype(object).where(row[CATEGORICAL].notna(), np.nan)
    log_price = float(models["price"].predict(row)[0])
    return tuple(float(np.expm1(log_price + shift)) for shift in (0, config["range_log_q10"], config["range_log_q90"]))


def predict_segment(models, listing, price):
    row = pd.DataFrame([{**listing, "price_egp": price}])[SEG_LOG + SEG_NUMERIC + SEG_CATEGORICAL]
    row[SEG_CATEGORICAL] = row[SEG_CATEGORICAL].astype(object).where(row[SEG_CATEGORICAL].notna(), np.nan)
    return int(models["segment"].predict(row)[0])


if __name__ == "__main__":
    get_models()
    print("Models are ready in", MODEL_FILE)
