from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, average_precision_score,
                             roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix)

from features import build_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "olist_models.joblib"
DATA_DIR = ROOT / "data"
FILES = {
    "orders_full": DATA_DIR / "orders_full.csv",
    "delivery_preds": DATA_DIR / "test_delivery_predictions.csv",
    "review_preds": DATA_DIR / "test_review_predictions.csv",
    "days_results": DATA_DIR / "days_results.csv",      # optional (model comparison)
    "review_results": DATA_DIR / "review_results.csv",  # optional (model comparison)
}
REQUIRED = ["orders_full", "delivery_preds", "review_preds"]

DAYS_MODEL_ORDER = ["Baseline (median)", "Ridge", "Random Forest", "LightGBM", "Company promise"]
REVIEW_MODEL_ORDER = ["Baseline", "Logistic Regression", "Random Forest", "LightGBM"]


def missing_files():
    """list of required files that are not on disk"""
    out = [str(MODEL_PATH)] if not MODEL_PATH.exists() else []
    out += [str(FILES[k]) for k in REQUIRED if not FILES[k].exists()]
    return out


@st.cache_resource(show_spinner="Loading trained models…")
def load_bundle():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bundle = joblib.load(MODEL_PATH)
    expected = {"days_model", "review_model", "inputs", "cut_off", "train_medians"}
    if not expected.issubset(bundle):
        raise ValueError(f"Model bundle keys {list(bundle)} do not match expected {sorted(expected)}")
    return bundle


@st.cache_data(show_spinner="Preparing order data…")
def load_orders():
    bundle = load_bundle()
    raw = pd.read_csv(FILES["orders_full"])
    return build_features(raw, bundle["train_medians"])


@st.cache_data(show_spinner="Loading test predictions…")
def load_test_predictions():
    """saved test predictions joined with order details (state, category, seller, year…)"""
    orders = load_orders()
    info = orders[["order_id", "customer_state", "customer_region", "seller_state", "seller_id",
                   "category", "year", "year_month", "distance_km", "is_late"]]
    dpred = pd.read_csv(FILES["delivery_preds"]).merge(info, on="order_id", how="left", validate="1:1")
    dpred["error"] = dpred["predicted_days"] - dpred["actual_days"]
    dpred["abs_error"] = dpred["error"].abs()
    rpred = pd.read_csv(FILES["review_preds"]).merge(info, on="order_id", how="left", validate="1:1")
    rpred["bad_review"] = rpred["bad_review"].astype(int)
    return dpred, rpred


def regression_metrics(dpred):
    y, p = dpred["actual_days"], dpred["predicted_days"]
    promise = dpred["promised_days"]
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p), "promise_MAE": mean_absolute_error(y, promise),
            "n": len(dpred), "over_share": float((p > y).mean())}


def classification_metrics(rpred, threshold, use_saved_alert=False):
    """use_saved_alert=True -> use the notebook's own 'alert' column (exact decisions at the saved cut-off);
    otherwise flags are recomputed from the risk column (rounded to 3 decimals in the CSV)."""
    y, risk = rpred["bad_review"], rpred["risk"]
    flag = rpred["alert"].astype(int) if use_saved_alert else (risk >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1]).ravel()
    return {"PR_AUC": average_precision_score(y, risk), "ROC_AUC": roc_auc_score(y, risk),
            "precision": precision_score(y, flag, zero_division=0), "recall": recall_score(y, flag),
            "f1": f1_score(y, flag), "accuracy": (tp + tn) / len(y), "base_rate": float(y.mean()),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "n": len(y)}


@st.cache_data
def load_model_comparison():
    """returns (days_table, review_table, note). Tables are None if the files are missing or cannot be verified."""
    dpred, rpred = load_test_predictions()
    reg, cls = regression_metrics(dpred), classification_metrics(rpred, float(load_bundle()["cut_off"]), True)
    days_tbl = review_tbl = None
    notes = []

    if FILES["days_results"].exists():
        t = pd.read_csv(FILES["days_results"])
        if len(t) == len(DAYS_MODEL_ORDER):
            t.insert(0, "model", DAYS_MODEL_ORDER)
            ok = np.isclose(t.loc[t.model == "LightGBM", "test MAE"].item(), reg["MAE"], atol=1e-3) and \
                 np.isclose(t.loc[t.model == "Company promise", "test MAE"].item(), reg["promise_MAE"], atol=1e-3)
            if ok:
                days_tbl = t.set_index("model")
            else:
                notes.append("days_results.csv does not match the saved test predictions — comparison hidden.")
    else:
        notes.append("days_results.csv not found — regression model comparison not shown.")

    if FILES["review_results"].exists():
        t = pd.read_csv(FILES["review_results"])
        if len(t) == len(REVIEW_MODEL_ORDER):
            t.insert(0, "model", REVIEW_MODEL_ORDER)
            ok = np.isclose(t.loc[t.model == "LightGBM", "test PR-AUC"].item(), cls["PR_AUC"], atol=2e-3)
            if ok:
                review_tbl = t.set_index("model")
            else:
                notes.append("review_results.csv does not match the saved test predictions — comparison hidden.")
    else:
        notes.append("review_results.csv not found — classification model comparison not shown.")
    return days_tbl, review_tbl, notes


@st.cache_data
def state_locations():
    """average customer / seller coordinates per state, from the real orders (used to estimate distance)"""
    o = load_orders()
    cust = o.groupby("customer_state")[["c_lat", "c_lng"]].mean()
    sell = o.groupby("seller_state")[["s_lat", "s_lng"]].mean()
    return cust, sell


@st.cache_data
def seller_history():
    """latest known history of each seller (what the model would see for that seller's next order)"""
    o = load_orders()
    delivered = o[o["actual_days"].notna()]
    hist = pd.DataFrame({
        "orders_so_far": o.groupby("seller_id").size(),
        "avg_days_so_far": delivered.groupby("seller_id")["actual_days"].mean(),
        "seller_state": o.groupby("seller_id")["seller_state"].first(),
        "main_category": o.groupby("seller_id")["category"].agg(lambda s: s.value_counts().index[0]),
    })
    return hist.sort_values("orders_so_far", ascending=False)


@st.cache_data
def route_stats():
    """median distance and promised days for each seller-state -> customer-state route (real orders)"""
    o = load_orders()
    real = o[o["no_location"] == 0]
    return real.groupby(["seller_state", "customer_state"]).agg(
        orders=("order_id", "count"), median_km=("distance_km", "median"), median_promise=("promised_days", "median"))


@st.cache_data
def raw_status_counts():
    """order status counts over ALL orders in orders_full.csv (including the 775 orders without items)"""
    raw = pd.read_csv(FILES["orders_full"], usecols=["order_id", "order_status"])
    return len(raw), raw["order_status"].value_counts()


def model_categories(bundle):
    """categories each model has seen in training (from the fitted one-hot encoders)"""
    out = {}
    for key in ("days_model", "review_model"):
        enc = bundle[key][0].named_transformers_["onehotencoder"]
        out[key] = {col: set(cats) for col, cats in zip(enc.feature_names_in_, enc.categories_)}
    return out
