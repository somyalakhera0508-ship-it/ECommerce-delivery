import numpy as np
import pandas as pd

DATE_COLUMNS = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
                "order_delivered_customer_date", "order_estimated_delivery_date"]

TEXT_COLS = ["category", "customer_state", "seller_state"]
NUMBER_COLS = ["items_count", "sellers_count", "total_price", "total_freight", "total_weight", "total_volume",
               "paid_total", "installments", "payment_count", "distance_km", "no_location", "promised_days",
               "month", "weekday", "hour", "same_state", "seller_orders_before", "seller_avg_days_before",
               "km_per_day"]

#Brazil's 5 official regions
REGION = {"SP": "Southeast", "RJ": "Southeast", "MG": "Southeast", "ES": "Southeast",
          "PR": "South", "SC": "South", "RS": "South",
          "DF": "Center-West", "GO": "Center-West", "MT": "Center-West", "MS": "Center-West",
          "BA": "Northeast", "PE": "Northeast", "CE": "Northeast", "MA": "Northeast", "PB": "Northeast",
          "RN": "Northeast", "AL": "Northeast", "SE": "Northeast", "PI": "Northeast",
          "AM": "North", "PA": "North", "RO": "North", "AC": "North", "AP": "North", "RR": "North", "TO": "North"}


def build_features(orders_full: pd.DataFrame, train_medians: pd.Series) -> pd.DataFrame:
    """Turn orders_full.csv (one row per order) into the model-ready table used in the notebook."""
    o = orders_full.copy()
    for c in DATE_COLUMNS:
        o[c] = pd.to_datetime(o[c])

    o = o[o["items_count"].notna()].copy()
    o["category"] = o["category"].fillna("unknown")
    o["no_location"] = o["distance_km"].isna().astype(int)
    o = o.sort_values("order_purchase_timestamp").reset_index(drop=True)

 
    bought_at = o["order_purchase_timestamp"]
    o["month"] = bought_at.dt.month
    o["weekday"] = bought_at.dt.dayofweek
    o["hour"] = bought_at.dt.hour
    o["year"] = bought_at.dt.year
    o["year_month"] = bought_at.dt.strftime("%Y-%m")
    o["same_state"] = (o["customer_state"] == o["seller_state"]).astype(int)
    o["km_per_day"] = o["distance_km"] / o["promised_days"].clip(lower=1)
    o["seller_orders_before"] = o.groupby("seller_id").cumcount()

    finished = o[o["order_delivered_customer_date"].notna()][["seller_id", "order_delivered_customer_date", "actual_days"]]
    finished = finished.sort_values("order_delivered_customer_date")
    finished["seller_avg_days_before"] = finished.groupby("seller_id")["actual_days"].cumsum() / (
        finished.groupby("seller_id").cumcount() + 1)
    finished = finished.rename(columns={"order_delivered_customer_date": "finished_at"}).drop(columns="actual_days")
    o = pd.merge_asof(o, finished, left_on="order_purchase_timestamp", right_on="finished_at",
                      by="seller_id", allow_exact_matches=False).drop(columns="finished_at")


    n = len(o)
    o["split"] = "train"
    o.loc[int(n * 0.70):, "split"] = "valid"
    o.loc[int(n * 0.85):, "split"] = "test"
    gap_cols = list(train_medians.index)
    o[gap_cols] = o[gap_cols].fillna(train_medians)

   
    o["customer_region"] = o["customer_state"].map(REGION)
    o["is_late"] = (o["days_late"] > 0).astype(float).where(o["days_late"].notna())
    o["delivered"] = (o["order_status"] == "delivered") & o["actual_days"].notna()
    return o


def make_input_row(values: dict, inputs: list) -> pd.DataFrame:
    """Build one model-ready row from user values; derived columns are computed exactly like in training."""
    row = dict(values)
    row["same_state"] = int(row["customer_state"] == row["seller_state"])
    row["km_per_day"] = row["distance_km"] / max(row["promised_days"], 1)
    row["no_location"] = 0
    missing = [c for c in inputs if c not in row]
    if missing:
        raise ValueError(f"Missing model inputs: {missing}")
    return pd.DataFrame([row])[inputs]
