import pandas as pd
import plotly.express as px
import streamlit as st

import data_loader as dl
import ui


def render():
    ui.header("Overview", "Olist marketplace, Sep 2016 – Sep 2018 · all numbers are computed from your data and saved model outputs")
    o = dl.load_orders()
    raw_total, status_counts = dl.raw_status_counts()
    dpred, rpred = dl.load_test_predictions()
    bundle = dl.load_bundle()
    reg = dl.regression_metrics(dpred)
    cls = dl.classification_metrics(rpred, float(bundle["cut_off"]), use_saved_alert=True)
    delivered = o[o["delivered"]]

    ui.kpi_row([
        ("Total orders", f"{raw_total:,}", f"{len(o):,} with items (used)", ui.BLUE),
        ("Delivered orders", f"{len(delivered):,}", ui.pct(len(delivered) / raw_total) + " of all orders", ui.TEAL),
        ("Avg delivery time", f"{delivered['actual_days'].mean():.1f} days",
         f"median {delivered['actual_days'].median():.1f} days", ui.ORANGE),
        ("Avg promised time", f"{delivered['promised_days'].mean():.1f} days",
         f"late orders: {ui.pct(delivered['is_late'].mean())}", ui.RED),
    ])
    ui.kpi_row([
        ("Delivery model MAE (test)", f"{reg['MAE']:.2f} days", f"company promise MAE {reg['promise_MAE']:.2f} days", ui.TEAL),
        ("Delivery model R² (test)", f"{reg['R2']:.3f}", f"{reg['n']:,} test orders", ui.BLUE),
        ("Bad reviews (1–2★)", ui.pct(o['bad_review'].mean()), f"test set: {ui.pct(cls['base_rate'])}", ui.RED),
        ("Review model PR-AUC (test)", f"{cls['PR_AUC']:.3f}",
         f"recall {ui.pct(cls['recall'])} at cut-off {float(bundle['cut_off']):.2f}", ui.ORANGE),
    ])

    c1, c2 = st.columns(2)
    with c1:
        monthly = o.groupby("year_month").agg(orders=("order_id", "count")).reset_index()
        monthly = monthly[monthly["orders"] >= 100]
        fig = px.area(monthly, x="year_month", y="orders", title="Orders per month (months with ≥ 100 orders)")
        fig.update_xaxes(title=None); ui.show(fig, 360)
    with c2:
        fig = px.histogram(delivered[delivered["actual_days"] <= 60], x="actual_days", nbins=60,
                           title="Delivery time distribution (≤ 60 days)", color_discrete_sequence=[ui.BLUE])
        fig.add_vline(delivered["actual_days"].mean(), line_dash="dash", line_color=ui.ORANGE,
                      annotation_text="average")
        fig.update_xaxes(title="days"); ui.show(fig, 360)

    c1, c2 = st.columns(2)
    with c1:
        done = o[o["is_late"].notna() & o["bad_review"].notna()].copy()
        done["status"] = done["is_late"].map({0.0: "On time", 1.0: "Late"})
        lv = done.groupby("status")["bad_review"].agg(["mean", "count"]).reset_index()
        fig = px.bar(lv, x="status", y="mean", text=lv["mean"].map(ui.pct), color="status",
                     color_discrete_map={"On time": ui.TEAL, "Late": ui.RED},
                     title="Bad review share: late vs on-time orders", hover_data={"count": True})
        fig.update_layout(showlegend=False, yaxis_tickformat=".0%", yaxis_title="bad review share", xaxis_title=None)
        ui.show(fig, 360)
    with c2:
        rg = delivered.groupby("customer_region").agg(avg_days=("actual_days", "mean"), late=("is_late", "mean"),
                                                       orders=("order_id", "count")).reset_index()
        rg = rg.sort_values("avg_days")
        fig = px.bar(rg, x="customer_region", y="avg_days", color="late", color_continuous_scale="OrRd",
                     text=rg["avg_days"].round(1), title="Average delivery days by customer region",
                     hover_data={"orders": True, "late": ":.1%"})
        fig.update_layout(xaxis_title=None, yaxis_title="days", coloraxis_colorbar_title="late share",
                          coloraxis_colorbar_tickformat=".0%")
        ui.show(fig, 360)

    status = status_counts.reset_index()
    status.columns = ["status", "orders"]
    fig = px.bar(status, x="orders", y="status", orientation="h", title="Order status (all orders)", text="orders",
                 log_x=True)
    fig.update_layout(yaxis_title=None, yaxis={"categoryorder": "total ascending"})
    ui.show(fig, 300)
