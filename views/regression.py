import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data_loader as dl
import ui


def render():
    ui.header("Regression analytics — delivery days",
              "Saved LightGBM predictions on the untouched test period (newest 15% of orders)")
    dpred, _ = dl.load_test_predictions()
    reg = dl.regression_metrics(dpred)
    bundle = dl.load_bundle()

    ui.kpi_row([
        ("MAE", f"{reg['MAE']:.2f} days", "average absolute error", ui.TEAL),
        ("RMSE", f"{reg['RMSE']:.2f} days", "punishes big misses", ui.BLUE),
        ("R²", f"{reg['R2']:.3f}", "share of variation explained", ui.ORANGE),
        ("Company promise MAE", f"{reg['promise_MAE']:.2f} days", "Olist's estimated date vs actual", ui.RED),
        ("Over-predicted", ui.pct(reg["over_share"]), "model said more days than actual", ui.GREY),
    ])

    tab1, tab2, tab3, tab4 = st.tabs(["Actual vs predicted", "Residuals", "Error by group", "Model comparison"])

    with tab1:
        sample = dpred.sample(min(6000, len(dpred)), random_state=1)
        lim = float(np.percentile(dpred[["actual_days", "predicted_days"]].values, 99.5))
        fig = px.scatter(sample, x="actual_days", y="predicted_days", opacity=0.35, color="customer_region",
                         hover_data=["order_id", "customer_state", "category"],
                         title=f"Actual vs predicted delivery days ({len(sample):,} random test orders)")
        fig.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", name="perfect prediction",
                                 line=dict(color=ui.NAVY, dash="dash")))
        fig.update_xaxes(range=[0, lim], title="actual days")
        fig.update_yaxes(range=[0, lim], title="predicted days")
        ui.show(fig, 520)

        dpred["predicted_band"] = pd.qcut(dpred["predicted_days"], 5)
        bands = dpred.groupby("predicted_band", observed=True)[["predicted_days", "actual_days"]].mean().reset_index()
        bands["band"] = [f"group {i + 1}" for i in range(len(bands))]
        fig = px.bar(bands.melt(id_vars="band", value_vars=["predicted_days", "actual_days"]), x="band", y="value",
                     color="variable", barmode="group", title="Calibration: average predicted vs actual (5 equal groups)",
                     color_discrete_map={"predicted_days": ui.ORANGE, "actual_days": ui.BLUE})
        fig.update_layout(xaxis_title="test orders sorted by predicted days", yaxis_title="days")
        ui.show(fig, 380)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(dpred[dpred["error"].between(-30, 30)], x="error", nbins=80,
                               title="Residuals (predicted − actual, days)", color_discrete_sequence=[ui.TEAL])
            fig.add_vline(0, line_color=ui.NAVY, line_dash="dash")
            ui.show(fig, 400)
        with c2:
            within = pd.DataFrame({"within": [f"±{k} days" for k in [1, 2, 3, 5, 7]],
                                   "share": [(dpred["abs_error"] <= k).mean() for k in [1, 2, 3, 5, 7]]})
            fig = px.bar(within, x="within", y="share", text=within["share"].map(ui.pct),
                         title="Orders predicted within ± k days", color_discrete_sequence=[ui.BLUE])
            fig.update_layout(yaxis_tickformat=".0%", xaxis_title=None)
            ui.show(fig, 400)
        fig = px.scatter(dpred.sample(min(6000, len(dpred)), random_state=2), x="predicted_days", y="error",
                         opacity=0.3, title="Residual vs predicted value")
        fig.add_hline(0, line_color=ui.RED, line_dash="dash")
        ui.show(fig, 380)

    with tab3:
        group = st.selectbox("Group test errors by", ["customer_region", "customer_state", "seller_state",
                                                       "category", "year_month"])
        g = dpred.groupby(group).agg(orders=("order_id", "count"), MAE=("abs_error", "mean"),
                                     actual=("actual_days", "mean"), predicted=("predicted_days", "mean")).reset_index()
        min_n = 30 if group in ("category", "seller_state", "customer_state") else 1
        g = g[g["orders"] >= min_n].sort_values("MAE", ascending=False)
        fig = px.bar(g.head(25), x=group, y="MAE", color="orders", color_continuous_scale="Blues",
                     title=f"Test MAE by {group} (groups with ≥ {min_n} orders)")
        fig.update_layout(xaxis_title=None, yaxis_title="MAE (days)")
        ui.show(fig, 420)
        st.dataframe(g.round(2), hide_index=True, width="stretch")

    with tab4:
        days_tbl, _, notes = dl.load_model_comparison()
        if days_tbl is None:
            st.info(" ".join(notes) if notes else "Model comparison not available.")
        else:
            st.caption("From days_results.csv (exported by the notebook). Rows verified against the saved test "
                       "predictions: LightGBM and company-promise MAE match exactly.")
            t = days_tbl.reset_index()
            fig = px.bar(t, x="model", y="test MAE", text=t["test MAE"].round(2),
                         color=t["model"].eq("LightGBM").map({True: "deployed model", False: "other"}),
                         color_discrete_map={"deployed model": ui.ORANGE, "other": ui.BLUE},
                         title="Test MAE by model (lower is better)")
            fig.update_layout(xaxis_title=None, legend_title=None)
            ui.show(fig, 380)
            st.dataframe(days_tbl.round(3), width="stretch")

    with st.expander("About the deployed regression model"):
        m = bundle["days_model"][-1]
        st.write(f"**{type(m).__name__}** · objective `{m.get_params()['objective']}` · "
                 f"num_leaves {m.get_params()['num_leaves']} · learning_rate {m.get_params()['learning_rate']} · "
                 f"n_estimators {m.get_params()['n_estimators']}")
        st.write("Preprocessing: one-hot encoding for `category`, `customer_state`, `seller_state`; "
                 "standard scaling for the 19 numeric inputs.")
