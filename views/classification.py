import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import classification_report, precision_recall_curve, roc_curve

import data_loader as dl
import ui


def render():
    bundle = dl.load_bundle()
    cut = float(bundle["cut_off"])
    ui.header("Classification analytics — bad review (1–2★)",
              f"Saved LightGBM risk scores on the test period · deployed cut-off = {cut:.2f}")
    _, rpred = dl.load_test_predictions()
    m = dl.classification_metrics(rpred, cut, use_saved_alert=True)

    # decisions at the deployed cut-off come straight from the notebook's saved 'alert' column

    ui.kpi_row([
        ("PR-AUC", f"{m['PR_AUC']:.3f}", f"random guessing = {m['base_rate']:.3f}", ui.ORANGE),
        ("ROC-AUC", f"{m['ROC_AUC']:.3f}", "0.5 = random", ui.BLUE),
        ("Precision", ui.pct(m["precision"]), "of alerts, truly bad", ui.TEAL),
        ("Recall", ui.pct(m["recall"]), "of bad reviews, caught", ui.RED),
        ("F1-score", f"{m['f1']:.3f}", f"accuracy {ui.pct(m['accuracy'])} (misleading)", ui.GREY),
    ])

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Confusion matrix", "Report", "Risk distribution",
                                            "Curves & threshold", "Model comparison"])
    y = rpred["bad_review"]
    flag = rpred["alert"].astype(int)

    with tab1:
        cm = pd.crosstab(y, flag).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        labels_y, labels_x = ["Really fine (3–5★)", "Really bad (1–2★)"], ["Model: fine", "Model: bad"]
        c1, c2 = st.columns(2)
        with c1:
            fig = px.imshow(cm.values, x=labels_x, y=labels_y, color_continuous_scale="RdBu_r",
                            title="Confusion matrix (counts)", aspect="auto")
            fig.update_traces(texttemplate="%{z:,}", textfont_size=20)
            ui.show(fig, 420)
        with c2:
            share = cm.div(cm.sum(axis=1), axis=0)
            fig = px.imshow(share.values, x=labels_x, y=labels_y, text_auto=".1%", color_continuous_scale="RdBu_r",
                            zmin=0, zmax=1, title="Confusion matrix (share of each real class)", aspect="auto")
            fig.update_traces(textfont_size=18)
            ui.show(fig, 420)
        st.markdown(f"**Caught bad reviews (TP):** {m['tp']:,} · **Missed (FN):** {m['fn']:,} · "
                    f"**False alarms (FP):** {m['fp']:,} · **Correct fine (TN):** {m['tn']:,}")

    with tab2:
        rep = classification_report(y, flag, target_names=["fine (0)", "bad (1)"], output_dict=True)
        st.dataframe(pd.DataFrame(rep).T.round(3), width="stretch")
        st.caption("Accuracy looks high only because ~89% of test reviews are fine; "
                   "a model that always says 'fine' would be just as accurate and catch zero bad reviews.")

    with tab3:
        rp = rpred.assign(actual=y.map({0: "fine review", 1: "bad review"}))
        fig = px.histogram(rp, x="risk", color="actual", nbins=60, barmode="overlay", opacity=0.6,
                           histnorm="probability density", title="Risk score distribution by real outcome",
                           color_discrete_map={"fine review": ui.TEAL, "bad review": ui.RED})
        fig.add_vline(cut, line_dash="dash", line_color=ui.NAVY, annotation_text=f"cut-off {cut:.2f}")
        ui.show(fig, 420)
        rp["risk_band"] = pd.qcut(rp["risk"], 5, labels=["lowest 20%", "2nd", "3rd", "4th", "highest 20%"])
        band = rp.groupby("risk_band", observed=True)["bad_review"].mean().reset_index()
        fig = px.bar(band, x="risk_band", y="bad_review", text=band["bad_review"].map(ui.pct),
                     title="Real bad-review share in each risk group", color_discrete_sequence=[ui.ORANGE])
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="test orders grouped by risk", yaxis_title="bad review share")
        ui.show(fig, 380)

    with tab4:
        c1, c2 = st.columns(2)
        with c1:
            p, r, _ = precision_recall_curve(y, rpred["risk"])
            fig = go.Figure(go.Scatter(x=r, y=p, mode="lines", name="LightGBM", line=dict(color=ui.ORANGE)))
            fig.add_hline(m["base_rate"], line_dash="dash", line_color=ui.GREY, annotation_text="random")
            fig.update_layout(title=f"Precision–Recall curve (PR-AUC {m['PR_AUC']:.3f})",
                              xaxis_title="recall", yaxis_title="precision")
            ui.show(fig, 400)
        with c2:
            fpr, tpr, _ = roc_curve(y, rpred["risk"])
            fig = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines", name="LightGBM", line=dict(color=ui.BLUE)))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="random", line=dict(dash="dash", color=ui.GREY)))
            fig.update_layout(title=f"ROC curve (AUC {m['ROC_AUC']:.3f})", xaxis_title="false positive rate",
                              yaxis_title="true positive rate")
            ui.show(fig, 400)
        st.markdown("**What-if threshold** — explore the trade-off. The deployed model still uses "
                    f"its saved cut-off of {cut:.2f}.")
        t = st.slider("Threshold", 0.20, 0.80, cut, 0.01)
        mt = dl.classification_metrics(rpred, t)
        ui.kpi_row([("Alerts raised", ui.pct((rpred["risk"] >= t).mean()), "of test orders", ui.BLUE),
                    ("Precision", ui.pct(mt["precision"]), "", ui.TEAL),
                    ("Recall", ui.pct(mt["recall"]), "", ui.RED),
                    ("F1", f"{mt['f1']:.3f}", "", ui.ORANGE)])

    with tab5:
        _, review_tbl, notes = dl.load_model_comparison()
        if review_tbl is None:
            st.info(" ".join(n for n in notes if "review" in n) or "Model comparison not available.")
        else:
            st.caption("From review_results.csv (exported by the notebook). The LightGBM row was verified "
                       "against PR-AUC recomputed from the saved test risks.")
            t = review_tbl.reset_index()
            fig = px.bar(t.melt(id_vars="model", value_vars=["test PR-AUC", "precision", "recall", "f1"]),
                         x="model", y="value", color="variable", barmode="group", title="Test metrics by model")
            fig.update_layout(xaxis_title=None, legend_title=None)
            ui.show(fig, 400)
            st.dataframe(review_tbl.round(3), width="stretch")
