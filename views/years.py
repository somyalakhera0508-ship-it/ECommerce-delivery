import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import data_loader as dl
import ui


def render():
    ui.header("Year-wise analysis", "Orders, delivery, reviews and sellers by year and month")
    o = dl.load_orders()

    yearly = (o.groupby("year")
              .agg(orders=("order_id", "count"), delivered=("actual_days", "count"),
                   avg_days=("actual_days", "mean"), avg_promise=("promised_days", "mean"),
                   late_share=("is_late", "mean"), bad_review_share=("bad_review", "mean"),
                   avg_review=("review_score", "mean"), active_sellers=("seller_id", "nunique"),
                   revenue=("total_price", "sum"), avg_order_value=("total_price", "mean"))
              .reset_index())
    st.caption("2016 has only a few hundred orders (the marketplace was starting), so its averages are less reliable.")
    cols = st.columns(len(yearly))
    for col, (_, r) in zip(cols, yearly.iterrows()):
        ui.kpi(col, f"{int(r['year'])}", f"{int(r['orders']):,} orders",
               f"{r['avg_days']:.1f} days avg · late {ui.pct(r['late_share'])} · bad {ui.pct(r['bad_review_share'])}",
               ui.BLUE)
    st.write("")

    monthly = (o.groupby("year_month")
               .agg(orders=("order_id", "count"), avg_days=("actual_days", "mean"), avg_promise=("promised_days", "mean"),
                    late_share=("is_late", "mean"), bad_review_share=("bad_review", "mean"),
                    active_sellers=("seller_id", "nunique"))
               .reset_index())
    monthly = monthly[monthly["orders"] >= 100]

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(monthly, x="year_month", y="orders", title="Order trend (months with ≥ 100 orders)")
        fig.update_layout(xaxis_title=None); ui.show(fig, 380)
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=monthly["year_month"], y=monthly["avg_days"], name="actual days", mode="lines+markers"))
        fig.add_trace(go.Scatter(x=monthly["year_month"], y=monthly["avg_promise"], name="promised days",
                                 mode="lines+markers", line=dict(dash="dash")))
        fig.update_layout(title="Delivery performance: actual vs promised days"); ui.show(fig, 380)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(monthly.melt(id_vars="year_month", value_vars=["late_share", "bad_review_share"]),
                      x="year_month", y="value", color="variable", markers=True, title="Late share and bad review share")
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title=None, legend_title=None); ui.show(fig, 380)
    with c2:
        fig = px.line(monthly, x="year_month", y="active_sellers", markers=True, title="Active sellers per month")
        fig.update_layout(xaxis_title=None); ui.show(fig, 380)

    review_mix = (o[o["review_score"].notna()].groupby(["year", "review_score"]).size()
                  .groupby(level=0).transform(lambda s: s / s.sum()).reset_index(name="share"))
    review_mix["stars"] = review_mix["review_score"].astype(int).astype(str) + "★"
    fig = px.bar(review_mix, x="year", y="share", color="stars", title="Review score mix per year",
                 color_discrete_map={"1★": ui.RED, "2★": "#F28C6B", "3★": "#E2C35B", "4★": "#7FC6A4", "5★": ui.TEAL})
    fig.update_xaxes(type="category"); fig.update_layout(yaxis_tickformat=".0%")
    ui.show(fig, 380)

    st.subheader("Year × region")
    value = st.selectbox("Value", ["actual_days", "is_late", "bad_review"],
                         format_func=lambda v: {"actual_days": "Avg delivery days", "is_late": "Late share",
                                                "bad_review": "Bad review share"}[v])
    piv = o.pivot_table(index="customer_region", columns="year", values=value, aggfunc="mean")
    fig = px.imshow(piv.round(3), text_auto=True, aspect="auto", color_continuous_scale="RdYlGn_r")
    ui.show(fig, 340)

    st.dataframe(yearly.round(3), hide_index=True, width="stretch")
