import plotly.express as px
import streamlit as st

import data_loader as dl
import ui


def state_table(df, by):
    return (df.groupby(by)
            .agg(orders=("order_id", "count"), avg_days=("actual_days", "mean"), avg_promise=("promised_days", "mean"),
                 late_share=("is_late", "mean"), bad_review_share=("bad_review", "mean"),
                 avg_price=("total_price", "mean"), avg_freight=("total_freight", "mean"),
                 avg_distance_km=("distance_km", "mean"))
            .reset_index())


def render():
    ui.header("State-wise analysis", "Customer and seller states · delivered orders only for delivery metrics")
    o = dl.load_orders()
    years = sorted(o["year"].unique())
    pick = st.multiselect("Years", years, default=years)
    o = o[o["year"].isin(pick)]
    if o.empty:
        st.warning("Select at least one year."); return
    delivered = o[o["delivered"]]

    tab1, tab2, tab3, tab4 = st.tabs(["Customer states", "Seller states", "State × category", "Seller → customer routes"])

    with tab1:
        t = state_table(delivered, "customer_state")
        t["bad_review_share"] = o.groupby("customer_state")["bad_review"].mean().reindex(t["customer_state"]).values
        metric = st.radio("Metric", ["avg_days", "late_share", "bad_review_share", "avg_freight"], horizontal=True,
                          format_func=lambda m: {"avg_days": "Avg delivery days", "late_share": "Late share",
                                                 "bad_review_share": "Bad review share", "avg_freight": "Avg freight"}[m])
        t = t.sort_values(metric, ascending=False)
        fig = px.bar(t, x="customer_state", y=metric, color="avg_distance_km", color_continuous_scale="Oranges",
                     hover_data={"orders": True, "avg_promise": ":.1f"}, title=f"{metric} by customer state")
        if "share" in metric:
            fig.update_layout(yaxis_tickformat=".0%")
        fig.update_layout(xaxis_title=None, coloraxis_colorbar_title="avg km")
        ui.show(fig, 420)
        fig = px.scatter(t, x="avg_days", y="bad_review_share", size="orders", text="customer_state",
                         color="late_share", color_continuous_scale="Reds",
                         title="Slower states get more bad reviews (bubble = number of orders)")
        fig.update_traces(textposition="top center")
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="avg delivery days", yaxis_title="bad review share")
        ui.show(fig, 460)
        st.dataframe(t.round(3), hide_index=True, width="stretch")

    with tab2:
        s = state_table(delivered, "seller_state")
        s = s[s["orders"] >= 20].sort_values("orders", ascending=False)
        st.caption("Seller states with at least 20 delivered orders.")
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(s, x="seller_state", y="orders", title="Orders shipped by seller state", log_y=True)
            fig.update_layout(xaxis_title=None); ui.show(fig, 400)
        with c2:
            fig = px.bar(s.sort_values("avg_days", ascending=False), x="seller_state", y="avg_days",
                         color="late_share", color_continuous_scale="Reds", title="Avg delivery days by seller state")
            fig.update_layout(xaxis_title=None); ui.show(fig, 400)
        st.dataframe(s.round(3), hide_index=True, width="stretch")

    with tab3:
        top_states = delivered["customer_state"].value_counts().head(12).index
        top_cats = delivered["category"].value_counts().head(12).index
        value = st.selectbox("Value", ["actual_days", "is_late", "bad_review"],
                             format_func=lambda v: {"actual_days": "Avg delivery days", "is_late": "Late share",
                                                    "bad_review": "Bad review share"}[v])
        piv = (delivered[delivered["customer_state"].isin(top_states) & delivered["category"].isin(top_cats)]
               .pivot_table(index="category", columns="customer_state", values=value, aggfunc="mean"))
        fig = px.imshow(piv.round(3), text_auto=".2f" if value != "actual_days" else ".1f", aspect="auto",
                        color_continuous_scale="RdYlGn_r",
                        title="12 biggest categories × 12 biggest customer states")
        ui.show(fig, 560)

    with tab4:
        routes = (delivered.groupby(["seller_state", "customer_state"])
                  .agg(orders=("order_id", "count"), avg_days=("actual_days", "mean"), late_share=("is_late", "mean"),
                       bad_review_share=("bad_review", "mean"), avg_km=("distance_km", "mean"))
                  .reset_index())
        routes = routes[routes["orders"] >= 100].sort_values("orders", ascending=False)
        st.caption("Seller-state → customer-state routes with at least 100 delivered orders.")
        fig = px.scatter(routes, x="avg_km", y="avg_days", size="orders", color="late_share",
                         color_continuous_scale="Reds", hover_data=["seller_state", "customer_state", "orders"],
                         title="Routes: distance vs delivery days")
        ui.show(fig, 460)
        st.dataframe(routes.round(3), hide_index=True, width="stretch")
