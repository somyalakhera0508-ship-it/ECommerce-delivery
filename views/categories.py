import plotly.express as px
import streamlit as st

import data_loader as dl
import ui

# category groups are built from the real English category names in the data
GROUPS = {
    "Furniture": lambda c: "furniture" in c,
    "Food & groceries": lambda c: c in {"food", "food_drink", "drinks", "la_cuisine"},
    "Electronics & computers": lambda c: c in {"electronics", "computers", "computers_accessories", "telephony",
                                               "fixed_telephony", "tablets_printing_image", "audio", "consoles_games"},
    "Home & bed/bath": lambda c: c in {"bed_bath_table", "housewares", "home_confort", "home_comfort_2",
                                       "home_construction", "home_appliances", "home_appliances_2"},
    "Health & beauty": lambda c: c in {"health_beauty", "perfumery", "diapers_and_hygiene"},
}


def summary(df):
    return (df.groupby("category")
            .agg(orders=("order_id", "count"), avg_days=("actual_days", "mean"), avg_promise=("promised_days", "mean"),
                 late_share=("is_late", "mean"), bad_review_share=("bad_review", "mean"),
                 avg_weight_kg=("total_weight", "mean"), avg_price=("total_price", "mean"))
            .assign(avg_weight_kg=lambda t: t["avg_weight_kg"] / 1000)
            .reset_index())


def render():
    ui.header("Category-wise analysis", "Delivery time and review trends per product category")
    o = dl.load_orders()
    delivered = o[o["delivered"]]
    cats = sorted(o["category"].unique())

    group = st.radio("Category group", list(GROUPS) + ["All categories"], horizontal=True)
    members = cats if group == "All categories" else [c for c in cats if GROUPS[group](c)]
    st.caption("Categories in this group: " + ", ".join(members) if group != "All categories" else
               f"{len(cats)} categories")

    d = delivered[delivered["category"].isin(members)]
    if d.empty:
        st.warning("No delivered orders for this group."); return
    overall_late = delivered["is_late"].mean()
    overall_bad = o["bad_review"].mean()
    ui.kpi_row([
        ("Orders (delivered)", f"{len(d):,}", f"{len(d) / len(delivered):.1%} of all delivered", ui.BLUE),
        ("Avg delivery days", f"{d['actual_days'].mean():.1f}", f"all categories: {delivered['actual_days'].mean():.1f}", ui.ORANGE),
        ("Late share", ui.pct(d["is_late"].mean()), f"all categories: {ui.pct(overall_late)}", ui.RED),
        ("Bad review share", ui.pct(d["bad_review"].mean()), f"all categories: {ui.pct(overall_bad)}", ui.TEAL),
        ("Avg weight", f"{d['total_weight'].mean() / 1000:.1f} kg", f"avg price R$ {d['total_price'].mean():.0f}", ui.GREY),
    ])

    s = summary(d)
    min_n = st.slider("Minimum orders per category", 1, 500, 50 if group == "All categories" else 1)
    s = s[s["orders"] >= min_n].sort_values("avg_days", ascending=False)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(s.head(25), x="avg_days", y="category", orientation="h", color="late_share",
                     color_continuous_scale="Reds", title="Average delivery days", hover_data=["orders", "avg_promise"])
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, yaxis_title=None)
        ui.show(fig, 520)
    with c2:
        fig = px.bar(s.sort_values("bad_review_share", ascending=False).head(25), x="bad_review_share", y="category",
                     orientation="h", color="avg_days", color_continuous_scale="Oranges", title="Bad review share",
                     hover_data=["orders"])
        fig.update_layout(yaxis={"categoryorder": "total ascending"}, yaxis_title=None, xaxis_tickformat=".0%")
        ui.show(fig, 520)

    st.subheader("Trends over time")
    choose = st.multiselect("Categories to compare", members,
                            default=list(d["category"].value_counts().head(4).index))
    if choose:
        trend = (o[o["category"].isin(choose)]
                 .groupby(["year_month", "category"])
                 .agg(orders=("order_id", "count"), avg_days=("actual_days", "mean"),
                      bad_review_share=("bad_review", "mean"))
                 .reset_index())
        trend = trend[trend["orders"] >= 10]
        c1, c2 = st.columns(2)
        with c1:
            fig = px.line(trend, x="year_month", y="avg_days", color="category", markers=True,
                          title="Avg delivery days per month (months with ≥ 10 orders)")
            fig.update_layout(xaxis_title=None); ui.show(fig, 400)
        with c2:
            fig = px.line(trend, x="year_month", y="bad_review_share", color="category", markers=True,
                          title="Bad review share per month")
            fig.update_layout(xaxis_title=None, yaxis_tickformat=".0%"); ui.show(fig, 400)

    yearly = (d.groupby(["category", "year"]).agg(orders=("order_id", "count"), avg_days=("actual_days", "mean"),
                                                   late_share=("is_late", "mean"), bad_review_share=("bad_review", "mean"))
              .round(3).reset_index())
    with st.expander("Year-wise table for this group"):
        st.dataframe(yearly, hide_index=True, width="stretch")
    st.dataframe(s.round(3), hide_index=True, width="stretch")
