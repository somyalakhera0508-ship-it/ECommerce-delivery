import plotly.express as px
import streamlit as st

import data_loader as dl
import ui


@st.cache_data
def seller_summary():
    o = dl.load_orders()
    return (o.groupby("seller_id")
            .agg(state=("seller_state", "first"), orders=("order_id", "count"),
                 delivered=("actual_days", "count"), avg_days=("actual_days", "mean"),
                 avg_promise=("promised_days", "mean"), late_share=("is_late", "mean"),
                 bad_review_share=("bad_review", "mean"), revenue=("total_price", "sum"),
                 first_order=("order_purchase_timestamp", "min"), last_order=("order_purchase_timestamp", "max"),
                 main_category=("category", lambda s: s.value_counts().index[0]))
            .reset_index())


def render():
    ui.header("Seller analysis", "Original seller_id from the order items (the seller of each order's first item)")
    o = dl.load_orders()
    s = seller_summary()

    ui.kpi_row([
        ("Active sellers", f"{len(s):,}", f"in {s['state'].nunique()} states", ui.BLUE),
        ("Sellers with 50+ orders", f"{(s['orders'] >= 50).sum():,}",
         f"they handle {s.loc[s['orders'] >= 50, 'orders'].sum() / s['orders'].sum():.0%} of orders", ui.TEAL),
        ("Median orders / seller", f"{s['orders'].median():.0f}", f"max {s['orders'].max():,}", ui.ORANGE),
        ("Sellers with ≥30% bad reviews", f"{((s['orders'] >= 30) & (s['bad_review_share'] >= 0.30)).sum():,}",
         "among sellers with 30+ orders", ui.RED),
    ])

    tab1, tab2, tab3 = st.tabs(["Seller ranking", "Single seller", "Year-wise seller trends"])

    with tab1:
        c1, c2, c3 = st.columns(3)
        min_orders = c1.number_input("Minimum orders", 1, 2000, 30, step=10)
        sort_by = c2.selectbox("Sort by", ["orders", "avg_days", "late_share", "bad_review_share", "revenue"])
        state = c3.selectbox("Seller state", ["All"] + sorted(s["state"].dropna().unique()))
        t = s[s["orders"] >= min_orders]
        if state != "All":
            t = t[t["state"] == state]
        t = t.sort_values(sort_by, ascending=False)
        fig = px.scatter(t, x="late_share", y="bad_review_share", size="orders", color="avg_days",
                         color_continuous_scale="Reds", hover_data=["seller_id", "state", "orders", "main_category"],
                         title=f"Sellers with ≥ {min_orders} orders: late share vs bad review share")
        fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%")
        ui.show(fig, 460)
        if len(t) > 2:
            st.caption(f"Correlation between seller late share and bad review share: "
                       f"**{t['late_share'].corr(t['bad_review_share']):.2f}** ({len(t):,} sellers)")
        show_t = t.assign(first_order=t["first_order"].dt.date, last_order=t["last_order"].dt.date)
        st.dataframe(show_t.round(3), hide_index=True, width="stretch")

    with tab2:
        top = s.sort_values("orders", ascending=False)
        options = top["seller_id"].tolist()
        typed = st.text_input("Paste a seller_id (or choose from the list below)").strip()
        if typed and typed not in set(options):
            st.error("This seller_id is not in the data.")
        chosen = typed if typed in set(options) else st.selectbox(
            "Seller (sorted by number of orders)", options,
            format_func=lambda x: f"{x}  ·  {int(top.set_index('seller_id').loc[x, 'orders'])} orders")
        so = o[o["seller_id"] == chosen]
        row = s[s["seller_id"] == chosen].iloc[0]
        ui.kpi_row([
            ("Orders", f"{int(row['orders']):,}", f"state {row['state']}", ui.BLUE),
            ("Avg delivery days", f"{row['avg_days']:.1f}" if row["delivered"] else "–",
             f"promised {row['avg_promise']:.1f}", ui.ORANGE),
            ("Late share", ui.pct(row["late_share"]) if row["delivered"] else "–", "", ui.RED),
            ("Bad review share", ui.pct(row["bad_review_share"]), "", ui.TEAL),
            ("Revenue (items)", f"R$ {row['revenue']:,.0f}", f"main: {row['main_category']}", ui.GREY),
        ])
        monthly = so.groupby("year_month").agg(orders=("order_id", "count"), avg_days=("actual_days", "mean"),
                                               bad_review_share=("bad_review", "mean")).reset_index()
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(monthly, x="year_month", y="orders", title="Orders per month")
            fig.update_layout(xaxis_title=None); ui.show(fig, 360)
        with c2:
            fig = px.line(monthly, x="year_month", y="avg_days", markers=True, title="Avg delivery days per month")
            fig.update_layout(xaxis_title=None); ui.show(fig, 360)
        c1, c2 = st.columns(2)
        with c1:
            cat = so["category"].value_counts().head(10).reset_index()
            cat.columns = ["category", "orders"]
            fig = px.pie(cat, names="category", values="orders", hole=0.5, title="Categories sold")
            ui.show(fig, 360)
        with c2:
            dest = so.groupby("customer_state").agg(orders=("order_id", "count"),
                                                    avg_days=("actual_days", "mean")).reset_index()
            fig = px.bar(dest.sort_values("orders", ascending=False).head(15), x="customer_state", y="orders",
                         color="avg_days", color_continuous_scale="Oranges", title="Where this seller ships")
            fig.update_layout(xaxis_title=None); ui.show(fig, 360)
        yearly = so.groupby("year").agg(orders=("order_id", "count"), avg_days=("actual_days", "mean"),
                                        late_share=("is_late", "mean"), bad_review_share=("bad_review", "mean"),
                                        revenue=("total_price", "sum")).round(3)
        st.markdown("**Year-wise performance of this seller**")
        st.dataframe(yearly, width="stretch")

    with tab3:
        sy = (o.groupby(["year", "seller_id"])
              .agg(orders=("order_id", "count"), avg_days=("actual_days", "mean"),
                   late_share=("is_late", "mean"), bad_review_share=("bad_review", "mean"))
              .reset_index())
        per_year = sy.groupby("year").agg(active_sellers=("seller_id", "nunique"),
                                          avg_orders_per_seller=("orders", "mean"),
                                          median_seller_late_share=("late_share", "median"),
                                          median_seller_bad_share=("bad_review_share", "median")).reset_index()
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(per_year, x="year", y="active_sellers", text="active_sellers", title="Active sellers per year")
            fig.update_xaxes(type="category"); ui.show(fig, 360)
        with c2:
            fig = px.bar(per_year.melt(id_vars="year", value_vars=["median_seller_late_share", "median_seller_bad_share"]),
                         x="year", y="value", color="variable", barmode="group",
                         title="Typical seller: late share and bad review share per year")
            fig.update_xaxes(type="category"); fig.update_layout(yaxis_tickformat=".0%", legend_title=None)
            ui.show(fig, 360)
        big = sy[sy["orders"] >= 20]
        fig = px.box(big, x="year", y="avg_days", points=False,
                     title="Spread of seller average delivery days per year (sellers with ≥ 20 orders that year)")
        fig.update_xaxes(type="category"); ui.show(fig, 400)
        st.dataframe(per_year.round(3), hide_index=True, width="stretch")
