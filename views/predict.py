import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st

import data_loader as dl
import ui
from features import make_input_row


def predict(bundle, row):
    days = float(bundle["days_model"].predict(row)[0])
    risk = float(bundle["review_model"].predict_proba(row)[0, 1])
    return days, risk


def show_result(bundle, row, actual=None):
    cut = float(bundle["cut_off"])
    days, risk = predict(bundle, row)
    promise = float(row["promised_days"].iloc[0])
    high = risk >= cut
    c1, c2 = st.columns(2)
    ui.result_card(c1, "Estimated delivery time", f"{days:.1f} days",
                   f"customer is promised {promise:.1f} days → "
                   + ("model expects it EARLY" if days < promise else "model expects it LATE"),
                   ui.TEAL if days <= promise else ui.RED)
    ui.result_card(c2, "Bad-review (1–2★) probability", f"{risk * 100:.1f}%",
                   ("HIGH RISK" if high else "LOW RISK") + f" · alert when ≥ {cut * 100:.0f}% (saved model cut-off)",
                   ui.RED if high else ui.BLUE)
    if actual is not None:
        st.write("")
        a1, a2 = st.columns(2)
        a1.info(f"**Actual delivery:** {actual['actual_days']:.1f} days "
                f"(error {days - actual['actual_days']:+.1f} days)" if pd.notna(actual["actual_days"])
                else "**Actual delivery:** order was not delivered")
        a2.info(f"**Actual review:** {int(actual['review_score'])}★ "
                f"({'bad' if actual['review_score'] <= 2 else 'fine'})" if pd.notna(actual["review_score"])
                else "**Actual review:** none")
    with st.expander("Exact input row sent to both models (22 features, saved order)"):
        st.dataframe(row.T.rename(columns={row.index[0]: "value"}).astype(str), width="stretch")


def render():
    bundle = dl.load_bundle()
    inputs = bundle["inputs"]
    ui.header("Live prediction", "Uses the saved pipelines (same preprocessing as training) — nothing is retrained")

    mode = st.radio("Mode", ["Enter a new order", "Check a real test order"], horizontal=True)

    if mode == "Check a real test order":
        o = dl.load_orders()
        test = o[o["split"] == "test"]
        st.caption(f"{len(test):,} orders from the test period (never seen in training).")
        oid = st.text_input("order_id (leave empty for a random one)").strip()
        if oid:
            pick = test[test["order_id"] == oid]
            if pick.empty:
                st.error("order_id not found in the test period."); return
        else:
            if "rand_seed" not in st.session_state:
                st.session_state.rand_seed = 0
            if st.button("Pick another random order"):
                st.session_state.rand_seed += 1
            pick = test.sample(1, random_state=st.session_state.rand_seed)
        r = pick.iloc[0]
        st.markdown(f"**{r['order_id']}** · {r['category']} · seller {r['seller_state']} → customer "
                    f"{r['customer_state']} · {r['distance_km']:.0f} km · bought {r['order_purchase_timestamp']:%d %b %Y %H:%M}")
        show_result(bundle, pick[inputs], actual=r)
        return

    seen = dl.model_categories(bundle)
    categories = sorted(seen["days_model"]["category"] | seen["review_model"]["category"])
    cust_states = sorted(seen["days_model"]["customer_state"] | seen["review_model"]["customer_state"])
    sell_states = sorted(seen["days_model"]["seller_state"] | seen["review_model"]["seller_state"])
    routes = dl.route_stats()
    history = dl.seller_history()
    med = bundle["train_medians"]

    st.markdown("##### 1 · Product and route")
    c1, c2, c3 = st.columns(3)
    category = c1.selectbox("Category", categories, index=categories.index("bed_bath_table"))
    seller_state = c2.selectbox("Seller state", sell_states, index=sell_states.index("SP"))
    customer_state = c3.selectbox("Customer state", cust_states, index=cust_states.index("RJ"))

    route = routes.loc[(seller_state, customer_state)] if (seller_state, customer_state) in routes.index else None
    if route is not None:
        st.caption(f"Real orders on this route: {int(route['orders']):,} · median distance {route['median_km']:.0f} km · "
                   f"median promised {route['median_promise']:.1f} days (used as defaults below)")
    else:
        st.caption("No past orders on this route — enter distance and promised days yourself.")

    c1, c2 = st.columns(2)
    distance_km = c1.number_input("Seller → customer distance (km)", 0.0, 5000.0,
                                  float(round(route["median_km"])) if route is not None else float(round(med["distance_km"])),
                                  step=10.0, help="Straight-line distance between the seller's and customer's zip codes.")
    promised_days = c2.number_input("Promised delivery window (days)", 1.0, 160.0,
                                    float(round(route["median_promise"], 1)) if route is not None else 24.0, step=1.0,
                                    help="Days between purchase and the estimated delivery date shown to the customer.")

    st.markdown("##### 2 · Basket and payment")
    c1, c2, c3, c4 = st.columns(4)
    items_count = c1.number_input("Items", 1, 25, 1)
    sellers_count = c2.number_input("Different sellers", 1, 5, 1)
    total_price = c3.number_input("Total item price (R$)", 0.0, 15000.0, 120.0, step=10.0)
    total_freight = c4.number_input("Total freight (R$)", 0.0, 2000.0, 20.0, step=1.0)
    c1, c2, c3, c4 = st.columns(4)
    total_weight = c1.number_input("Total weight (g)", 0.0, 200000.0, 1500.0, step=100.0)
    total_volume = c2.number_input("Total volume (cm³)", 0.0, 1_000_000.0, 8000.0, step=500.0)
    installments = c3.number_input("Instalments", 1, 24, 2)
    payment_count = c4.number_input("Payment methods used", 1, 10, 1)
    paid_total = st.number_input("Total paid (R$)", 0.0, 20000.0, float(total_price + total_freight), step=10.0,
                                 help="Usually price + freight.")

    st.markdown("##### 3 · Purchase time and seller history")
    c1, c2 = st.columns(2)
    when = c1.date_input("Purchase date", dt.date(2018, 6, 15))
    hour = c2.slider("Purchase hour", 0, 23, 14)
    seller_mode = st.radio("Seller", ["Existing seller (use their real history)", "New seller / enter manually"],
                           horizontal=True)
    if seller_mode.startswith("Existing"):
        ids = history.index.tolist()
        sid = st.selectbox("seller_id (sorted by number of orders)", ids,
                           format_func=lambda x: f"{x} · {history.loc[x, 'seller_state']} · "
                                                 f"{int(history.loc[x, 'orders_so_far'])} orders")
        seller_orders_before = int(history.loc[sid, "orders_so_far"])
        avg = history.loc[sid, "avg_days_so_far"]
        seller_avg_days_before = float(avg) if pd.notna(avg) else float(med["seller_avg_days_before"])
        st.caption(f"History used: {seller_orders_before} previous orders, average delivery "
                   f"{seller_avg_days_before:.1f} days" + ("" if pd.notna(avg) else " (no delivered orders → training median, as in training)"))
        if history.loc[sid, "seller_state"] != seller_state:
            st.warning(f"This seller is in {history.loc[sid, 'seller_state']}, but seller state above is {seller_state}.")
    else:
        c1, c2 = st.columns(2)
        seller_orders_before = c1.number_input("Seller's previous orders", 0, 5000, 0)
        seller_avg_days_before = c2.number_input("Seller's past average delivery days", 0.5, 100.0,
                                                 float(round(med["seller_avg_days_before"], 1)),
                                                 help="Unknown for a new seller → the training median is used, "
                                                      "exactly how training filled this gap.")

    # ---------- validation ----------
    problems = []
    if sellers_count > items_count:
        problems.append("Different sellers cannot be more than the number of items.")
    if total_weight <= 0:
        problems.append("Total weight must be more than 0 g.")
    if total_volume <= 0:
        problems.append("Total volume must be more than 0 cm³.")
    if total_price <= 0:
        problems.append("Total item price must be more than 0.")
    if paid_total < total_price * 0.5:
        problems.append("Total paid looks too low compared with the item price.")
    if customer_state not in seen["days_model"]["customer_state"] or seller_state not in seen["days_model"]["seller_state"]:
        st.warning("This state never appeared in the delivery model's training data — the model will treat it as unknown.")

    if st.button("Predict", type="primary", width="stretch"):
        if problems:
            for p in problems:
                st.error(p)
            return
        values = dict(category=category, customer_state=customer_state, seller_state=seller_state,
                      items_count=items_count, sellers_count=sellers_count, total_price=total_price,
                      total_freight=total_freight, total_weight=total_weight, total_volume=total_volume,
                      paid_total=paid_total, installments=installments, payment_count=payment_count,
                      distance_km=distance_km, promised_days=promised_days, month=when.month,
                      weekday=when.weekday(), hour=hour, seller_orders_before=seller_orders_before,
                      seller_avg_days_before=seller_avg_days_before)
        row = make_input_row(values, inputs)
        show_result(bundle, row)
