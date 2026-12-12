import os
from datetime import datetime

import httpx
import streamlit as st

st.set_page_config(page_title="Zomato Order Intelligence", layout="wide")
st.title("Zomato Order Intelligence")
st.caption("Support assistant and order predictions")

api_base_url = st.sidebar.text_input(
    "FastAPI backend URL",
    value=os.getenv("API_BASE_URL", ""),
    help="Enter the deployed FastAPI service URL, or set API_BASE_URL locally.",
).strip().rstrip("/")

if not api_base_url:
    st.info("Enter the base URL of the separately deployed FastAPI backend.")
    st.stop()


def api_request(method: str, path: str, payload: dict | None = None) -> dict | None:
    try:
        response = httpx.request(
            method,
            f"{api_base_url}{path}",
            json=payload,
            timeout=60.0,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        try:
            body = error.response.json()
            detail = (
                body.get("detail", error.response.text)
                if isinstance(body, dict)
                else body
            )
        except ValueError:
            detail = error.response.text
        st.error(f"API returned {error.response.status_code}: {detail}")
        return None
    except httpx.RequestError as error:
        st.error(f"Could not connect to the FastAPI backend: {error}")
        return None

    return response.json()


try:
    health = httpx.get(f"{api_base_url}/health", timeout=5.0)
    health.raise_for_status()
    st.sidebar.success("Backend connected")
except httpx.HTTPError as error:
    st.sidebar.warning(f"Backend unavailable: {error}")

support_tab, predictions_tab = st.tabs(["Support", "Predictions"])

with support_tab:
    st.subheader("Policy support")
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("source"):
                st.caption(f"Source: {message['source']}")

    question = st.chat_input("Ask about orders, delivery, refunds, or payments")
    if question:
        st.session_state.chat_messages.append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Looking up the relevant policy..."):
                result = api_request("POST", "/support/ask", {"question": question})
            if result is not None:
                answer = result.get("answer", "The backend returned no answer.")
                sources = result.get("sources") or []
                source = sources[0].get("doc_id") if sources else None
                st.write(answer)
                if source:
                    st.caption(f"Source: {source}")
                st.session_state.chat_messages.append(
                    {"role": "assistant", "content": answer, "source": source}
                )

with predictions_tab:
    st.subheader("Order predictions")
    with st.form("order_prediction"):
        left, right = st.columns(2)
        with left:
            customer_id = st.number_input("Customer ID", min_value=1, value=1001)
            restaurant_id = st.number_input("Restaurant ID", min_value=1, value=101)
            order_ts = st.text_input(
                "Order timestamp (ISO format)",
                value=datetime.now().isoformat(timespec="seconds"),
            )
            city = st.text_input("City", value="Bengaluru")
            items = st.number_input("Number of items", min_value=1, value=2)
            order_value_inr = st.number_input(
                "Order value (INR)", min_value=0.01, value=450.0
            )
        with right:
            distance_km = st.number_input(
                "Distance (km)", min_value=0.01, value=3.0
            )
            prep_time_min = st.number_input(
                "Preparation time (minutes)", min_value=0.01, value=20.0
            )
            rider_load = st.number_input("Rider load", min_value=0, value=1)
            weather = st.selectbox("Weather", ["clear", "rain", "heavy_rain"])
            payment_mode = st.text_input("Payment mode", value="UPI")
            promo_used = st.checkbox("Promotion used")

        estimate_eta = st.form_submit_button("Estimate delivery time")
        estimate_cancel = st.form_submit_button("Check cancellation risk")

    order = {
        "customer_id": int(customer_id),
        "restaurant_id": int(restaurant_id),
        "order_ts": order_ts,
        "city": city,
        "items": int(items),
        "order_value_inr": float(order_value_inr),
        "distance_km": float(distance_km),
        "prep_time_min": float(prep_time_min),
        "rider_load": int(rider_load),
        "weather": weather,
        "payment_mode": payment_mode,
        "promo_used": int(promo_used),
    }

    if estimate_eta:
        result = api_request("POST", "/predict/eta", order)
        if result is not None:
            st.metric("Estimated delivery time", f"{result['eta_minutes']:.1f} minutes")

    if estimate_cancel:
        result = api_request("POST", "/predict/cancel-risk", order)
        if result is not None:
            st.metric(
                "Cancellation risk",
                f"{result['cancel_probability']:.1%}",
                delta="Flagged" if result["flag"] else "Not flagged",
            )
