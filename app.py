"""
California housing — live demo (Streamlit).

Local:  streamlit run app.py
Public: deploy this repo on Streamlit Community Cloud (free URL).
"""

from __future__ import annotations

import streamlit as st
import pandas as pd

from housing_train import train_bundle

FEATURE_LABELS = {
    "MedInc": "Median income (tens of thousands)",
    "HouseAge": "Median house age",
    "AveRooms": "Average rooms per household",
    "AveBedrms": "Average bedrooms per household",
    "Population": "Block group population",
    "AveOccup": "Average household size",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
}


@st.cache_resource(show_spinner="Training models (first load only)…")
def cached_bundle():
    return train_bundle()


def main() -> None:
    st.set_page_config(
        page_title="California housing ML demo",
        page_icon="🏠",
        layout="wide",
    )

    bundle = cached_bundle()

    st.title("California housing ML demo")
    st.caption(
        "Preprocessing: standardized features. "
        "Regression predicts median house value (×$100k). "
        "Classification: above/below **training** median price (no leakage)."
    )

    with st.sidebar:
        st.header("Inputs")
        values: dict[str, float] = {}
        for col in bundle.feature_columns:
            lo, hi = bundle.slider_bounds[col]
            mid = (lo + hi) / 2
            label = FEATURE_LABELS.get(col, col)
            values[col] = st.slider(
                label,
                min_value=lo,
                max_value=hi,
                value=float(mid),
                format="%.4f" if col in ("Latitude", "Longitude") else "%.3f",
            )

        st.divider()
        reg_name = st.selectbox("Regression model", list(bundle.regressors.keys()))
        clf_name = st.selectbox("Classifier", list(bundle.classifiers.keys()))

    row = pd.DataFrame([values], columns=bundle.feature_columns)
    Xs = bundle.scaler.transform(row)

    reg = bundle.regressors[reg_name]
    price = float(reg.predict(Xs)[0])
    st.metric("Predicted median house value", f"{price:.3f} (×$100k ≈ ${price * 100_000:,.0f})")

    clf = bundle.classifiers[clf_name]
    cls = int(clf.predict(Xs)[0])
    label_txt = "Above training median" if cls == 1 else "At or below training median"
    st.metric("Predicted price tier", label_txt)

    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(Xs)[0]
        st.caption(
            f"P(at or below) = {proba[0]:.3f} · P(above) = {proba[1]:.3f}"
        )

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Regression on holdout test")
        st.dataframe(bundle.reg_metrics.round(4), use_container_width=True)
    with c2:
        st.subheader("Classification on holdout test")
        st.dataframe(bundle.clf_metrics.round(4), use_container_width=True)

    st.divider()
    st.markdown(
        "**Go live:** push this folder to GitHub → "
        "[Streamlit Community Cloud](https://streamlit.io/cloud) → New app → "
        "pick the repo and set main file to `app.py`."
    )


if __name__ == "__main__":
    main()
