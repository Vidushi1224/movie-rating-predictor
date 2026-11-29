import streamlit as st
import pandas as pd
import joblib


@st.cache_resource
def load_bundle():
    return joblib.load("model/movie_model.joblib")


bundle = load_bundle()
model = bundle["model"]
features = bundle["features"]
genres = bundle["genres"]

st.title("Movie Rating Predictor")
st.write("Describe a movie and the model predicts its rating out of 10.")

runtime = st.slider("Runtime (minutes)", 40, 240, int(bundle["median_runtime"]))
year = st.slider("Release year", 1950, 2026, 2015)
budget_known = st.checkbox("I know the budget", value=True)
budget_m = st.number_input(
    "Budget (millions USD)", 0.0, 400.0, 30.0, disabled=not budget_known
)
selected = st.multiselect("Genres", genres, default=["Drama"])
is_english = st.checkbox("English language", value=True)
overview_len = st.slider("Plot description length (characters)", 0, 1000, 300)
has_tagline = st.checkbox("Has a tagline", value=True)

if st.button("Predict rating"):
    known = budget_known and budget_m > 0

    row = {f: 0 for f in features}          # start with every feature = 0
    row["runtime"] = runtime
    row["release_year"] = year
    row["budget"] = budget_m * 1_000_000 if known else bundle["median_budget"]
    row["budget_missing"] = 0 if known else 1
    for g in selected:
        row["genre_" + g] = 1
    row["is_english"] = int(is_english)
    row["num_genres"] = len(selected)
    row["overview_len"] = overview_len
    row["tagline_missing"] = 0 if has_tagline else 1

    X = pd.DataFrame([row])[features]       # same column order as training
    prediction = model.predict(X)[0]

    st.metric("Predicted rating", f"{prediction:.1f} / 10")
    st.caption("Typical error is about ±0.55 stars on movies it has not seen.")