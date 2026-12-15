import joblib
import numpy as np
import pandas as pd
import streamlit as st

model = joblib.load("recommend_model.joblib")
matrix, items = model["matrix"], model["items"]
popular = model["popular"]

st.title("Attraction Recommendation System")
user_id = st.text_input("User ID (leave empty if new)")
destination = st.selectbox("Destination", ["All", "Bali", "Malang", "Yogyakarta"])
k = st.slider("How many recommendations?", 1, 10, 5)

if st.button("Recommend"):
    tie_break = 1e-6 * popular / popular.max()
    user = matrix[matrix.index.astype(str) == user_id.strip()]
    visited = pd.Series(False, index=items.index)

    if len(user):
        ratings = user.iloc[0]
        visited = ratings > 0
        scores = pd.Series(ratings.to_numpy() @ model["sim"], index=items.index) + tie_break
        st.subheader("Already visited")
        st.write(", ".join(items.loc[visited, "Attraction"]))
    else:
        st.info("New user: showing the most popular attractions.")
        scores = popular.astype(float)

    allowed = ~visited
    if destination != "All":
        city = {"Bali": 1, "Malang": 2, "Yogyakarta": 3}[destination]
        allowed &= items["AttractionCityId"] == city

    top = scores[allowed].nlargest(k).index
    st.subheader("Recommended for you")
    if len(top):
        st.dataframe(items.loc[top, ["Attraction", "AttractionType", "AttractionAddress"]],
                     hide_index=True)
    else:
        st.warning("No unvisited attractions left in this destination.")
