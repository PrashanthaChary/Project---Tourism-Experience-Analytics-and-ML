import joblib
import pandas as pd
import streamlit as st

model = joblib.load("mode_model.joblib")
df = pd.read_csv("masterdata.csv")

st.title("Visit Mode Predictor")

st.subheader("Where are you from?")
location = df
row = {}
for name, id_col in [("Continent", "ContinentId"), ("Region", "RegionId"),
                     ("Country", "CountryId"), ("CityName", "CityId")]:
    choice = st.selectbox(name, sorted(location[name].astype(str).unique()))
    location = location[location[name].astype(str) == choice]
    row[id_col] = location[id_col].iloc[0]

st.subheader("Where do you want to visit?")
destinations = {"Bali": 1, "Malang": 2, "Yogyakarta": 3}
destination = st.selectbox("Destination", list(destinations))
places = df[df["AttractionCityId"] == destinations[destination]]
attraction = st.selectbox("Attraction", sorted(places["Attraction"].unique()))
year = st.number_input("Visit year", 2013, 2030, 2026)
month = st.slider("Visit month", 1, 12, 6)
user_id = st.text_input("User ID (leave empty if new)")

if st.button("Predict visit mode"):
    a = df[df["Attraction"] == attraction]
    u = df[df["UserId"].astype(str) == user_id.strip()]
    row["VisitYear"] = year
    row["VisitMonth"] = month
    for col in ["AttractionId", "AttractionTypeId", "AttractionCityId"]:
        row[col] = a[col].iloc[0]
    for name, past in [("User", u), ("Attraction", a)]:
        row[name + "Visits"] = len(past)
        for m in sorted(df["VisitMode"].unique()):
            row[name + "_" + m] = (past["VisitMode"] == m).mean() if len(past) else -1
    X = pd.DataFrame([row])[list(model.feature_name_)]
    probs = model.predict_proba(X)[0]
    st.success("Predicted visit mode: " + model.classes_[probs.argmax()])
    st.bar_chart(pd.Series(probs, index=model.classes_))
