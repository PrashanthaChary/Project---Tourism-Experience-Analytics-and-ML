import joblib
import pandas as pd
import streamlit as st

@st.cache_resource
def load_model():
    return joblib.load("rating_model.joblib")

@st.cache_data
def load_data():
    return pd.read_csv("masterdata.csv")

model, df = load_model(), load_data()

st.title("Attraction Rating Predictor")

# Location: each list depends on the one before
# Location: each list depends on the one before
st.subheader("Where are you from?")   
location = df
ids = {}
for name, id_col in [("Continent", "ContinentId"), ("Region", "RegionId"),
                     ("Country", "CountryId"), ("CityName", "CityId")]:
    choice = st.selectbox(name, sorted(location[name].astype(str).unique()))
    location = location[location[name].astype(str) == choice]
    ids[id_col] = location[id_col].iloc[0]

st.subheader("Where do you want to visit?")
destinations = {"Bali": 1, "Malang": 2, "Yogyakarta": 3}
destination = st.selectbox("Destination", list(destinations))
places = df[df["AttractionCityId"] == destinations[destination]]
attraction = st.selectbox("Attraction", sorted(places["Attraction"].unique()))
mode = st.selectbox("Visit mode", sorted(df["VisitMode"].unique()))
year = st.number_input("Visit year", 2013, 2030, 2026)
month = st.slider("Visit month", 1, 12, 6)
user_id = st.text_input("User ID (leave empty if new)")

if st.button("Predict rating"):
    a = df[df["Attraction"] == attraction]
    past = df[df["UserId"].astype(str) == user_id.strip()]
    row = {**ids,
           "VisitYear": year,
           "VisitMonth": month,
           "VisitModeId": df.loc[df["VisitMode"] == mode, "VisitModeId"].iloc[0],
           "AttractionId": a["AttractionId"].iloc[0],
           "AttractionTypeId": a["AttractionTypeId"].iloc[0],
           "AttractionCityId": a["AttractionCityId"].iloc[0],
           "UserPastRating": past["Rating"].mean() if len(past) else -1,
           "AttractionPastRating": a["Rating"].mean()}
    X = pd.DataFrame([row])[list(model.feature_name_)]  # same order as training
    pred = min(max(model.predict(X)[0], 1), 5)
    st.success(f"Predicted rating: {pred:.2f} out of 5")