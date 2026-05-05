import streamlit as st
import pandas as pd
import pickle

# load model
model = pickle.load(open("model.pkl", "rb"))
cols = pickle.load(open("columns.pkl", "rb"))

st.set_page_config(page_title="Cricket Predictor", layout="centered")

st.title("🏏 Cricket Win Predictor (PRO)")

# ---------------- TEAM LIST ----------------
teams = [
    "Mumbai Indians",
    "Chennai Super Kings",
    "Royal Challengers Bangalore",
    "Kolkata Knight Riders",
    "Delhi Capitals",
    "Punjab Kings",
    "Rajasthan Royals",
    "Sunrisers Hyderabad",
    "Gujarat Titans",
    "Lucknow Super Giants"
]

cities = ["Mumbai", "Delhi", "Chennai", "Kolkata", "Bangalore"]

# ---------------- INPUT UI ----------------
col1, col2 = st.columns(2)

with col1:
    batting_team = st.selectbox("Batting Team", teams)
with col2:
    bowling_team = st.selectbox("Bowling Team", teams)

city = st.selectbox("Match City", cities)

st.markdown("### 📊 Match Situation")

col3, col4 = st.columns(2)

with col3:
    score = st.number_input("Current Score", min_value=0)
    overs = st.number_input("Overs Completed", min_value=0.1, max_value=20.0)
with col4:
    target = st.number_input("Target", min_value=1)
    wickets = st.number_input("Wickets Fallen", min_value=0, max_value=10)

# ---------------- AUTO CALC ----------------
balls_left = 120 - int(overs * 6)
runs_left = target - score

run_rate = score / overs if overs > 0 else 0
req_run_rate = (runs_left * 6) / balls_left if balls_left > 0 else 0

# ---------------- DISPLAY ----------------
st.markdown("### 📈 Live Match Stats")

col5, col6, col7, col8 = st.columns(4)

col5.metric("Runs Left", runs_left)
col6.metric("Balls Left", balls_left)
col7.metric("Run Rate", f"{run_rate:.2f}")
col8.metric("Req RR", f"{req_run_rate:.2f}")

# ---------------- PREDICTION ----------------
if st.button("🚀 Predict Win Probability"):

    input_df = pd.DataFrame({
        "batting_team": [batting_team],
        "bowling_team": [bowling_team],
        "city": [city],
        "runs_left": [runs_left],
        "balls_left": [balls_left],
        "wickets": [wickets],
        "total_runs": [target],
        "run_rate": [run_rate],
        "req_run_rate": [req_run_rate]
    })

    # encoding
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=cols, fill_value=0)

    result = model.predict_proba(input_df)

    win = result[0][1] * 100
    lose = result[0][0] * 100

    st.markdown("## 🏆 Prediction Result")

    st.progress(int(win))

    col9, col10 = st.columns(2)

    col9.success(f"Win Chance: {win:.2f}%")
    col10.error(f"Lose Chance: {lose:.2f}%")