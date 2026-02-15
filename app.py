import streamlit as st
import numpy as np
import pandas as pd
import joblib

# ---------------- Load model + scaler ----------------
best_model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")

# ---------------- Mappings (match your training) ----------------
FREQ_MAP = {"Never": 1, "Rarely": 2, "Sometimes": 3, "Often": 4, "Always": 5}

TIME_MAP = {
    "Less than 30 minutes": 1,
    "30-60 minutes": 2,
    "1-2 hours": 3,
    "2-4 hours": 4,
    "More than 4 hours": 5
}

GENDER_MAP = {"Male": 0, "Female": 1, "Prefer not to say": 2}

PROFESSION_MAP = {
    "Student": 0,
    "Unemployed": 1,
    "Self-employed / Freelancer": 2,
    "Private Job": 3,
    "Government Job": 4,
    "Business Owner": 5,
    "Healthcare": 6,
    "Teacher / Education": 7,
    "Engineer / IT": 8,
    "Other": 9
}

# If your training used different mapping, change it here
COMP_FEEL_MAP = {
    "Much Better": 0,
    "Slightly Better": 1,
    "No Change": 2,
    "Slightly Worse": 3,
    "Much Worse": 4
}

OUTCOME_LABELS = {0: "Normal", 1: "Mild", 2: "Severe"}

# ---------------- Recommendation logic ----------------
def recommend(outcome: int):
    if outcome == 0:
        return {
            "message": "✅ You seem okay as per analysis. Maintain good sleep hygiene, take regular breaks, stay physically active and follow the guideline below.",
            "refs": [
                ("World Health Organization – Mental Health",
                 "https://www.who.int/news-room/fact-sheets/detail/mental-health-strengthening-our-response"),
                ("National Sleep Foundation – Sleep Health",
                 "https://www.sleepfoundation.org/how-sleep-works/healthy-sleep-tips")
            ]
        }

    if outcome == 1:
        return {
            "message": "⚠️ Mild symptoms detected as per analysis. Regular exercise, reducing screen time, limiting mindless social media use, and maintaining a consistent sleep schedule may help. "
            "Follow the guideline below.",
            "refs": [
                ("American Psychological Association – Stress Management",
                 "https://www.apa.org/topics/stress"),
                ("Twenge et al. (2018) – Screen Time & Mental Health",
                 "https://journals.sagepub.com/doi/10.1177/2167702617723376")
            ]
        }

    return {
        "message": "🚨 Elevated symptoms detected as per analysis. It is strongly recommended to consult a mental health professional for proper evaluation and follow the guideline below for your guidence.",
        "refs": [
            ("WHO – Depression",
             "https://www.who.int/news-room/fact-sheets/detail/depression"),
            ("National Institute of Mental Health – When to Seek Help",
             "https://www.nimh.nih.gov/health/topics/depression")
        ]
    }

# ---------------- Feature engineering ----------------
def build_features(
    age, gender, daily_time_spent,
    mindless_use_freq, distraction_when_busy_freq, restless_without_sm, distraction_impact,
    concentration_difficulty_freq, sm_negative_impact_freq,
    social_comparison_freq, comparison_feelings, validation_seeking_freq,
    low_mood_freq, interest_fluctuation_freq, sleep_issues_freq
):
    gender_n = GENDER_MAP[gender]
    time_n = TIME_MAP[daily_time_spent]

    mindless_n = FREQ_MAP[mindless_use_freq]
    distract_busy_n = FREQ_MAP[distraction_when_busy_freq]
    restless_n = FREQ_MAP[restless_without_sm]

    conc_diff_n = FREQ_MAP[concentration_difficulty_freq]
    sm_neg_n = FREQ_MAP[sm_negative_impact_freq]

    social_comp_n = FREQ_MAP[social_comparison_freq]
    comp_feel_n = COMP_FEEL_MAP[comparison_feelings]
    valid_seek_n = FREQ_MAP[validation_seeking_freq]

    low_mood_n = FREQ_MAP[low_mood_freq]
    interest_fluc_n = FREQ_MAP[interest_fluctuation_freq]
    sleep_n = FREQ_MAP[sleep_issues_freq]

    # ---- composite scores ----
    purpose = mindless_n + distract_busy_n + restless_n + distraction_impact
    anxiety = sm_neg_n + conc_diff_n
    self_esteem = social_comp_n + comp_feel_n + valid_seek_n
    depression = low_mood_n + interest_fluc_n + sleep_n

    X = pd.DataFrame([{
        "age": age,
        "gender": gender_n,
        "daily_time_spent": time_n,
        "purpose": purpose,
        "Anxiety Score": anxiety,
        "Self Esteem Score": self_esteem,
        "Depression Score": depression
    }])

    scores = {
        "purpose": purpose,
        "anxiety": anxiety,
        "self_esteem": self_esteem,
        "depression": depression,
        "total": purpose + anxiety + self_esteem + depression
    }

    return X, scores

# ---------------- UI ----------------
st.set_page_config(page_title="Mental Health Screener", page_icon="🧠", layout="centered")
st.title("🧠 Mental Health Recommendation System")
st.caption("This is a screening tool, not a medical diagnosis.")

with st.form("survey"):
    age = st.number_input("Age", min_value=10, max_value=100, value=22)
    gender = st.selectbox("Gender", list(GENDER_MAP.keys()))
    profession = st.selectbox("Profession", list(PROFESSION_MAP.keys()))
    daily_time_spent = st.selectbox("Average time on social media per day", list(TIME_MAP.keys()))

    st.subheader("Behavior")
    mindless_use_freq = st.selectbox("Mindless browsing frequency", list(FREQ_MAP.keys()))
    distraction_when_busy_freq = st.selectbox("Distracted during tasks", list(FREQ_MAP.keys()))
    restless_without_sm = st.selectbox("Restless without social media", list(FREQ_MAP.keys()))
    distraction_impact = st.slider("Distraction impact (1–5)", 1, 5, 3)

    st.subheader("Focus / Productivity")
    concentration_difficulty_freq = st.selectbox("Difficulty concentrating", list(FREQ_MAP.keys()))
    sm_negative_impact_freq = st.selectbox("Social media hurts productivity", list(FREQ_MAP.keys()))

    st.subheader("Self-esteem")
    social_comparison_freq = st.selectbox("Compare yourself with others", list(FREQ_MAP.keys()))
    comparison_feelings = st.selectbox("Feeling after comparison", list(COMP_FEEL_MAP.keys()))
    validation_seeking_freq = st.selectbox("Seek validation (likes/comments)", list(FREQ_MAP.keys()))

    st.subheader("Mood / Sleep (past 2 weeks)")
    low_mood_freq = st.selectbox("Felt depressed/sad", list(FREQ_MAP.keys()))
    interest_fluctuation_freq = st.selectbox("Motivation fluctuates", list(FREQ_MAP.keys()))
    sleep_issues_freq = st.selectbox("Sleep issues", list(FREQ_MAP.keys()))

    submit = st.form_submit_button("Predict")

if submit:
    X, scores = build_features(
        age, gender, daily_time_spent,
        mindless_use_freq, distraction_when_busy_freq, restless_without_sm, distraction_impact,
        concentration_difficulty_freq, sm_negative_impact_freq,
        social_comparison_freq, comparison_feelings, validation_seeking_freq,
        low_mood_freq, interest_fluctuation_freq, sleep_issues_freq
    )

    X_scaled = scaler.transform(X)
    pred = int(best_model.predict(X_scaled)[0])

    st.markdown("## Result")
    st.success(f"Prediction: **{OUTCOME_LABELS.get(pred, pred)}**")

    rec = recommend(pred)
    st.info(rec["message"])

    st.markdown("### 📚 References")
    for title, link in rec["refs"]:
        st.markdown(f"- [{title}]({link})")
