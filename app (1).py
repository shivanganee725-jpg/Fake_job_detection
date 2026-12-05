import re
import joblib
import pandas as pd
import streamlit as st
from scipy.sparse import hstack, csr_matrix

st.set_page_config(page_title="Fake Job Detection", page_icon="🔎", layout="centered")
st.title("🔎 Fake Job Posting Detection")
st.write("Enter job posting details to check whether the job appears fake or real.")

@st.cache_resource
def load_artifacts():
    model = joblib.load("fake_job_model.pkl")
    vectorizer = joblib.load("fake_job_vectorizer.pkl")
    scaler = joblib.load("fake_job_scaler.pkl")
    return model, vectorizer, scaler

try:
    model, vectorizer, scaler = load_artifacts()
except Exception as e:
    st.error("Model files could not be loaded. Make sure all three .pkl files are in the same GitHub repository folder as app.py.")
    st.code("fake_job_model.pkl\nfake_job_vectorizer.pkl\nfake_job_scaler.pkl")
    st.stop()

numeric_features = [
    "feat_upfront_payment_terms",
    "feat_personal_financial_data_terms",
    "feat_messaging_app_terms",
    "feat_urgency_pressure_terms",
    "feat_unrealistic_income_terms",
    "feat_free_email_count",
    "feat_email_count",
    "feat_phone_number_count",
    "feat_url_count",
    "has_company_logo",
    "has_questions",
    "feat_company_profile_missing",
    "feat_salary_provided",
    "feat_total_job_text_chars",
]

with st.form("job_form"):
    title = st.text_input("Job title")
    company_profile = st.text_area("Company profile")
    description = st.text_area("Job description")
    requirements = st.text_area("Requirements")
    benefits = st.text_area("Benefits")
    col1, col2, col3 = st.columns(3)
    with col1:
        has_company_logo = st.selectbox("Company logo present?", ["Yes", "No"])
    with col2:
        has_questions = st.selectbox("Screening questions present?", ["Yes", "No"])
    with col3:
        salary_provided = st.selectbox("Salary provided?", ["Yes", "No"])
    submitted = st.form_submit_button("Check job")

if submitted:
    combined = f"{title} {company_profile} {description} {requirements} {benefits}".strip()
    t = combined.lower()

    row = {
        "feat_upfront_payment_terms": int(any(w in t for w in ["upfront", "registration fee", "deposit", "pay to apply"])),
        "feat_personal_financial_data_terms": int(any(w in t for w in ["bank account", "ssn", "credit card", "routing number"])),
        "feat_messaging_app_terms": int(any(w in t for w in ["whatsapp", "telegram", "hangouts", "signal"])),
        "feat_urgency_pressure_terms": int(any(w in t for w in ["urgent", "immediate start", "act now", "limited spots"])),
        "feat_unrealistic_income_terms": int(any(w in t for w in ["easy money", "per day", "weekly payout", "no experience needed"])),
        "feat_free_email_count": len(re.findall(r"[\w\.-]+@(?:gmail|yahoo|hotmail|outlook)\.com", t)),
        "feat_email_count": len(re.findall(r"[\w\.-]+@[\w\.-]+\.\w+", t)),
        "feat_phone_number_count": len(re.findall(r"\+?\d[\d\-\(\) ]{8,}\d", combined)),
        "feat_url_count": len(re.findall(r"https?://\S+|www\.\S+", t)),
        "has_company_logo": int(has_company_logo == "Yes"),
        "has_questions": int(has_questions == "Yes"),
        "feat_company_profile_missing": int(company_profile.strip() == ""),
        "feat_salary_provided": int(salary_provided == "Yes"),
        "feat_total_job_text_chars": len(combined),
    }

    text_matrix = vectorizer.transform([combined])
    numeric_df = pd.DataFrame([row], columns=numeric_features)
    numeric_matrix = scaler.transform(numeric_df[numeric_features].values)
    final_matrix = hstack([text_matrix, csr_matrix(numeric_matrix)])

    prediction = int(model.predict(final_matrix)[0])
    probabilities = model.predict_proba(final_matrix)[0]

    if prediction == 0:
        st.error(f"⚠️ Prediction: FAKE JOB — model confidence {probabilities[0] * 100:.2f}%")
    else:
        st.success(f"✅ Prediction: REAL JOB — model confidence {probabilities[1] * 100:.2f}%")

    st.caption("This is a machine-learning prediction, not a guarantee. Verify the employer independently.")
