# © 2025 Sangamesh Hulyal
# Licensed under the MIT License
# Original work for academic and personal research use only
import os
import streamlit as st
import numpy as np
import joblib
from serpapi import GoogleSearch
from datetime import datetime, timedelta
import base64
from dotenv import load_dotenv
from pathlib import Path
from career_intelligence import generate_career_report, select_relevant_search_results

load_dotenv()

#fuction for setting Background image(if necessary)
def set_bg(image_path):
    with open(image_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode()
    css = f"""
    <style>
    .stApp {{
        background-image: url("data:image/png;base64,{encoded_string}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# Set page configuration and title
st.set_page_config(page_title="Career Role and Company Predictor", layout="centered")
set_bg("Interface/image_1.jpg")

st.title("Career Role and Company Predictor")
experience = st.number_input("Years of Experience:", min_value=0)
education_level = st.selectbox("Education Level:", ["Diploma", "Bachelor", "Masters", "PhD"])

#Lets build a Job and Company Interface

'''---JOB CLASSIFIER INTERFACE 👇 ---'''

# Load JOB and COMPANY models
job_model = joblib.load("JOB_classifier/JOB_model.joblib")
company_model = joblib.load("COMPANY_classifier/COMPANY_model.joblib")

# Load label encoders
job_label = joblib.load("JOB_classifier/JOB_label_encoder.joblib")
company_label = joblib.load("COMPANY_classifier/COMPANY_label_encoder.joblib")

# Define features
internships = ['AIML', 'Cloud', 'Cybersecurity', 'DevOps', 'Software Dev', 'Web Dev']
languages = ['C#', 'C++', 'Go', 'Java', 'JavaScript', 'Python', 'R', 'Rust', 'SQL', 'TypeScript']
technologies = ['AI', 'Backend', 'Big Data', 'Cloud Computing', 'Cybersecurity', 'DBMS',
                'Data Analytics', 'DevOps', 'Front End', 'ML']

st.title("🔮 Job and Company Predictor")

# --- 1. CGPA ---
cgpa = st.slider("🎓 Enter your CGPA", 4.0, 10.0, step=0.1)

if cgpa < 6.0:
    st.markdown(
        "<span style='color:red; font-weight:bold;'>"
        "⚠️ Your CGPA is less than 6, which collapses most companies' eligibility criteria."
        "</span>",
        unsafe_allow_html=True,
    )

# --- 2. Internship types ---
selected_internships = st.multiselect("🛠️ Select Internship Types", internships)

# --- 3. Programming languages ---
selected_languages = st.multiselect("💻 Select Programming Languages", languages)

# --- 4. Technologies ---
selected_technologies = st.multiselect("📡 Select Technologies", technologies)

# Submit
if st.button("🚀 Predict"):

    # Binary encode input
    internship_values = [1 if i in selected_internships else 0 for i in internships]
    lang_values = [1 if l in selected_languages else 0 for l in languages]
    tech_values = [1 if t in selected_technologies else 0 for t in technologies]

    input_vector = [cgpa] + internship_values + lang_values + tech_values
    input_array = np.array(input_vector).reshape(1, -1)

    # --- Job Role Prediction ---
    job_pred_index = job_model.predict(input_array)[0]
    job_pred_label = job_label.inverse_transform([job_pred_index])[0]
    st.success(f"🎯 Predicted Job Role: **{job_pred_label}**")

    # --- Company Prediction (only if CGPA ≥ 6.0) ---
    if cgpa < 6.0:
        st.warning("❌ Company prediction is disabled due to CGPA below 6.")
    else:
        full_input = np.append(input_array[0], job_pred_index).reshape(1, -1)

        company_pred_index = company_model.predict(full_input)[0]
        company_pred_label = company_label.inverse_transform([company_pred_index])[0]
        st.success(f"🏢 Predicted Company: **{company_pred_label}**")

        # Top 3 company recommendations
        company_proba = company_model.predict_proba(full_input)[0]
        top3_indices = np.argsort(company_proba)[::-1][:3]
        predicted_companies = [company_label.inverse_transform([idx])[0] for idx in top3_indices]
        st.subheader("Top 3 Company Recommendations")
        st.caption("Experimental ML scores from a classifier trained partly on synthetic data. These scores are not hiring probabilities or guarantees.")
        for rank, idx in enumerate(top3_indices, start=1):
            label = predicted_companies[rank - 1]
            st.write(f"{rank}. **{label}** — experimental model score: **{company_proba[idx] * 100:.2f}%**")

        # Existing SERP API searches are reused for hiring and company news.
        def get_secret(name):
            value = os.getenv(name)
            if value:
                return value
            secrets_file = os.getenv("STREAMLIT_SECRETS_FILE")
            possible_files = [
                Path(secrets_file) if secrets_file else None,
                Path.cwd() / ".streamlit" / "secrets.toml",
                Path.home() / ".streamlit" / "secrets.toml",
            ]
            if not any(path is not None and path.is_file() for path in possible_files):
                return None
            try:
                return st.secrets.get(name)
            except Exception:
                return None

        def get_search_results(query, api_key, news_only=False):
            today = datetime.today()
            last_year = today - timedelta(days=365)
            params = {"engine": "google", "q": query, "api_key": api_key, "num": 10}
            if news_only:
                params["tbm"] = "nws"
                params["tbs"] = f"cdr:1,cd_min:{last_year.strftime('%m/%d/%Y')},cd_max:{today.strftime('%m/%d/%Y')}"
            search = GoogleSearch(params)
            search.timeout = 8000
            results = search.get_dict()
            result_key = "news_results" if news_only else "organic_results"
            return results.get(result_key, [])[:10]

        candidate_skills = selected_internships + selected_languages + selected_technologies
        serp_key = get_secret("SERP_API_API_KEY") or get_secret("SERPAPI_API_KEY")
        gemini_key = os.getenv("GEMINI_API_KEY")
        news = []
        if serp_key:
            seen_links = set()
            search_progress = st.empty()
            search_progress.info("Searching for company hiring information and industry news…")
            for company in predicted_companies:
                searches = [
                    ("Hiring information", f'"{company}" "{job_pred_label}" (jobs OR careers OR hiring OR openings OR vacancy)', False),
                    ("Company technology and industry news", f'"{company}" (technology OR partnership OR product OR industry OR innovation)', True),
                ]
                for topic, query, news_only in searches:
                    search_progress.info(f"Checking {company} for {topic.lower()}…")
                    try:
                        for article in get_search_results(query, serp_key, news_only=news_only):
                            text_blob = " ".join(str(article.get(key, "")) for key in ("title", "snippet", "link")).casefold()
                            interview_only = any(term in text_blob for term in ("interview questions", "interview guide", "interview preparation", "interview prep"))
                            hiring_signal = any(term in text_blob for term in ("job opening", "open position", "vacanc", "recruitment drive", "now hiring", "hiring for", "apply now", "job listing", "job posting"))
                            if interview_only or (topic == "Hiring information" and not hiring_signal):
                                continue
                            identity = article.get("link") or article.get("title")
                            if identity and identity not in seen_links:
                                seen_links.add(identity)
                                article["search_topic"] = topic
                                news.append(article)
                    except Exception:
                        st.warning(f"Could not retrieve {topic.lower()} for {company}.")
            search_progress.empty()
        else:
            st.info("Add a SERP API key to your environment or Streamlit secrets to enable company news.")

        st.subheader("Company Hiring and Industry News")
        if news:
            for rank, article in enumerate(news[:10], start=1):
                st.markdown(f"### {rank}. {article.get('title', 'News result')}")
                st.caption(article.get("search_topic", "Recent result"))
                meta = " | ".join(str(article[key]) for key in ("source", "date") if article.get(key))
                if meta:
                    st.caption(meta)
                image_url = article.get("thumbnail") or article.get("image")
                if isinstance(image_url, dict):
                    image_url = image_url.get("thumbnail") or image_url.get("original") or image_url.get("link")
                if isinstance(image_url, str) and image_url.startswith(("https://", "http://")):
                    st.image(image_url, width=480)
                if article.get("snippet"):
                    st.write(article["snippet"])
                if article.get("link"):
                    st.markdown(f"[Read source]({article['link']})")
        else:
            st.caption("No relevant hiring or company news results were returned.")

        st.subheader("AI-Powered Career Recommendations")
        if gemini_key:
            news_context = select_relevant_search_results(
                results=news,
                predicted_companies=predicted_companies,
                predicted_role=str(job_pred_label),
                candidate_is_fresher=(experience == 0),
                limit=7,
            )
            if news_context:
                st.caption(f"Sending {len(news_context)} deduplicated, relevant SERP results to Gemini.")
            else:
                st.caption("No sufficiently relevant SERP results were found; Gemini will base current-news guidance on that limitation.")
            profile = {
                "skills": candidate_skills,
                "internships": selected_internships,
                "programming_languages": selected_languages,
                "technologies": selected_technologies,
                "education_level": education_level,
                "experience_years": experience,
                "cgpa": cgpa,
            }
            predictions = {
                "predicted_job_role": str(job_pred_label),
                "predicted_company": str(company_pred_label),
                "top_three_companies": [
                    {"company": str(predicted_companies[rank]), "experimental_score_percent": round(float(company_proba[idx]) * 100, 2)}
                    for rank, idx in enumerate(top3_indices)
                ],
            }
            try:
                with st.spinner("Gemini is preparing your personalized career report…"):
                    report = generate_career_report(
                        profile=profile,
                        predictions=predictions,
                        search_results=news_context,
                        api_key=gemini_key,
                    )
                st.markdown(
                    "<style>.stApp h1, .stApp h2, .stApp h3 { color: #67d5ff !important; } "
                    ".stApp a { color: #8bd5ff !important; }</style>",
                    unsafe_allow_html=True,
                )
                st.markdown(report)
            except Exception as exc:
                details = str(exc).replace(gemini_key, "[redacted]")[:240]
                status = getattr(exc, "status_code", None)
                status_text = f" (HTTP {status})" if status else ""
                st.error(
                    f"Career guidance failed: {type(exc).__name__}{status_text}. "
                    f"{details or 'Check the Gemini key, model, network connection, or quota.'}"
                )
        else:
            st.info("Add GEMINI_API_KEY to your environment or Streamlit secrets to enable AI career guidance.")

























# import streamlit as st
# import numpy as np
# import joblib


# # Load models
# job_model = joblib.load("C:/Users/sanga/OneDrive/Desktop/Job_Company_Project/JOB_classifier/JOB_model.joblib")
# company_model = joblib.load("C:/Users/sanga/OneDrive/Desktop/Job_Company_Project/COMPANY_classifier/COMPANY_model.joblib")

# # Load label encoders
# job_label = joblib.load("C:/Users/sanga/OneDrive/Desktop/Job_Company_project/JOB_classifier/JOB_label_encoder.joblib")
# company_label = joblib.load("C:/Users/sanga/OneDrive/Desktop/Job_Company_Project/COMPANY_classifier/COMPANY_label_encoder.joblib")

# # Feature categories
# internship_types = ['AIML', 'Cloud', 'Cybersecurity', 'DevOps', 'Software Dev', 'Web Dev']
# programming_languages = ['C#', 'C++', 'Go', 'Java', 'JavaScript', 'Python', 'R', 'Rust', 'SQL', 'TypeScript']
# technologies = ['AI', 'Backend', 'Big Data', 'Cloud Computing', 'Cybersecurity', 'DBMS',
#                 'Data Analytics', 'DevOps', 'Front End', 'ML']

# st.title("🎓 Job & Company Predictor")

# # --- User Inputs ---
# cgpa = st.slider("Enter your CGPA:", 4.0, 10.0, step=0.1)
# selected_internships = st.multiselect("Select Internship Types (choose at least 1):", internship_types)
# selected_languages = st.multiselect("Select Programming Languages (choose at least 1):", programming_languages)
# selected_tech = st.multiselect("Select Technologies (choose at least 1):", technologies)

# # Ensure all inputs are given
# if st.button("Predict Job & Companies"):
#     if not selected_internships or not selected_languages or not selected_tech:
#         st.warning("⚠️ Please select at least one option from each category before prediction.")
#     else:
#         # Build input vector
#         input_vector = [cgpa]

#         # Internship One-hot
#         for intern in internship_types:
#             input_vector.append(1 if intern in selected_internships else 0)

#         # Language One-hot
#         for lang in programming_languages:
#             input_vector.append(1 if lang in selected_languages else 0)

#         # Technology One-hot
#         for tech in technologies:
#             input_vector.append(1 if tech in selected_tech else 0)

#         input_vector = np.array(input_vector).reshape(1, -1)

#         # Predict Job Role
#         job_pred_index = job_model.predict(input_vector)[0]
#         job_pred_label = job_label.inverse_transform([job_pred_index])[0]

#         st.subheader("🎯 Predicted Job Role:")
#         st.success(f"{job_pred_label}")

#         if cgpa < 6.0:
#             st.error("❌ YOUR CGPA IS LESS THAN 6.0 WHICH COLLAPSES MOST COMPANIES ELIGIBILITY.")
#             st.info("Only Job Role prediction is shown. Company prediction is skipped.")
#         else:
#             # Prepare input for company model
#             job_encoded = job_label.transform([job_pred_label])[0]
#             extended_input = np.append(input_vector, job_encoded).reshape(1, -1)

#             # Predict Top 3 Companies
#             company_probs = company_model.predict_proba(extended_input)[0]
#             top_3_indices = np.argsort(company_probs)[::-1][:3]
#             top_3_companies = company_label.inverse_transform(top_3_indices)
#             top_3_probs = company_probs[top_3_indices]

#             st.subheader("🏢 Top 3 Recommended Companies:")
#             for i, (comp, prob) in enumerate(zip(top_3_companies, top_3_probs), start=1):
#                 st.info(f"{i}. {comp} (Confidence: {prob:.2f})")















# import streamlit as st
# import numpy as np
# import joblib

# # Load models and encoders
# job_model = joblib.load("C:/Users/sanga/OneDrive/Desktop/Job_Company_Project/JOB_classifier/JOB_model.joblib")
# company_model = joblib.load("C:/Users/sanga/OneDrive/Desktop/Job_Company_Project/COMPANY_classifier/COMPANY_model.joblib")
# job_label = joblib.load("C:/Users/sanga/OneDrive/Desktop/Job_Company_project/JOB_classifier/JOB_label_encoder.joblib")
# company_label = joblib.load("C:/Users/sanga/OneDrive/Desktop/Job_Company_Project/COMPANY_classifier/COMPANY_label_encoder.joblib")

# # Input features
# input_features = [
#     'CGPA',
#     'Internship Type_AIML', 'Internship Type_Cloud', 'Internship Type_Cybersecurity',
#     'Internship Type_DevOps', 'Internship Type_Software Dev', 'Internship Type_Web Dev',
#     'Programming Language_C#', 'Programming Language_C++', 'Programming Language_Go',
#     'Programming Language_Java', 'Programming Language_JavaScript', 'Programming Language_Python',
#     'Programming Language_R', 'Programming Language_Rust', 'Programming Language_SQL',
#     'Programming Language_TypeScript',
#     'Technology_AI', 'Technology_Backend', 'Technology_Big Data', 'Technology_Cloud Computing',
#     'Technology_Cybersecurity', 'Technology_DBMS', 'Technology_Data Analytics',
#     'Technology_DevOps', 'Technology_Front End', 'Technology_ML'
# ]

# st.title("Job and Company Predictor App 🚀")

# # Collect user input
# cgpa = st.slider("CGPA", 6.0, 10.0, 8.0)

# internship_options = ['AIML', 'Cloud', 'Cybersecurity', 'DevOps', 'Software Dev', 'Web Dev']
# selected_internship = st.multiselect("Select Internship Types", internship_options)

# programming_options = ['C#', 'C++', 'Go', 'Java', 'JavaScript', 'Python', 'R', 'Rust', 'SQL', 'TypeScript']
# selected_programming = st.multiselect("Select Programming Languages", programming_options)

# tech_options = ['AI', 'Backend', 'Big Data', 'Cloud Computing', 'Cybersecurity',
#                 'DBMS', 'Data Analytics', 'DevOps', 'Front End', 'ML']
# selected_technologies = st.multiselect("Select Technologies", tech_options)

# # Prepare input vector
# def create_input_vector():
#     input_data = [0] * len(input_features)
#     input_data[0] = cgpa

#     for i, col in enumerate(input_features[1:], start=1):
#         feature_name = col.split('_', 1)[-1]
#         if (
#             ('Internship Type' in col and feature_name in selected_internship) or
#             ('Programming Language' in col and feature_name in selected_programming) or
#             ('Technology' in col and feature_name in selected_technologies)
#         ):
#             input_data[i] = 1
#     return np.array(input_data).reshape(1, -1)

# if st.button("Predict Job and Company"):
#     input_vector = create_input_vector()
    
#     # Predict job role
#     job_pred_index = job_model.predict(input_vector)[0]
#     job_pred_label = job_label.inverse_transform([job_pred_index])[0]
#     st.success(f"🎯 Predicted Job Role: **{job_pred_label}**")
    
#     # Add job role to input vector
#     # Append label encoded job role (not one-hot) to input
#     job_role_encoded_value = job_label.transform([job_pred_label])[0]
#     extended_input = np.append(input_vector, job_role_encoded_value).reshape(1, -1)


#     # Predict company
#     company_pred_index = company_model.predict(extended_input)[0]
#     company_pred_label = company_label.inverse_transform([company_pred_index])[0]
#     st.success(f"🏢 Predicted Company: **{company_pred_label}**")



