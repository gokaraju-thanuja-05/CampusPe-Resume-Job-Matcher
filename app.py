import streamlit as st
from pypdf import PdfReader
from io import BytesIO
from src.predictor import predict
st.set_page_config(page_title="Resume–Job Matcher",page_icon="📄",layout="wide")
st.title("Resume–Job Suitability Matcher")
st.caption("Prototype for the CampusPe AI/ML assignment. Score is a model-derived ranking signal, not a hiring probability.")
resume_text=st.text_area("Paste resume text",height=220,placeholder="Paste resume content here...")
uploaded=st.file_uploader("Or upload resume PDF",type=["pdf"])
if uploaded:
    try:
        reader=PdfReader(BytesIO(uploaded.read()))
        extracted="\n".join(page.extract_text() or "" for page in reader.pages)
        if extracted.strip():
            resume_text=extracted
            st.success("Text extracted from PDF. You can edit it above.")
        else: st.warning("No selectable text found. Try a text-based PDF or paste the resume.")
    except Exception as e: st.error(f"Could not read PDF: {e}")
job=st.text_area("Job description",height=220,placeholder="Paste job description here...")
if st.button("Evaluate match",type="primary"):
    if not resume_text.strip() or not job.strip(): st.warning("Enter both resume and job description.")
    else:
        try:
            result=predict(resume_text,job)
            st.metric("Matching score",f"{result['match_score']}/100")
            st.subheader(result["suitability"])
            st.write(result["prediction_explanation"])
            c1,c2=st.columns(2)
            with c1:
                st.markdown("**Matched skills**"); st.write(result["matched_skills"] or "No listed skill matches identified.")
            with c2:
                st.markdown("**Missing / unobserved job skills**"); st.write(result["missing_mandatory_requirements"] or "No listed job skills missing from resume text.")
            st.markdown("**Experience assessment**"); st.write(result["experience_assessment"])
            st.markdown("**Qualification assessment**"); st.write(result["qualification_assessment"])
            st.info(result["missing_information_note"])
            st.json(result)
        except FileNotFoundError as e: st.error(str(e))
