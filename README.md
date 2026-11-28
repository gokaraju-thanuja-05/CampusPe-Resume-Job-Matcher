# CampusPe Resume–Job Suitability Matcher

A reproducible ML prototype for matching plain-text resumes to job descriptions. Built to address the CampusPe AI/ML Internship assignment.

## Important dataset note
CampusPe did not provide training data. This repository uses a **reproducibly generated synthetic dataset** (`data/synthetic_pairs.csv`) with labels created from a documented heuristic plus controlled noise. This makes the project runnable and demonstrates the ML workflow, but its scores are **not evidence of real-world hiring accuracy**. Validate on a human-labelled, representative dataset before operational use.

## Features
- Callable `predict(resume, job_description)` returning JSON-serializable output.
- Skill overlap, TF-IDF text similarity, experience and qualification features.
- Train/test split, baseline and three ML models; precision/recall/F1/ROC-AUC.
- EDA charts, experiment log, error cases and critical-thinking responses.
- Streamlit UI: PDF upload or resume text, job description and prediction details.

## Setup
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/generate_data.py
python src/train.py
streamlit run app.py
```

The training script saves the fitted model and vectorizer to `artifacts/`. Run it again after changing the dataset or feature code.

## Project layout
- `src/generate_data.py` – deterministic synthetic data generation.
- `src/features.py` – skill extraction and feature construction.
- `src/train.py` – split, compare models, metrics, charts and error analysis.
- `src/predictor.py` – prediction API.
- `app.py` – basic UI.
- `reports/` – generated metrics, EDA and error-analysis outputs.

## Output interpretation
`match_score` is a model-derived ranking score (0–100), **not a probability of hiring**. Suitability labels use fixed score bands: Suitable >= 70, Partially Suitable 45–69, Unsuitable < 45. Missing mandatory requirement evidence is reported separately from confirmed mismatch; text-only parsing cannot reliably infer absence from an incomplete resume.

## Assumptions and limitations
1. Synthetic labels encode a simplified skill/experience/qualification rubric and controlled noise.
2. Skill dictionary is finite; unknown skills can contribute through TF-IDF but may not appear in explicit skill lists.
3. Resume and job-description text may be incomplete, ambiguous, multilingual, or formatted unusually.
4. Protected attributes are not used; nevertheless, proxy bias can remain in language and employment-history patterns.
5. No real-world hiring validity is claimed. Human review and job-related validation are required.

## AI usage disclosure
AI assistance was used to help structure and implement this prototype. All code, outputs, data assumptions and claims should be independently run, reviewed and understood by the candidate before submission. Do not claim experimental results until reproduced locally.

## Reproducibility
Random seed: 42. The generated dataset is saved as CSV. The training script records model metrics, confusion matrix, EDA figures and up to 20 test errors in `reports/`.

## Reproduced synthetic experiment

After running the training pipeline, `reports/experiment_results.md` records the actual validation/test metrics. In this run, Logistic Regression was selected by validation F1; its test F1 was **0.878** and test ROC-AUC **0.889** on the synthetic label task. These values must not be presented as real-world candidate-job matching performance.
