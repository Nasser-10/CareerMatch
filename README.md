# CareerMatch

**AI-powered resume classification, job search, and job matching.**

CareerMatch is a [Streamlit](https://streamlit.io) application backed by NLP
models. It takes a free-text resume, predicts a career category, searches a
corpus of real IT job postings, and recommends the jobs most similar to a
candidate's resume.

---

## Features

- 👤 **Resume classification** — predict a resume's career category (24
  categories, e.g. `INFORMATION-TECHNOLOGY`, `ENGINEERING`, `HEALTHCARE`,
  `FINANCE`, …) with a confidence score and top-k alternatives. Accepts pasted
  text or uploaded **PDF / DOCX / TXT** resumes. Model:
  TF-IDF + Logistic Regression. See `src/classification/cv_classifier.py`.
- 🧩 **Job classification** — predict a job posting's category (25 IT
  categories, e.g. `Java`, `DevOps`, `QA`, `Data Science`, …). Model:
  TF-IDF + Logistic Regression. See `src/classification/job_classifier.py`.
- 🔎 **Job search** — keyword + TF-IDF ranked search over 27k+ job postings,
  with title boosting, category/source filters, and matched-term display.
  See `src/retrieval/`.
- 🎯 **Recommendations** — rank jobs by TF-IDF cosine similarity to a resume,
  with optional category filtering. See `src/recommendation/`.
- 🧼 **Text preprocessing** — HTML unescaping, tag/URL/email removal,
  lowercasing, whitespace normalization, and a technical tokenizer that keeps
  `C++`, `C#`, `.NET`, `Node.js`, … intact. See
  `src/classification/preprocessing.py`.

---

## Project structure

```
CareerMatch/
├── app.py                      # Streamlit entry point (home page)
├── pages/                      # Streamlit multi-page app
│   ├── 1_Profile.py            #   resume input + classification
│   ├── 2_Job_Search.py         #   job search + filters
│   └── 3_Recommendations.py    #   resume → job recommendations
├── components/                 # reusable Streamlit UI components
│   └── ui.py
├── src/
│   ├── classification/
│   │   ├── preprocessing.py    #   clean_resume + technical_tokenizer
│   │   ├── cv_classifier.py    #   resume-category classifier (CVClassifier)
│   │   └── job_classifier.py   #   job-category classifier (JobClassifier)
│   ├── recommendation/
│   │   ├── similarity.py       #   TF-IDF cosine similarity helpers
│   │   └── recommender.py      #   JobRecommender
│   └── retrieval/
│       ├── search_engine.py    #   JobSearchEngine
│       └── ranking.py          #   ranking utilities
├── scripts/
│   ├── train_cv_classifier.py  # train resume classifier artifact
│   └── train_job_classifier.py # train job classifier artifact
├── models/                     # trained artifacts (.pkl, git-ignored)
├── data/
│   ├── raw/                    # source datasets
│   └── processed/              # cleaned datasets
├── notebooks/                  # exploration, preprocessing, classification,
│                                #   recommendation, retrieval
├── requirements.txt
└── README.md
```

---

## Data

Three datasets under `data/raw/`:

| File | Rows | Description |
|------|------|-------------|
| `Resume.csv` | 2,484 | Resumes with `Resume_str`, `Resume_html`, `Category` (24 categories) |
| `historical_it_job_dataset_v2_privacy_safe_v6_ai_modified_candidate.csv` | 27,665 | IT job postings: `job_title`, `job_description`, `company_name`, `source_job_category`, … |
| `job_resume_fit.csv` | 2,385 | Resume↔job fit pairs with `ai_match_score`, `skill_string_match_score`, `fuzzy_match_score`, … |

Processed output: `data/processed/cleaned_resumes.csv` (cleaned resumes +
`text_length` + `word_count`), produced by `notebooks/05_resume_preprocessing.ipynb`
or `scripts/train_cv_classifier.py` fallback logic.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Train models

```bash
# Resume-category classifier -> models/resume_classifier_pipeline.pkl
python scripts/train_cv_classifier.py

# Job-category classifier -> models/job_classifier_pipeline.pkl
python scripts/train_job_classifier.py
```

### Run the app

```bash
streamlit run app.py
```

Then open http://localhost:8501.

### Explore in notebooks

```bash
jupyter notebook notebooks/
```

- `01_data_exploration.ipynb`, `02_deep_data_exploration.ipynb`,
  `03_category_analysis.ipynb`, `04_fit_dataset_analysis.ipynb` — data overview
- `05_resume_preprocessing.ipynb` — cleaning + processed dataset
- `06_resume_classification.ipynb` — TF-IDF + Naive Bayes / Logistic Regression,
  tuning, artifact export
- `classification.ipynb`, `recommendation.ipynb`, `retrieval.ipynb` — compact
  end-to-end examples using the `src` package

---

## Using the library

```python
from src.classification.cv_classifier import predict_resume
from src.classification.job_classifier import classify_job
from src.recommendation.recommender import recommend_jobs
from src.retrieval.search_engine import search_jobs

predict_resume("senior python developer with django and machine learning")
# {'predicted_category': 'ENGINEERING', 'confidence': 0.10}

classify_job("Senior DevOps Engineer", "AWS Kubernetes CI/CD Terraform")
# {'predicted_category': 'DevOps', 'confidence': 0.99}

recommend_jobs(resume_text, top_k=10)      # ranked list of matching jobs
search_jobs("python machine learning", top_k=20)
```

---

## License

See repository for licensing details.
