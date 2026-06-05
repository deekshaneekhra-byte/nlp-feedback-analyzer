# NLP Product Feedback Analyzer

A Streamlit dashboard that clusters, scores, and visualizes product feedback using NLP — built for product analysts who need fast signal from messy user text.

## Features

| Feature | Detail |
|---------|--------|
| Sentence embeddings | `all-MiniLM-L6-v2` via `sentence-transformers` |
| Clustering | KMeans (3–10 clusters, adjustable) |
| Auto-labeling | TF-IDF top keywords per cluster |
| 2D visualization | UMAP → Plotly interactive scatter |
| Sentiment scoring | VADER compound score → positive / negative / neutral |
| Sentiment trend | Weekly line chart |
| Sentiment by source | Stacked bar chart |
| Churn risk | Per-cluster negative sentiment ratio |
| Keyword chart | Global TF-IDF top-20 horizontal bar |
| Filters | Date range · Source · Sentiment |
| Export | Download filtered data as CSV |

## Setup

```bash
# 1. Clone / download this folder
cd nlp-feedback-analyzer

# 2. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies (first run downloads ~250 MB of models)
pip install -r requirements.txt

# 4. (First run only) download NLTK data used by TextBlob
python3 -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger')"

# 5. Launch
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## CSV format

```
feedback_id,text,date,source
FB0001,"Absolutely love the new dashboard speed!",2025-12-04,app_store
FB0002,"Waited 3 days for support response.",2026-01-15,support_ticket
FB0003,"Would recommend — great value for the price.",2026-03-22,nps_survey
```

**Required columns:** `feedback_id`, `text`, `date` (YYYY-MM-DD), `source`

**Valid source values:** `app_store` · `support_ticket` · `nps_survey`

## Sample data

Click **Load Sample Data** in the sidebar — 530 realistic SaaS product feedback entries spanning 6 months, with a realistic mix of positive / negative / neutral sentiment across all three sources.

To regenerate:
```bash
python3 generate_sample_data.py
```

## Use cases

- Identify which complaint topics have the highest churn risk
- Track sentiment shifts over time after releases or incidents
- Compare feedback quality across acquisition channels (app store vs NPS vs support)
- Quickly digest hundreds of survey responses without reading every entry
- Export filtered subsets for deeper manual review or stakeholder reports

## Performance notes

Embeddings and clustering are cached by Streamlit — filtering and UI changes are instant after the first load. Changing the cluster count re-runs KMeans only (embeddings stay cached). Expect ~30–60 s on first load for model download + embedding 500 rows on CPU.
