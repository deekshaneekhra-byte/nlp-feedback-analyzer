import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# ── page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NLP Product Feedback Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── dark theme CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .stApp { background-color: #0f1117; color: #e0e0e0; }
  section[data-testid="stSidebar"] { background-color: #161b22; }
  .metric-card {
    background: #1c2230; border-radius: 10px; padding: 18px 22px;
    border: 1px solid #2d3748; margin-bottom: 10px;
  }
  .metric-card h4 { margin: 0 0 4px 0; color: #94a3b8; font-size: 0.78rem; letter-spacing: .06em; text-transform: uppercase; }
  .metric-card p  { margin: 0; font-size: 1.9rem; font-weight: 700; color: #f1f5f9; }
  .section-header { color: #7dd3fc; font-size: 1.05rem; font-weight: 600; margin: 24px 0 8px 0; border-bottom: 1px solid #2d3748; padding-bottom: 6px; }
  div[data-testid="stDataFrame"] { border: 1px solid #2d3748; border-radius: 8px; }
  .stSelectbox > div, .stMultiSelect > div { background-color: #1c2230 !important; }
</style>
""", unsafe_allow_html=True)


# ── helpers ────────────────────────────────────────────────────────────────────
PLOTLY_DARK = dict(
    paper_bgcolor="#0f1117",
    plot_bgcolor="#0f1117",
    font_color="#e0e0e0",
    xaxis=dict(gridcolor="#2d3748", zerolinecolor="#2d3748"),
    yaxis=dict(gridcolor="#2d3748", zerolinecolor="#2d3748"),
)
CLUSTER_COLORS = px.colors.qualitative.Bold

def card(label, value):
    return f"""<div class="metric-card"><h4>{label}</h4><p>{value}</p></div>"""


@st.cache_resource(show_spinner="Loading sentence embeddings model…")
def load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data(show_spinner="Computing embeddings…")
def embed_texts(texts: tuple):
    model = load_embedder()
    return model.encode(list(texts), show_progress_bar=False)


@st.cache_data(show_spinner="Clustering…")
def cluster_and_reduce(embeddings_bytes, n_clusters):
    import pickle, umap
    from sklearn.cluster import KMeans
    embeddings = pickle.loads(embeddings_bytes)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = km.fit_predict(embeddings)

    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    coords  = reducer.fit_transform(embeddings)
    return labels, coords


@st.cache_data(show_spinner="Extracting topic labels…")
def label_clusters(texts_tuple, labels_tuple):
    from sklearn.feature_extraction.text import TfidfVectorizer
    texts  = list(texts_tuple)
    labels = list(labels_tuple)
    n_clusters = max(labels) + 1
    cluster_labels = {}
    for cid in range(n_clusters):
        docs = [t for t, l in zip(texts, labels) if l == cid]
        if not docs:
            cluster_labels[cid] = f"Cluster {cid}"
            continue
        tfidf = TfidfVectorizer(max_features=500, stop_words="english", ngram_range=(1, 2))
        try:
            tfidf.fit(docs)
            scores = np.array(tfidf.transform(docs).sum(axis=0)).flatten()
            top    = np.argsort(scores)[::-1][:3]
            terms  = [tfidf.get_feature_names_out()[i] for i in top]
            cluster_labels[cid] = " · ".join(terms)
        except Exception:
            cluster_labels[cid] = f"Cluster {cid}"
    return cluster_labels


@st.cache_data(show_spinner="Running sentiment analysis…")
def compute_sentiment(texts_tuple):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
    results = []
    for t in texts_tuple:
        score = sia.polarity_scores(t)["compound"]
        if score >= 0.05:
            label = "positive"
        elif score <= -0.05:
            label = "negative"
        else:
            label = "neutral"
        results.append((score, label))
    return results


def global_top_keywords(texts, top_n=20):
    from sklearn.feature_extraction.text import TfidfVectorizer
    tfidf   = TfidfVectorizer(max_features=200, stop_words="english")
    matrix  = tfidf.fit_transform(texts)
    scores  = np.array(matrix.sum(axis=0)).flatten()
    indices = np.argsort(scores)[::-1][:top_n]
    words   = tfidf.get_feature_names_out()[indices]
    vals    = scores[indices]
    return words[::-1], vals[::-1]


# ── sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 NLP Feedback Analyzer")
    st.markdown("---")

    upload = st.file_uploader("Upload CSV", type=["csv"])
    load_sample = st.button("📦 Load Sample Data (530 rows)", use_container_width=True)

    st.markdown("---")
    st.markdown("**Clustering**")
    n_clusters = st.slider("Number of clusters", 3, 10, 6)

    st.markdown("**Filters**")
    date_col1, date_col2 = st.columns(2)

    st.markdown("Source")
    source_opts = ["app_store", "support_ticket", "nps_survey"]
    sel_sources = st.multiselect("", source_opts, default=source_opts, label_visibility="collapsed")

    st.markdown("Sentiment")
    sent_opts = ["positive", "negative", "neutral"]
    sel_sents = st.multiselect(" ", sent_opts, default=sent_opts, label_visibility="collapsed")


# ── data loading ───────────────────────────────────────────────────────────────
@st.cache_data
def load_csv(content):
    import io
    return pd.read_csv(io.BytesIO(content))

@st.cache_data
def load_sample_csv():
    return pd.read_csv("sample_data.csv")


raw_df = None
if load_sample:
    raw_df = load_sample_csv()
    st.session_state["df"] = raw_df
elif upload:
    raw_df = load_csv(upload.read())
    st.session_state["df"] = raw_df
elif "df" in st.session_state:
    raw_df = st.session_state["df"]


# ── landing screen ─────────────────────────────────────────────────────────────
if raw_df is None:
    st.markdown("# NLP Product Feedback Analyzer")
    st.markdown("Upload a CSV or load the sample dataset to begin.")
    st.markdown("""
**Expected CSV columns:**
| Column | Description |
|--------|-------------|
| `feedback_id` | Unique ID |
| `text` | Feedback content |
| `date` | ISO date (YYYY-MM-DD) |
| `source` | `app_store` / `support_ticket` / `nps_survey` |
""")
    st.stop()


# ── data validation ────────────────────────────────────────────────────────────
required = {"feedback_id", "text", "date", "source"}
missing  = required - set(raw_df.columns)
if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

raw_df["date"] = pd.to_datetime(raw_df["date"], errors="coerce")
raw_df = raw_df.dropna(subset=["text", "date"]).copy()
raw_df["text"] = raw_df["text"].astype(str).str.strip()


# ── date filter ────────────────────────────────────────────────────────────────
min_date = raw_df["date"].min().date()
max_date = raw_df["date"].max().date()

with st.sidebar:
    date_range = st.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    d_start, d_end = date_range
else:
    d_start, d_end = min_date, max_date


# ── NLP pipeline ───────────────────────────────────────────────────────────────
embeddings  = embed_texts(tuple(raw_df["text"].tolist()))
sent_data   = compute_sentiment(tuple(raw_df["text"].tolist()))

import pickle as _pkl
emb_bytes   = _pkl.dumps(embeddings)
labels_arr, coords = cluster_and_reduce(emb_bytes, n_clusters)
cluster_names = label_clusters(tuple(raw_df["text"].tolist()), tuple(labels_arr.tolist()))

raw_df["cluster_id"]   = labels_arr
raw_df["cluster_name"] = raw_df["cluster_id"].map(cluster_names)
raw_df["umap_x"]       = coords[:, 0]
raw_df["umap_y"]       = coords[:, 1]
raw_df["sentiment_score"] = [s[0] for s in sent_data]
raw_df["sentiment"]       = [s[1] for s in sent_data]


# ── apply filters ──────────────────────────────────────────────────────────────
df = raw_df[
    (raw_df["date"].dt.date >= d_start) &
    (raw_df["date"].dt.date <= d_end) &
    (raw_df["source"].isin(sel_sources if sel_sources else source_opts)) &
    (raw_df["sentiment"].isin(sel_sents if sel_sents else sent_opts))
].copy()

if df.empty:
    st.warning("No data matches the current filters.")
    st.stop()


# ── top metrics ────────────────────────────────────────────────────────────────
st.markdown("# NLP Product Feedback Analyzer")
st.markdown(f"Showing **{len(df):,}** feedback items • {d_start} → {d_end}")

c1, c2, c3, c4, c5 = st.columns(5)
pct_pos = (df["sentiment"] == "positive").mean() * 100
pct_neg = (df["sentiment"] == "negative").mean() * 100
avg_sc  = df["sentiment_score"].mean()
top_src = df["source"].value_counts().idxmax()
n_clust = df["cluster_id"].nunique()

c1.markdown(card("Total Feedback", f"{len(df):,}"), unsafe_allow_html=True)
c2.markdown(card("% Positive",     f"{pct_pos:.1f}%"), unsafe_allow_html=True)
c3.markdown(card("% Negative",     f"{pct_neg:.1f}%"), unsafe_allow_html=True)
c4.markdown(card("Avg Sentiment",  f"{avg_sc:+.3f}"), unsafe_allow_html=True)
c5.markdown(card("Top Source",     top_src.replace("_", " ").title()), unsafe_allow_html=True)


# ── tab layout ─────────────────────────────────────────────────────────────────
tab_clusters, tab_sentiment, tab_insights, tab_raw = st.tabs([
    "🗺 Cluster Map", "📈 Sentiment Trends", "💡 Insights", "📋 Raw Data"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — CLUSTER MAP
# ══════════════════════════════════════════════════════════════════════════════
with tab_clusters:
    st.markdown('<div class="section-header">2D Feedback Cluster Map (UMAP)</div>', unsafe_allow_html=True)

    fig_map = px.scatter(
        df,
        x="umap_x", y="umap_y",
        color="cluster_name",
        hover_data={"text": True, "sentiment": True, "source": True, "umap_x": False, "umap_y": False},
        color_discrete_sequence=CLUSTER_COLORS,
        title="Feedback Clusters — UMAP Projection",
        height=520,
    )
    fig_map.update_traces(marker=dict(size=5, opacity=0.75))
    fig_map.update_layout(**PLOTLY_DARK, legend_title="Cluster", title_x=0.01)
    st.plotly_chart(fig_map, use_container_width=True)

    st.markdown('<div class="section-header">Cluster Composition</div>', unsafe_allow_html=True)
    cluster_counts = (
        df.groupby(["cluster_name", "sentiment"])
        .size().reset_index(name="count")
    )
    fig_bar = px.bar(
        cluster_counts,
        x="cluster_name", y="count", color="sentiment",
        color_discrete_map={"positive": "#22c55e", "negative": "#ef4444", "neutral": "#94a3b8"},
        barmode="stack",
        title="Feedback Count per Cluster (by Sentiment)",
        height=380,
    )
    fig_bar.update_layout(**PLOTLY_DARK, xaxis_title="Cluster", yaxis_title="Count", legend_title="Sentiment")
    fig_bar.update_xaxes(tickangle=-20)
    st.plotly_chart(fig_bar, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SENTIMENT TRENDS
# ══════════════════════════════════════════════════════════════════════════════
with tab_sentiment:
    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.markdown('<div class="section-header">Sentiment Trend Over Time (Weekly)</div>', unsafe_allow_html=True)
        weekly = (
            df.set_index("date")
            .groupby([pd.Grouper(freq="W"), "sentiment"])
            .size().reset_index(name="count")
        )
        weekly.columns = ["week", "sentiment", "count"]
        fig_line = px.line(
            weekly,
            x="week", y="count", color="sentiment",
            color_discrete_map={"positive": "#22c55e", "negative": "#ef4444", "neutral": "#94a3b8"},
            markers=True,
            title="Weekly Feedback Volume by Sentiment",
            height=360,
        )
        fig_line.update_layout(**PLOTLY_DARK, xaxis_title="Week", yaxis_title="Count")
        st.plotly_chart(fig_line, use_container_width=True)

    with col_r:
        st.markdown('<div class="section-header">Sentiment by Source</div>', unsafe_allow_html=True)
        src_sent = (
            df.groupby(["source", "sentiment"])
            .size().reset_index(name="count")
        )
        fig_src = px.bar(
            src_sent,
            x="source", y="count", color="sentiment",
            color_discrete_map={"positive": "#22c55e", "negative": "#ef4444", "neutral": "#94a3b8"},
            barmode="stack",
            title="Sentiment Breakdown by Source",
            height=360,
        )
        fig_src.update_layout(**PLOTLY_DARK, xaxis_title="Source", yaxis_title="Count")
        st.plotly_chart(fig_src, use_container_width=True)

    st.markdown('<div class="section-header">Sentiment Score Distribution</div>', unsafe_allow_html=True)
    fig_hist = px.histogram(
        df,
        x="sentiment_score",
        color="sentiment",
        nbins=40,
        color_discrete_map={"positive": "#22c55e", "negative": "#ef4444", "neutral": "#94a3b8"},
        title="VADER Compound Score Distribution",
        height=300,
        opacity=0.8,
    )
    fig_hist.update_layout(**PLOTLY_DARK, xaxis_title="Compound Score", yaxis_title="Count", bargap=0.05)
    st.plotly_chart(fig_hist, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
with tab_insights:
    # Cluster-level stats
    cluster_stats = (
        df.groupby("cluster_name")
        .agg(
            volume=("feedback_id", "count"),
            avg_sentiment=("sentiment_score", "mean"),
            neg_count=("sentiment", lambda x: (x == "negative").sum()),
        )
        .reset_index()
    )
    cluster_stats["churn_risk"] = (cluster_stats["neg_count"] / cluster_stats["volume"]).round(3)
    cluster_stats = cluster_stats.sort_values("volume", ascending=False)

    # Top 5 complaint clusters
    st.markdown('<div class="section-header">Top 5 Clusters by Volume</div>', unsafe_allow_html=True)
    top5 = cluster_stats.head(5)

    fig_top5 = px.bar(
        top5,
        x="volume", y="cluster_name",
        orientation="h",
        color="avg_sentiment",
        color_continuous_scale=["#ef4444", "#94a3b8", "#22c55e"],
        range_color=[-1, 1],
        title="Top 5 Clusters — Volume & Avg Sentiment",
        height=320,
        text="volume",
    )
    fig_top5.update_traces(textposition="outside")
    fig_top5.update_layout(**PLOTLY_DARK, xaxis_title="Feedback Count", yaxis_title="", coloraxis_colorbar_title="Avg Sentiment")
    st.plotly_chart(fig_top5, use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-header">Churn Risk by Cluster</div>', unsafe_allow_html=True)
        risk_df = cluster_stats.sort_values("churn_risk", ascending=True)
        fig_risk = px.bar(
            risk_df,
            x="churn_risk", y="cluster_name",
            orientation="h",
            color="churn_risk",
            color_continuous_scale=["#22c55e", "#f59e0b", "#ef4444"],
            title="Churn Risk Score (Negative Sentiment Ratio)",
            height=340,
            text=risk_df["churn_risk"].apply(lambda x: f"{x:.0%}"),
        )
        fig_risk.update_traces(textposition="outside")
        fig_risk.update_layout(**PLOTLY_DARK, xaxis_title="Negative Ratio", yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig_risk, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">Avg Sentiment per Cluster</div>', unsafe_allow_html=True)
        sent_cluster = cluster_stats.sort_values("avg_sentiment", ascending=True)
        fig_sc = px.bar(
            sent_cluster,
            x="avg_sentiment", y="cluster_name",
            orientation="h",
            color="avg_sentiment",
            color_continuous_scale=["#ef4444", "#94a3b8", "#22c55e"],
            range_color=[-1, 1],
            title="Average VADER Sentiment per Cluster",
            height=340,
            text=sent_cluster["avg_sentiment"].apply(lambda x: f"{x:+.3f}"),
        )
        fig_sc.update_traces(textposition="outside")
        fig_sc.update_layout(**PLOTLY_DARK, xaxis_title="Avg Compound Score", yaxis_title="", coloraxis_showscale=False)
        st.plotly_chart(fig_sc, use_container_width=True)

    # Word frequency
    st.markdown('<div class="section-header">Top 20 Keywords (All Filtered Feedback)</div>', unsafe_allow_html=True)
    words, freqs = global_top_keywords(df["text"].tolist(), top_n=20)
    fig_kw = px.bar(
        x=freqs, y=words,
        orientation="h",
        title="Top 20 TF-IDF Keywords",
        height=420,
        color=freqs,
        color_continuous_scale=["#1e3a5f", "#3b82f6", "#7dd3fc"],
    )
    fig_kw.update_layout(**PLOTLY_DARK, xaxis_title="TF-IDF Score", yaxis_title="", coloraxis_showscale=False)
    st.plotly_chart(fig_kw, use_container_width=True)

    # Cluster stats table
    st.markdown('<div class="section-header">Cluster Summary Table</div>', unsafe_allow_html=True)
    display_stats = cluster_stats.rename(columns={
        "cluster_name": "Cluster", "volume": "Volume",
        "avg_sentiment": "Avg Sentiment", "neg_count": "Negative Items",
        "churn_risk": "Churn Risk",
    })
    display_stats["Avg Sentiment"] = display_stats["Avg Sentiment"].round(3)
    display_stats["Churn Risk"]    = display_stats["Churn Risk"].apply(lambda x: f"{x:.0%}")
    st.dataframe(display_stats.set_index("Cluster"), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — RAW DATA
# ══════════════════════════════════════════════════════════════════════════════
with tab_raw:
    st.markdown('<div class="section-header">Filtered Feedback Records</div>', unsafe_allow_html=True)
    show_cols = ["feedback_id", "date", "source", "sentiment", "sentiment_score", "cluster_name", "text"]
    st.dataframe(
        df[show_cols].sort_values("date", ascending=False).reset_index(drop=True),
        use_container_width=True,
        height=520,
    )
    csv_bytes = df[show_cols].to_csv(index=False).encode()
    st.download_button("⬇ Download Filtered Data as CSV", csv_bytes, "filtered_feedback.csv", "text/csv")
