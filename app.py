"""Executive-ready Streamlit workbench for social marketing analytics."""

from __future__ import annotations

import csv
import html
import json
import io
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

import database
from data_mining import (
    cluster_campaigns,
    detect_anomalies,
    extract_keywords,
    mine_sentiment_keywords,
)
from model import (
    engineer_features,
    normalize_campaign_data,
    predict_conversion,
    predict_sentiment,
    suggest_column_mapping,
    train_conversion_model,
    train_sentiment_model,
)
from universal_engine import analyze_dataset, local_answer, summarize_for_copilot

st.set_page_config(
    page_title="Marketing Intelligence Workbench",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#1E3A8A"
PALETTE = ["#2563EB", "#0D9488", "#F59E0B", "#7C3AED", "#EC4899", "#10B981"]
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = PALETTE
DATA_PATH = Path(__file__).with_name("social_media_marketing_data.csv")
CURRENCIES = {
    "USD ($)": (1.0, "$"),
    "INR (₹)": (83.5, "₹"),
    "EUR (€)": (0.92, "€"),
    "GBP (£)": (0.79, "£"),
    "AED (د.إ)": (3.6725, "د.إ "),
    "SGD (S$)": (1.35, "S$"),
    "JPY (¥)": (150.0, "¥"),
}
MONETARY_COLUMNS = ["Ad_Spend", "Revenue", "CPC", "CPA/CAC"]

sid_was_in_url = "sid" in st.query_params
if not st.session_state.get("sid"):
    sid_in_url = str(st.query_params.get("sid", "")).strip() if sid_was_in_url else ""
    st.session_state["sid"] = sid_in_url or uuid.uuid4().hex[:12]
sid = str(st.session_state["sid"])
if sid_was_in_url:
    st.query_params["sid"] = sid

try:
    database.initialize_database(session_id=sid)
    available_workspaces = database.list_workspaces(session_id=sid)
except Exception as error:
    st.error(f"Could not initialize workspace storage: {error}")
    st.stop()

default_workspace = next(
    workspace
    for workspace in available_workspaces
    if workspace["name"] == database.DEFAULT_WORKSPACE_NAME
)
workspace_key = f"active_workspace_id_{sid}"
pending_workspace_id = st.session_state.pop(f"_pending_workspace_id_{sid}", None)
if pending_workspace_id is not None:
    st.session_state[workspace_key] = int(pending_workspace_id)
if workspace_key not in st.session_state:
    try:
        requested_workspace_id = int(
            st.query_params.get(
                "workspace",
                database.get_preference(
                    "active_workspace_id",
                    str(default_workspace["id"]),
                    session_id=sid,
                ),
            )
        )
    except (TypeError, ValueError):
        requested_workspace_id = int(default_workspace["id"])
    valid_workspace_ids = {int(item["id"]) for item in available_workspaces}
    st.session_state[workspace_key] = (
        requested_workspace_id
        if requested_workspace_id in valid_workspace_ids
        else int(default_workspace["id"])
    )
workspace_id = int(st.session_state[workspace_key])
active_workspace = database.get_workspace(workspace_id, session_id=sid)
if active_workspace is None:
    workspace_id = int(default_workspace["id"])
    st.session_state[workspace_key] = workspace_id
    active_workspace = database.get_workspace(workspace_id, session_id=sid)
database.set_preference("active_workspace_id", str(workspace_id), session_id=sid)

st.markdown(
    """
    <style>
    :root {
      --ink: #0F172A;
      --muted: #334155;
      --line: #E2E8F0;
      --surface: #F8FAFC;
    }
    .stApp { background: #F8FAFC; color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(255,255,255,.92); }
    [data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] { color: var(--ink); }
    [data-baseweb="tag"] {
      background: #1E293B !important; color: #FFFFFF !important;
      border: 1px solid #334155 !important; border-radius: 6px !important;
    }
    [data-baseweb="tag"] *,
    [data-baseweb="tag"] span { color: #FFFFFF !important; }
    [data-testid="stMultiSelect"] [data-baseweb="tag"] {
      background: #F1F5F9 !important; color: #0F172A !important;
      border: 1px solid #CBD5E1 !important;
    }
    [data-testid="stMultiSelect"] [data-baseweb="tag"] * {
      color: #0F172A !important;
    }
    [data-testid="stMarkdownContainer"] h1,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3 { color: var(--ink); letter-spacing: -.025em; }
    [data-testid="stMarkdownContainer"] h1 { font-size: clamp(1.75rem, 3.2vw, 2.75rem); line-height: 1.12; }
    [data-testid="stCaptionContainer"], .stCaption {
      color: #334155; font-size: 1rem;
    }
    [data-testid="stMetric"] {
      border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px;
      background: #FFFFFF; min-height: 100%;
    }
    [data-testid="stMetricLabel"] {
      color: #0F172A !important; font-size: 14px !important;
      white-space: normal; min-height: 2.4em;
    }
    [data-testid="stMetricValue"] {
      color: var(--ink); font-size: 1.8rem; font-weight: 700;
      overflow-wrap: anywhere;
    }
    [data-testid="stMetricDelta"] { color: var(--muted) !important; }
    [data-testid="stAlert"] {
      background: var(--surface); border: 1px solid var(--line); color: var(--ink);
    }
    [data-baseweb="tab"] { font-size: 1rem; font-weight: 600; }
    [data-testid="stTabPanel"] {
      border: 1px solid var(--line); border-radius: 12px; padding: 20px;
      margin-top: 12px; background: #FFFFFF;
    }
    [data-testid="stHorizontalBlock"] { gap: 16px; }
    [data-testid="column"]:has([data-testid="stPlotlyChart"]),
    [data-testid="column"]:has([data-testid="stDataFrame"]) {
      border: 1px solid var(--line); border-radius: 10px; padding: 12px;
      background: #FFFFFF;
    }
    [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
      border: 1px solid var(--line); border-radius: 9px; overflow: hidden;
    }
    [data-testid="stExpander"] { border-color: var(--line); border-radius: 9px; }
    h1 { overflow-wrap: anywhere; }
    .workspace-ribbon {
      display: flex; align-items: center; gap: 12px; margin: 0 0 18px;
      padding: 11px 15px; border: 1px solid var(--line); border-left: 4px solid #1E3A8A;
      border-radius: 8px; background: #FFFFFF; color: var(--ink);
    }
    .workspace-ribbon span {
      color: #64748B; font-size: .75rem; font-weight: 700; letter-spacing: .08em;
    }
    .workbench-footer {
      display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px 18px;
      margin-top: 28px; padding: 16px 18px; border: 1px solid var(--line);
      border-top: 3px solid #1E3A8A; border-radius: 9px; background: #FFFFFF;
      color: #334155; font-size: .9rem;
    }
    .workbench-footer strong { color: #0F172A; }
    html, body, [data-testid="stAppViewContainer"] { overflow-x: visible; }
    @media (max-width: 760px) {
      [data-testid="stTabPanel"] { padding: 12px 8px; }
      [data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 10px; }
      [data-testid="column"] { flex: 1 1 100% !important; min-width: 100% !important; }
      [data-testid="stMetric"] { padding: 11px 12px; }
      [data-testid="stPlotlyChart"] { overflow-x: auto; }
      [data-testid="stMarkdownContainer"] { overflow-wrap: anywhere; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_generated_data(path: str, modified: float) -> pd.DataFrame:
    return pd.read_csv(path)


def _table_to_frame(rows: list[list[str]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    headers = [str(value).strip() or f"Column_{index + 1}" for index, value in enumerate(rows[0])]
    unique_headers = []
    seen = {}
    for header in headers:
        count = seen.get(header, 0) + 1
        seen[header] = count
        unique_headers.append(header if count == 1 else f"{header}_{count}")
    body = [
        row[: len(unique_headers)] + [""] * max(0, len(unique_headers) - len(row))
        for row in rows[1:]
    ]
    return pd.DataFrame(body, columns=unique_headers)


def read_uploaded_dataset(payload: bytes, filename: str) -> pd.DataFrame:
    """Read tabular data or extract text/table content from supported formats."""
    extension = Path(filename).suffix.casefold()
    if extension == ".csv":
        try:
            return pd.read_csv(io.BytesIO(payload), encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(io.BytesIO(payload), encoding="utf-16")
    if extension in {".xlsx", ".xls"}:
        return pd.read_excel(io.BytesIO(payload))
    if extension == ".txt":
        text = payload.decode("utf-8-sig", errors="replace")
        sample = text[:8192]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters="\t,;|")
            parsed = pd.read_csv(io.StringIO(text), sep=dialect.delimiter)
            mapping = suggest_column_mapping(parsed)
            recognized = sum(value is not None for value in mapping.values())
            if parsed.shape[1] > 1 and recognized >= 2:
                return parsed
        except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError):
            pass
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            raise ValueError("The text file contains no readable content.")
        return pd.DataFrame({"Customer_Comment": lines})
    if extension == ".docx":
        from docx import Document

        document = Document(io.BytesIO(payload))
        table_frames = []
        for table in document.tables:
            rows = [
                [cell.text.strip() for cell in row.cells]
                for row in table.rows
            ]
            table_frame = _table_to_frame(rows)
            if not table_frame.empty:
                table_frames.append(table_frame)
        if table_frames:
            return pd.concat(table_frames, ignore_index=True, sort=False)
        paragraphs = [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]
        if not paragraphs:
            raise ValueError("The Word document contains no text or tables.")
        return pd.DataFrame({"Customer_Comment": paragraphs})
    if extension == ".pptx":
        from pptx import Presentation

        presentation = Presentation(io.BytesIO(payload))
        table_frames = []
        slide_text = []
        for slide_number, slide in enumerate(presentation.slides, start=1):
            slide_lines = []
            for shape in slide.shapes:
                if getattr(shape, "has_table", False):
                    rows = [
                        [cell.text.strip() for cell in row.cells]
                        for row in shape.table.rows
                    ]
                    table_frame = _table_to_frame(rows)
                    if not table_frame.empty:
                        table_frames.append(table_frame)
                elif getattr(shape, "has_text_frame", False):
                    value = shape.text.strip()
                    if value:
                        slide_lines.append(value)
            if slide_lines:
                slide_text.append(f"Slide {slide_number}: " + " | ".join(slide_lines))
        if table_frames:
            return pd.concat(table_frames, ignore_index=True, sort=False)
        if not slide_text:
            raise ValueError("The PowerPoint file contains no readable text or tables.")
        return pd.DataFrame({"Customer_Comment": slide_text})
    raise ValueError(f"Unsupported file format: {extension or 'unknown'}")


def money(value: float, symbol: str = "$", exchange_rate: float = 1.0) -> str:
    return (
        "N/A"
        if not np.isfinite(value)
        else f"{symbol}{value * exchange_rate:,.2f}"
    )


def convert_money_columns(
    frame: pd.DataFrame, exchange_rate: float
) -> pd.DataFrame:
    """Convert monetary presentation columns without changing analysis inputs."""
    converted = frame.copy()
    for column in MONETARY_COLUMNS:
        if column in converted.columns:
            converted[column] = converted[column] * exchange_rate
    return converted


def display_money(value: float | None, symbol: str) -> str:
    return "N/A" if value is None or not np.isfinite(value) else f"{symbol}{value:,.2f}"


def label_currency_columns(frame: pd.DataFrame, currency_label: str) -> pd.DataFrame:
    short_code = currency_label.split(" ")[0]
    return frame.rename(
        columns={
            column: f"{column} ({short_code})"
            for column in MONETARY_COLUMNS
            if column in frame.columns
        }
    )


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def summarize(frame: pd.DataFrame) -> dict[str, float]:
    spend = frame["Ad_Spend"].sum()
    revenue = frame["Revenue"].sum()
    conversions = frame["Conversions"].sum()
    return {
        "impressions": float(frame["Impressions"].sum()),
        "ad_spend": float(spend),
        "revenue": float(revenue),
        "ctr": safe_ratio(frame["Clicks"].sum(), frame["Impressions"].sum()) * 100,
        "conversions": float(conversions),
        "cac": safe_ratio(spend, conversions) if conversions else float("nan"),
        "roas": safe_ratio(revenue, spend),
        "roi": safe_ratio(revenue - spend, spend) * 100,
    }


def percent_delta(current: float, previous: float) -> str | None:
    if not np.isfinite(current) or not np.isfinite(previous) or previous == 0:
        return None
    return f"{(current - previous) / abs(previous) * 100:+.1f}% vs prior period"


def apply_dimensions(
    frame: pd.DataFrame,
    platforms: list[str],
    campaign_types: list[str],
    audiences: list[str],
    regions: list[str],
) -> pd.DataFrame:
    mask = (
        frame["Platform"].isin(platforms)
        & frame["Campaign_Type"].isin(campaign_types)
        & frame["Target_Audience"].isin(audiences)
        & frame["Region"].isin(regions)
    )
    return frame.loc[mask].copy()


def render_universal_dashboard(
    result: dict,
    currency_label: str,
    currency_symbol: str,
    exchange_rate: float,
    active_workspace_name: str,
    sid: str,
) -> None:
    """Render a domain-neutral dashboard for non-marketing tabular/text files."""
    data = result["data"]
    roles = result["roles"]
    metrics = result["metrics"]
    st.title("AI & UNSUPERVISED ANALYTICS WORKBENCH")
    st.caption(
        f"{result['domain']} · Automatically profiled {len(data):,} records "
        f"across {len(result['source'].columns):,} source fields."
    )
    st.markdown(
        f"<div class='workspace-ribbon'><span>ACTIVE PROJECT</span><strong>{html.escape(active_workspace_name)}</strong></div>",
        unsafe_allow_html=True,
    )
    tabs = st.tabs(
        [
            "Universal Overview",
            "Patterns & Clusters",
            "Text Intelligence",
            "Data Explorer",
            "AI Analyst Co-Pilot",
            "About & Credits",
        ]
    )
    with tabs[0]:
        st.subheader("Automatically profiled metrics")
        if metrics:
            metric_columns = st.columns(min(6, len(metrics)))
            for column, (name, stats) in zip(metric_columns, list(metrics.items())[:6]):
                unit = (
                    f"{currency_symbol}{stats['sum'] * exchange_rate:,.2f}"
                    if any(token in name.casefold() for token in ("salary", "revenue", "spend", "cost", "price", "amount", "sales"))
                    else f"{stats['sum']:,.2f}"
                )
                column.metric(name, unit, f"Mean {stats['mean']:,.2f}")
            selected_metric = st.selectbox(
                "Metric for breakdowns",
                list(metrics),
                key=f"universal_metric_{sid}_{active_workspace_name}",
            )
            st.caption(
                f"Mean {metrics[selected_metric]['mean']:,.2f} · "
                f"Median {metrics[selected_metric]['median']:,.2f} · "
                f"Std dev {metrics[selected_metric]['std']:,.2f}"
                + (
                    f" · First-to-last change {metrics[selected_metric]['growth_pct']:+.1f}%"
                    if metrics[selected_metric]["growth_pct"] is not None
                    else ""
                )
            )
        else:
            st.info("No numeric measures were detected; this file is analyzed as a text or categorical corpus.")

        chart_columns = st.columns(2)
        if roles["categorical"] and roles["numeric"]:
            dimension, metric = roles["categorical"][0], roles["numeric"][0]
            grouped = (
                data.groupby(dimension, dropna=False)[metric]
                .agg(["mean", "sum", "count"])
                .nlargest(12, "sum")
                .reset_index()
            )
            with chart_columns[0]:
                st.subheader(f"{metric} by {dimension}")
                chart = px.bar(
                    grouped,
                    x=dimension,
                    y="sum",
                    color=dimension,
                    color_discrete_sequence=PALETTE,
                    labels={"sum": f"Sum of {metric}"},
                )
                chart.update_layout(template="plotly_white", showlegend=False)
                st.plotly_chart(chart, width="stretch")
        if roles["date"] and roles["numeric"]:
            date_column, metric = roles["date"][0], roles["numeric"][0]
            trend = (
                data.dropna(subset=[date_column])
                .set_index(date_column)[metric]
                .resample("W")
                .agg(["sum", "mean"])
                .reset_index()
            )
            with chart_columns[1]:
                st.subheader(f"{metric} over time")
                chart = px.line(
                    trend,
                    x=date_column,
                    y="sum",
                    markers=True,
                    color_discrete_sequence=PALETTE,
                )
                chart.update_layout(template="plotly_white", yaxis_title=f"Sum of {metric}")
                st.plotly_chart(chart, width="stretch")
        elif not roles["categorical"] and roles["numeric"]:
            with chart_columns[0]:
                st.subheader("Numeric metric distribution")
                chart = px.histogram(
                    data,
                    x=roles["numeric"][0],
                    color="Cluster_Label" if data["Cluster_Label"].nunique() > 1 else None,
                    color_discrete_sequence=PALETTE,
                )
                chart.update_layout(template="plotly_white")
                st.plotly_chart(chart, width="stretch")

    with tabs[1]:
        st.subheader("Unsupervised segments")
        score = result["silhouette"]
        st.metric("Silhouette score", f"{score:.3f}" if score is not None else "N/A")
        if not result["profiles"].empty:
            left, right = st.columns([1.2, 1])
            with left:
                scatter = px.scatter(
                    data,
                    x="Projection 1",
                    y="Projection 2",
                    color="Cluster_Label",
                    hover_data=roles["numeric"][:4],
                    color_discrete_sequence=PALETTE,
                )
                scatter.update_layout(template="plotly_white", title="Scaled PCA projection")
                st.plotly_chart(scatter, width="stretch")
            with right:
                st.dataframe(result["profiles"], width="stretch", hide_index=True)
            for description in result["cluster_descriptions"]:
                st.markdown(f"- {description}")
        else:
            st.info("At least three records and two distinct numeric observations are needed for clustering.")
        st.subheader("Potential anomalies")
        if result["anomalies"].empty:
            st.success("No records were flagged by the automatic anomaly checks.")
        else:
            anomaly_columns = [
                column for column in
                [*roles["categorical"][:2], *roles["numeric"][:5], "Cluster_Label", "Anomaly_Score"]
                if column in result["anomalies"]
            ]
            st.dataframe(
                result["anomalies"][anomaly_columns],
                width="stretch",
                hide_index=True,
            )

    with tabs[2]:
        st.subheader("Text themes & sentiment signals")
        if roles["text"]:
            st.caption("Sentiment is estimated from a transparent positive/negative vocabulary; it is not a trained or context-aware judgment.")
            themes, sentiment = st.columns(2)
            with themes:
                keywords = result["text"]["keywords"]
                if keywords.empty:
                    st.info("No recurring terms could be extracted.")
                else:
                    chart = px.bar(
                        keywords.sort_values("Score"),
                        x="Score",
                        y="Keyword",
                        orientation="h",
                        color="Keyword",
                        color_discrete_sequence=PALETTE,
                    )
                    chart.update_layout(template="plotly_white", showlegend=False)
                    st.plotly_chart(chart, width="stretch")
            with sentiment:
                chart = px.pie(
                    result["text"]["sentiment"],
                    names="Sentiment",
                    values="Count",
                    color_discrete_sequence=PALETTE,
                    hole=0.45,
                )
                chart.update_layout(template="plotly_white")
                st.plotly_chart(chart, width="stretch")
        else:
            st.info("No free-text feedback columns were detected.")

    with tabs[3]:
        st.subheader("Enriched dataset")
        st.caption(
            "Includes inferred cluster labels, anomaly indicators, and scaled projection coordinates."
        )
        st.download_button(
            "Export analyzed data",
            data=data.to_csv(index=False).encode("utf-8"),
            file_name="universal_analysis_export.csv",
            mime="text/csv",
            key=f"universal_export_{sid}",
        )
        st.dataframe(data, width="stretch", hide_index=True)
        st.subheader("Descriptive statistics")
        st.dataframe(
            data.describe(include="all").T.astype("string"),
            width="stretch",
        )

    with tabs[4]:
        st.subheader("AI Analyst Co-Pilot")
        st.caption("Local answers are grounded in the currently active dataset; no data leaves this session.")
        quick_prompt = st.selectbox(
            "Example prompts",
            [
                "Summarize the key patterns",
                "Explain the clusters",
                "What anomalies should I review?",
                "Summarize text themes and feedback",
            ],
            key=f"universal_quick_prompt_{sid}",
        )
        prompt = st.chat_input(
            "Ask about the detected metrics, segments, anomalies, or text…",
            key=f"universal_chat_{sid}",
        )
        if st.button("Analyze selected prompt", key=f"universal_analyze_{sid}"):
            prompt = prompt or quick_prompt
        if prompt:
            st.markdown(local_answer(prompt, summarize_for_copilot(result)))

    with tabs[5]:
        st.header("About & Credits")
        st.markdown("### Developed By Ajhar")
        st.write(
            "A domain-agnostic analytics workbench for quickly profiling workforce, "
            "customer, sales, finance, marketing, and document datasets."
        )
        st.markdown(
            "**Methods:** automatic KPI profiling · scaled K-Means · Isolation Forest "
            "and Z-score anomaly review · TF-IDF text themes.\n\n"
            "**Technology:** Python · Streamlit · Pandas · Scikit-learn · Plotly · SQLite"
        )
    st.markdown(
        "<footer class='workbench-footer'><strong>AI & UNSUPERVISED ANALYTICS WORKBENCH</strong><span>Developed By Ajhar</span><span>Python · Streamlit · Scikit-learn · Plotly · SQLite</span></footer>",
        unsafe_allow_html=True,
    )


def build_copilot_summary(
    frame: pd.DataFrame,
    z_threshold: float,
    currency_label: str,
    currency_symbol: str,
    exchange_rate: float,
) -> dict:
    """Build a compact, aggregate-only context from the active filtered view."""
    kpis = summarize(frame)
    spend = frame["Ad_Spend"].sum()
    revenue = frame["Revenue"].sum()
    platform = frame.groupby("Platform").agg(
        spend=("Ad_Spend", "sum"),
        revenue=("Revenue", "sum"),
        conversions=("Conversions", "sum"),
    )
    platform["roi_pct"] = np.where(
        platform["spend"] > 0,
        (platform["revenue"] - platform["spend"]) / platform["spend"] * 100,
        0,
    )
    platform["cac"] = np.divide(
        platform["spend"],
        platform["conversions"],
        out=np.full(len(platform), np.nan),
        where=platform["conversions"].to_numpy() > 0,
    )
    audience = frame.groupby("Target_Audience").agg(
        spend=("Ad_Spend", "sum"),
        revenue=("Revenue", "sum"),
        conversions=("Conversions", "sum"),
    )
    audience["roi_pct"] = np.where(
        audience["spend"] > 0,
        (audience["revenue"] - audience["spend"]) / audience["spend"] * 100,
        0,
    )
    clustered, profiles, silhouette = cluster_campaigns(frame, n_clusters=4)
    _, anomalies = detect_anomalies(clustered, z_threshold=z_threshold)
    sentiment_labels = set(frame["Actual_Sentiment"].dropna().astype(str).str.casefold())
    labeled_feedback = bool(sentiment_labels.intersection({"positive", "negative"}))
    feedback_themes = {}
    if "Customer_Comment" in frame:
        if labeled_feedback:
            for label in ["Positive", "Negative"]:
                terms = extract_keywords(
                    frame.loc[
                        frame["Actual_Sentiment"].astype(str).str.casefold().eq(label.casefold()),
                        "Customer_Comment",
                    ],
                    top_n=8,
                )
                feedback_themes[label.casefold()] = [
                    {"keyword": str(row["Keyword"]), "score": float(row["Score"])}
                    for _, row in terms.iterrows()
                ]
        else:
            terms = extract_keywords(frame["Customer_Comment"], top_n=10)
            feedback_themes["unlabeled_document_themes"] = [
                {"keyword": str(row["Keyword"]), "score": float(row["Score"])}
                for _, row in terms.iterrows()
            ]

    def monetary(value: float) -> float | None:
        return (
            float(value * exchange_rate)
            if np.isfinite(value)
            else None
        )

    def metric_record(index: str, values: pd.Series) -> dict:
        return {
            "segment": str(index),
            "spend": monetary(values["spend"]),
            "revenue": monetary(values["revenue"]),
            "conversions": int(values["conversions"]),
            "roi_pct": float(values["roi_pct"]),
            **(
                {"cac": monetary(values["cac"])}
                if "cac" in values.index
                else {}
            ),
        }

    platform_rows = [
        metric_record(str(name), values)
        for name, values in platform.iterrows()
    ]
    audience_rows = [
        metric_record(str(name), values)
        for name, values in audience.iterrows()
    ]
    cluster_rows = []
    for _, row in profiles.iterrows():
        cluster_rows.append(
            {
                "cluster": str(row["Cluster_Label"]),
                "campaigns": int(row["Campaigns"]),
                "average_spend": monetary(row["Average_Spend"]),
                "average_revenue": monetary(row["Average_Revenue"]),
                "average_cac": monetary(row["Average_CAC"]),
                "average_ctr_pct": float(row["Average_CTR"]),
                "average_roi_pct": float(row["Average_ROI"]),
                "dominant_platform": str(row["Dominant_Platform"]),
            }
        )
    anomaly_rows = []
    for _, row in anomalies.head(10).iterrows():
        anomaly_rows.append(
            {
                "campaign_id": str(row["Campaign_ID"]),
                "platform": str(row["Platform"]),
                "campaign_type": str(row["Campaign_Type"]),
                "anomaly_type": str(row["Anomaly_Type"]),
                "spend": monetary(row["Ad_Spend"]),
                "cac": monetary(row["CPA/CAC"]),
                "roas": float(row["ROAS"]),
                "roi_pct": float(row["ROI (%)"]),
            }
        )
    return {
        "active_filter_summary": {
            "campaign_rows": int(len(frame)),
            "date_from": str(frame["Date"].min().date()),
            "date_to": str(frame["Date"].max().date()),
            "currency": currency_label,
            "currency_note": "Amounts are converted from USD using the app's fixed illustrative exchange rate.",
        },
        "kpis": {
            "total_impressions": int(kpis["impressions"]),
            "aggregate_ctr_pct": float(kpis["ctr"]),
            "total_conversions": int(kpis["conversions"]),
            "customer_acquisition_cost": monetary(kpis["cac"]),
            "ad_spend": monetary(spend),
            "revenue": monetary(revenue),
            "roas": float(kpis["roas"]),
            "roi_pct": float(kpis["roi"]),
        },
        "platform_breakdown": platform_rows,
        "audience_breakdown": audience_rows,
        "top_anomalies": anomaly_rows,
        "anomaly_count": int(len(anomalies)),
        "cluster_averages": cluster_rows,
        "cluster_silhouette_score": silhouette,
        "feedback_themes": feedback_themes,
    }


def local_copilot_response(prompt: str, summary: dict) -> str:
    """Answer common executive questions with deterministic filtered-data analysis."""
    platforms = summary["platform_breakdown"]
    audiences = summary["audience_breakdown"]
    clusters = summary["cluster_averages"]
    anomalies = summary["top_anomalies"]
    kpis = summary["kpis"]
    symbol = CURRENCIES[summary["active_filter_summary"]["currency"]][1]
    query = prompt.casefold()
    lines = [
        f"**Filtered view:** {summary['active_filter_summary']['campaign_rows']:,} campaigns, "
        f"{summary['active_filter_summary']['date_from']} to {summary['active_filter_summary']['date_to']}.",
        f"**Overall:** spend {display_money(kpis['ad_spend'], symbol)}, "
        f"revenue {display_money(kpis['revenue'], symbol)}, "
        f"ROAS {kpis['roas']:.2f}x, ROI {kpis['roi_pct']:.1f}%, "
        f"CAC {display_money(kpis['customer_acquisition_cost'], symbol)}.",
    ]
    if platforms:
        best = max(platforms, key=lambda row: row["roi_pct"])
        worst_cac = max(
            (row for row in platforms if row["cac"] is not None),
            key=lambda row: row["cac"],
            default=None,
        )
        weakest = min(platforms, key=lambda row: row["roi_pct"])
        lines.append(
            f"**Channel drivers:** {best['segment']} has the strongest aggregate ROI "
            f"({best['roi_pct']:.1f}%). {weakest['segment']} is lowest at "
            f"{weakest['roi_pct']:.1f}% ROI."
        )
        if worst_cac:
            lines.append(
                f"**CAC watch:** {worst_cac['segment']} has the highest platform CAC "
                f"({display_money(worst_cac['cac'], symbol)}). "
                "Review audience mix, bid strategy, and conversion quality before reallocating."
            )
        if "budget" in query or "leak" in query or "cac" in query:
            lines.append(
                f"Platform spend is led by {max(platforms, key=lambda row: row['spend'])['segment']}. "
                "Prioritize a controlled test budget shift and compare incremental conversions rather than relying on historical ROAS alone."
            )
    if audiences:
        best_audience = max(audiences, key=lambda row: row["revenue"])
        lines.append(
            f"**Audience performance:** {best_audience['segment']} contributes the most "
            f"revenue ({display_money(best_audience['revenue'], symbol)}); "
            f"its aggregate ROI is {best_audience['roi_pct']:.1f}%."
        )
        if "audience" in query or "compare" in query:
            ranked_audiences = sorted(
                audiences, key=lambda row: row["revenue"], reverse=True
            )
            lines.append(
                "**Audience comparison:** "
                + "; ".join(
                    f"{row['segment']}: {display_money(row['revenue'], symbol)} revenue, "
                    f"{row['roi_pct']:.1f}% ROI"
                    for row in ranked_audiences
                )
                + "."
            )
    if clusters and ("cluster" in query or "segment" in query or "driver" in query):
        strong_cluster = max(clusters, key=lambda row: row["average_roi_pct"])
        lines.append(
            f"**Mined segment:** {strong_cluster['cluster']} averages "
            f"{strong_cluster['average_roi_pct']:.1f}% ROI and "
            f"{strong_cluster['average_ctr_pct']:.2f}% CTR across "
            f"{strong_cluster['campaigns']} campaigns."
        )
    feedback_themes = summary.get("feedback_themes", {})
    if "unlabeled_document_themes" in feedback_themes:
        terms = feedback_themes["unlabeled_document_themes"]
        if terms:
            lines.append(
                "**Document text themes (unlabeled):** "
                + ", ".join(term["keyword"] for term in terms[:8])
                + ". These are recurring terms, not sentiment classifications."
            )
    elif feedback_themes and (
        "feedback" in query or "comment" in query or "sentiment" in query
    ):
        positive = [
            term["keyword"] for term in feedback_themes.get("positive", [])[:5]
        ]
        negative = [
            term["keyword"] for term in feedback_themes.get("negative", [])[:5]
        ]
        lines.append(
            f"**Feedback themes:** positive value drivers: {', '.join(positive) or 'not available'}; "
            f"negative pain points: {', '.join(negative) or 'not available'}."
        )
    if anomalies:
        lines.append(
            f"**Anomaly review:** {summary['anomaly_count']} high-priority flagged campaigns were detected; "
            f"up to {len(anomalies)} are summarized "
            "below. Treat flags as investigation leads, not automatic evidence of poor performance."
        )
        for row in anomalies[:3]:
            lines.append(
                f"- {row['campaign_id']} ({row['platform']}): {row['anomaly_type']}; "
                f"CAC {display_money(row['cac'], symbol)}, "
                f"ROAS {row['roas']:.2f}x."
            )
    if "board" in query or "executive" in query or "summary" in query:
        lines.append(
            "**Board takeaway:** protect efficient channels while validating scale with "
            "incrementality tests; investigate high-CAC anomalies and monitor conversion quality."
        )
    lines.append(
        "_Demo Mode: these recommendations are generated locally from the currently "
        "filtered data. Add a Gemini API key in the sidebar for conversational LLM reasoning._"
    )
    return "\n\n".join(lines)


def ask_gemini(
    api_key: str, prompt: str, summary: dict, history: list[dict[str, str]]
) -> str:
    """Request a grounded answer using only aggregate metrics and recent chat turns."""
    from google import genai

    client = genai.Client(api_key=api_key)
    conversation = "\n".join(
        f"{message['role'].upper()}: {message['content']}"
        for message in history[-6:]
    )
    contents = (
        "You are an executive marketing analytics co-pilot. Answer only from the "
        "provided filtered-data summary and conversation. Do not invent missing "
        "facts. Distinguish observed metrics from hypotheses, mention material "
        "limitations, and give concise actionable recommendations. Monetary "
        "amounts in the summary are already converted to its selected currency.\n\n"
        f"FILTERED DATA SUMMARY JSON:\n{json.dumps(summary, ensure_ascii=False, allow_nan=False)}\n\n"
        f"RECENT CONVERSATION:\n{conversation or '(none)'}\n\n"
        f"ANALYST QUESTION:\n{prompt}"
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
    )
    if not response.text or not response.text.strip():
        raise ValueError("Gemini returned an empty response.")
    return response.text.strip()


def render_text_mining(frame: pd.DataFrame, has_sentiment_labels: bool) -> None:
    if has_sentiment_labels:
        st.subheader("Customer voice: value drivers and pain points")
        positive_terms, negative_terms = mine_sentiment_keywords(frame)
    else:
        st.subheader("Document text themes")
        positive_terms = extract_keywords(frame["Customer_Comment"], top_n=12)
        negative_terms = pd.DataFrame(columns=["Keyword", "Score"])
    col_a, col_b = st.columns(2)
    for column, title, terms in [
        (col_a, "Positive value drivers", positive_terms),
        (col_b, "Negative pain points", negative_terms),
    ]:
        with column:
            display_title = (
                "All-text themes (not sentiment-labeled)"
                if not has_sentiment_labels and title == "Positive value drivers"
                else title
            )
            st.markdown(f"**{display_title}**")
            if terms.empty:
                st.info(
                    "No comments with usable sentiment labels are available."
                    if has_sentiment_labels
                    else "No extractable text themes are available."
                )
                continue
            chart = px.bar(
                terms,
                x="Score",
                y="Keyword",
                orientation="h",
                color="Keyword",
                color_discrete_sequence=PALETTE,
            )
            chart.update_layout(
                template="plotly_white",
                yaxis_title="",
                xaxis_title="Mean TF-IDF",
                showlegend=False,
            )
            st.plotly_chart(chart, width="stretch")


def render_sentiment_analyzer(sentiment_model, workspace_id: int) -> None:
    st.subheader("Live NLP sentiment analyzer")
    presets = st.columns(3)
    samples = [
        "Love the easy setup and helpful support",
        "The product arrived and works as described",
        "Confusing setup and slow support",
    ]
    for index, (column, sample) in enumerate(zip(presets, samples)):
        if column.button(
            ["Positive sample", "Neutral sample", "Negative sample"][index],
            key=f"sentiment_preset_{workspace_id}_{index}",
        ):
            st.session_state[f"sentiment_text_{workspace_id}"] = sample
    text = st.text_area(
        "Enter a customer comment",
        key=f"sentiment_text_{workspace_id}",
        value=st.session_state.get(f"sentiment_text_{workspace_id}", ""),
        height=110,
    )
    if st.button("Analyze sentiment", type="primary", key=f"analyze_sentiment_{workspace_id}"):
        if not text.strip():
            st.warning("Enter a comment or choose a sample preset.")
        else:
            if sentiment_model is None:
                prediction, confidence, keywords = lexical_sentiment(text)
                st.caption(
                    "Unlabeled document mode uses a transparent local keyword heuristic; "
                    "confidence is indicative, not a trained-model probability."
                )
            else:
                prediction, confidence, keywords = predict_sentiment(sentiment_model, text)
            st.metric("Predicted sentiment", prediction, f"{confidence:.1%} confidence")
            st.caption(
                "Influential matched words: "
                + (", ".join(keywords) if keywords else "No known training terms matched.")
            )


def lexical_sentiment(text: str) -> tuple[str, float, list[str]]:
    """Provide a transparent fallback for unlabeled documents."""
    positive_terms = {
        "amazing", "best", "easy", "excellent", "fast", "good", "great",
        "helpful", "love", "perfect", "reliable", "responsive", "value",
    }
    negative_terms = {
        "bad", "broken", "confusing", "crash", "difficult", "expensive",
        "frustrating", "hard", "issue", "late", "missing", "poor", "slow",
    }
    words = [word.strip(".,!?;:()[]{}\"'").casefold() for word in text.split()]
    positive = [word for word in words if word in positive_terms]
    negative = [word for word in words if word in negative_terms]
    difference = len(positive) - len(negative)
    if difference > 0:
        return "Positive", min(0.55 + 0.1 * difference, 0.95), positive[:5]
    if difference < 0:
        return "Negative", min(0.55 + 0.1 * abs(difference), 0.95), negative[:5]
    return "Neutral", 0.5, (positive + negative)[:5]


st.title("ENTERPRISE DIGITAL MARKETING INTELLIGENCE WORKBENCH")
st.caption(
    "A decision-support portfolio combining campaign performance, data mining, "
    "predictive analytics, and customer voice."
)
st.markdown(
    f"<div class='workspace-ribbon'><span>ACTIVE PROJECT</span><strong>{html.escape(active_workspace['name'])}</strong></div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Workspace / Project Manager")
    st.caption(
        "Projects are isolated to this visitor link. Opening the base URL creates a separate workspace."
    )
    available_workspaces = database.list_workspaces(session_id=sid)
    workspace_ids = [int(item["id"]) for item in available_workspaces]
    if workspace_id not in workspace_ids:
        workspace_id = int(default_workspace["id"])
        st.session_state[workspace_key] = workspace_id
    selected_workspace_id = st.selectbox(
        "Active workspace",
        workspace_ids,
        format_func=lambda selected_id: next(
            item["name"] for item in available_workspaces if int(item["id"]) == selected_id
        ),
        key=workspace_key,
    )
    workspace_id = int(selected_workspace_id)
    st.query_params["workspace"] = str(workspace_id)
    active_workspace = database.get_workspace(workspace_id, session_id=sid)
    if active_workspace is None:
        st.error("The selected workspace could not be loaded.")
        st.stop()
    currency_key = f"display_currency_{workspace_id}"
    if currency_key not in st.session_state:
        stored_currency = active_workspace["currency"]
        st.session_state[currency_key] = (
            stored_currency if stored_currency in CURRENCIES else "USD ($)"
        )
    currency_label = st.selectbox(
        "Display currency",
        list(CURRENCIES),
        key=currency_key,
    )
    exchange_rate, currency_symbol = CURRENCIES[currency_label]
    try:
        database.update_workspace(
            workspace_id, currency=currency_label, session_id=sid
        )
        database.set_preference("currency", currency_label, session_id=sid)
    except Exception as error:
        st.error(f"Could not persist currency preference: {error}")
    st.caption(
        f"Created {active_workspace['created_at']} · Updated {active_workspace['updated_at']}"
    )
    uploaded_file = st.file_uploader(
        "Use another dataset for this analysis (optional)",
        type=["csv", "xlsx", "xls", "txt", "docx", "pptx"],
        key=f"workspace_upload_{workspace_id}",
        help="An uploaded file replaces the active workspace dataset for this session. Save it as a new project to keep it.",
    )
    if uploaded_file is not None:
        uploaded_bytes = uploaded_file.getvalue()
        active_source_name = uploaded_file.name
    elif active_workspace["csv_data"] is not None:
        uploaded_bytes = bytes(active_workspace["csv_data"])
        active_source_name = active_workspace["source_name"]
    else:
        uploaded_bytes = None
        active_source_name = "generated"

    with st.form(f"save_workspace_form_{workspace_id}", clear_on_submit=True):
        project_name = st.text_input("Save Current Analysis As...", key=f"new_workspace_name_{workspace_id}")
        save_project = st.form_submit_button("Save Project", type="primary", width="stretch")
    if save_project:
        try:
            if uploaded_bytes is None:
                project_bytes = DATA_PATH.read_bytes()
                project_source = DATA_PATH.name
            else:
                project_bytes = uploaded_bytes
                project_source = active_source_name
            saved_filters = json.loads(active_workspace["filters_json"] or "{}")
            saved_mapping = json.loads(active_workspace["mapping_json"] or "{}")
            new_workspace_id = database.create_workspace(
                session_id=sid,
                name=project_name,
                csv_data=project_bytes,
                currency=currency_label,
                filters=saved_filters,
                source_file=project_source,
                mapping=saved_mapping,
            )
        except (ValueError, OSError, json.JSONDecodeError) as error:
            st.error(f"Could not save this project: {error}")
        except Exception as error:
            st.error(f"Could not save this project: {error}")
        else:
            st.session_state[f"_pending_workspace_id_{sid}"] = new_workspace_id
            st.rerun()

    with st.expander("Rename or delete this project"):
        if active_workspace["name"] == database.DEFAULT_WORKSPACE_NAME:
            st.caption("The default sample project is protected.")
        else:
            with st.form(f"rename_workspace_form_{workspace_id}"):
                renamed = st.text_input(
                    "Project name",
                    value=active_workspace["name"],
                    key=f"rename_workspace_{workspace_id}",
                )
                rename_clicked = st.form_submit_button("Rename Project")
            if rename_clicked:
                try:
                    database.rename_workspace(sid, workspace_id, renamed)
                except Exception as error:
                    st.error(f"Could not rename this project: {error}")
                else:
                    st.rerun()
            confirm_delete = st.checkbox(
                "I understand this permanently deletes the project",
                key=f"confirm_delete_workspace_{workspace_id}",
            )
            if st.button(
                "Delete Project",
                key=f"delete_workspace_{workspace_id}",
                disabled=not confirm_delete,
            ):
                try:
                    database.delete_workspace(workspace_id, session_id=sid)
                except Exception as error:
                    st.error(f"Could not delete this project: {error}")
                else:
                    st.session_state[f"_pending_workspace_id_{sid}"] = int(default_workspace["id"])
                    st.rerun()

    st.download_button(
        "Download Workspace Backup (.json)",
        data=database.export_workspace(workspace_id, session_id=sid),
        file_name=f"{active_workspace['name']}.json",
        mime="application/json",
        width="stretch",
    )
    backup_file = st.file_uploader(
        "Restore Backup (.json or .csv)",
        type=["json", "csv"],
        key=f"restore_workspace_file_{workspace_id}",
    )
    if st.button(
        "Restore Backup",
        key=f"restore_workspace_{workspace_id}",
        disabled=backup_file is None,
        width="stretch",
    ):
        try:
            backup_bytes = backup_file.getvalue()
            if Path(backup_file.name).suffix.casefold() == ".json":
                restored_workspace_id = database.restore_workspace(
                    backup_bytes, session_id=sid
                )
            else:
                restored_workspace_id = database.create_workspace(
                    session_id=sid,
                    name=Path(backup_file.name).stem,
                    source_file=backup_file.name,
                    csv_data=backup_bytes,
                    currency=currency_label,
                )
        except Exception as error:
            st.error(f"Could not restore this backup: {error}")
        else:
            st.session_state[f"_pending_workspace_id_{sid}"] = restored_workspace_id
            st.rerun()

    gemini_api_key = st.text_input(
        "Google Gemini API key (optional)",
        type="password",
        key=f"gemini_api_key_{workspace_id}",
        help="Used only when you submit a co-pilot prompt. The filtered aggregate summary and prompt are sent to Gemini.",
    )

try:
    if uploaded_file is not None:
        raw_data = read_uploaded_dataset(uploaded_bytes, uploaded_file.name)
        source_name = uploaded_file.name
    elif active_workspace["csv_data"] is not None:
        raw_data = read_uploaded_dataset(
            bytes(active_workspace["csv_data"]), active_workspace["source_name"]
        )
        source_name = active_workspace["source_name"]
    else:
        if not DATA_PATH.exists():
            st.error("Sample data is missing. Run `python generate_sample_data.py` first.")
            st.stop()
        raw_data = load_generated_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
        source_name = DATA_PATH.name
except (
    UnicodeDecodeError,
    pd.errors.EmptyDataError,
    pd.errors.ParserError,
    OSError,
    ValueError,
    ImportError,
) as error:
    st.error(f"Could not read the active workspace dataset: {error}")
    st.stop()

universal_result = analyze_dataset(raw_data)
if universal_result["domain"] != "Marketing Analytics":
    render_universal_dashboard(
        universal_result,
        currency_label,
        CURRENCIES[currency_label][1],
        CURRENCIES[currency_label][0],
        active_workspace["name"],
        sid,
    )
    st.stop()

suggested_mapping = suggest_column_mapping(raw_data)
column_mapping = dict(suggested_mapping)

try:
    source_data, schema_flags = normalize_campaign_data(raw_data, column_mapping)
except (KeyError, TypeError, ValueError) as error:
    st.error(f"Could not normalize this dataset: {error}")
    st.stop()
if source_name != DATA_PATH.name:
    missing_defaults = [
        canonical.replace("_", " ")
        for canonical, source in column_mapping.items()
        if source is None
    ]
    if missing_defaults:
        st.info("Generated sensible defaults for: " + ", ".join(missing_defaults) + ".")
full_data = engineer_features(source_data)

with st.sidebar:
    st.subheader("Dimensions")
    min_date = full_data["Date"].min().date()
    max_date = full_data["Date"].max().date()
    default_start = max(
        min_date, (pd.Timestamp(max_date) - pd.Timedelta(days=179)).date()
    )
    try:
        default_filters = json.loads(active_workspace["filters_json"] or "{}")
    except (TypeError, json.JSONDecodeError):
        default_filters = {}

    date_key = f"date_range_{workspace_id}"
    saved_date = default_filters.get("date_range")
    if isinstance(saved_date, list) and len(saved_date) == 2:
        try:
            saved_start = pd.to_datetime(saved_date[0]).date()
            saved_end = pd.to_datetime(saved_date[1]).date()
            default_start = max(min_date, min(max_date, saved_start))
            max_date_value = max(min_date, min(max_date, saved_end))
            if default_start > max_date_value:
                default_start = max_date_value
        except (TypeError, ValueError):
            max_date_value = max_date
    else:
        max_date_value = max_date
    existing_date = st.session_state.get(date_key)
    if isinstance(existing_date, (tuple, list)) and len(existing_date) == 2:
        try:
            if existing_date[0] < min_date or existing_date[1] > max_date:
                st.session_state.pop(date_key, None)
        except TypeError:
            st.session_state.pop(date_key, None)
    date_range = st.date_input(
        "Date range",
        value=(default_start, max_date_value),
        min_value=min_date,
        max_value=max_date,
        key=date_key,
    )
    dimension_options = {
        "Platform": sorted(full_data["Platform"].dropna().astype(str).unique()),
        "Campaign type": sorted(full_data["Campaign_Type"].dropna().astype(str).unique()),
        "Target audience": sorted(full_data["Target_Audience"].dropna().astype(str).unique()),
        "Region": sorted(full_data["Region"].dropna().astype(str).unique()),
    }
    def filter_default(name: str, options: list[str]) -> list[str]:
        saved = default_filters.get(name)
        if not isinstance(saved, list):
            return options
        matching = [value for value in saved if value in options]
        return matching or options

    filter_keys = {
        "platforms": f"platforms_{workspace_id}",
        "campaign_types": f"campaign_types_{workspace_id}",
        "audiences": f"audiences_{workspace_id}",
        "regions": f"regions_{workspace_id}",
    }
    for saved_name, key, values in [
        ("platforms", filter_keys["platforms"], dimension_options["Platform"]),
        ("campaign_types", filter_keys["campaign_types"], dimension_options["Campaign type"]),
        ("audiences", filter_keys["audiences"], dimension_options["Target audience"]),
        ("regions", filter_keys["regions"], dimension_options["Region"]),
    ]:
        current = st.session_state.get(key)
        if current is not None and not set(current).issubset(set(values)):
            st.session_state.pop(key, None)
    selected_platforms = st.multiselect(
        "Platform",
        dimension_options["Platform"],
        default=filter_default("platforms", dimension_options["Platform"]),
        key=filter_keys["platforms"],
    )
    selected_types = st.multiselect(
        "Campaign type",
        dimension_options["Campaign type"],
        default=filter_default("campaign_types", dimension_options["Campaign type"]),
        key=filter_keys["campaign_types"],
    )
    selected_audiences = st.multiselect(
        "Target audience",
        dimension_options["Target audience"],
        default=filter_default("audiences", dimension_options["Target audience"]),
        key=filter_keys["audiences"],
    )
    selected_regions = st.multiselect(
        "Region",
        dimension_options["Region"],
        default=filter_default("regions", dimension_options["Region"]),
        key=filter_keys["regions"],
    )
    roi_max = max(
        1_000.0,
        float(np.ceil(full_data["ROI (%)"].max() / 100) * 100),
    )
    min_roi = st.slider(
        "Minimum ROI (%)",
        min_value=-100.0,
        max_value=roi_max,
        value=float(np.clip(default_filters.get("min_roi", -100.0), -100.0, roi_max)),
        step=5.0,
        key=f"min_roi_{workspace_id}",
    )
    z_threshold = st.slider(
        "Outlier sensitivity (Z-score)",
        min_value=1.5,
        max_value=5.0,
        value=float(np.clip(default_filters.get("z_threshold", 2.5), 1.5, 5.0)),
        step=0.1,
        key=f"z_threshold_{workspace_id}",
    )
    exclude_anomalies = st.toggle(
        "Exclude statistical anomalies",
        value=bool(default_filters.get("exclude_anomalies", False)),
        key=f"exclude_anomalies_{workspace_id}",
    )
    try:
        database.update_workspace(
            workspace_id,
            filters={
                "date_range": [
                    str(date_range[0]),
                    str(date_range[1]),
                ]
                if isinstance(date_range, (tuple, list)) and len(date_range) == 2
                else [str(date_range), str(date_range)],
                "platforms": selected_platforms,
                "campaign_types": selected_types,
                "audiences": selected_audiences,
                "regions": selected_regions,
                "min_roi": min_roi,
                "z_threshold": z_threshold,
                "exclude_anomalies": exclude_anomalies,
            },
            session_id=sid,
        )
    except Exception as error:
        st.error(f"Could not persist filter preferences: {error}")

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = end_date = date_range
date_mask = full_data["Date"].dt.date.between(start_date, end_date)
dimensional_data = apply_dimensions(
    full_data,
    selected_platforms,
    selected_types,
    selected_audiences,
    selected_regions,
)
filtered = dimensional_data.loc[date_mask & (dimensional_data["ROI (%)"] >= min_roi)].copy()

# Enrichment is applied to the export view, while dashboard filters remain responsive.
clustered_full, _, _ = cluster_campaigns(full_data, n_clusters=4)
analyzed_full, _ = detect_anomalies(clustered_full, z_threshold=z_threshold)
try:
    conversion_model = train_conversion_model(source_data)
    conversion_predictions = predict_conversion(conversion_model, analyzed_full)
    analyzed_full[conversion_predictions.columns] = conversion_predictions
except (ValueError, KeyError) as error:
    conversion_model = None
    st.warning(f"Conversion model unavailable: {error}")
    analyzed_full["Predicted_Conversion"] = "Unavailable"
    analyzed_full["High_Conversion_Probability"] = np.nan

try:
    sentiment_model = (
        train_sentiment_model(source_data)
        if schema_flags["text_available"] and schema_flags["sentiment_available"]
        else None
    )
except (ValueError, KeyError) as error:
    sentiment_model = None
    st.warning(f"Sentiment model unavailable: {error}")

if exclude_anomalies:
    anomaly_indices = analyzed_full.index[analyzed_full["Anomaly_Flag"]]
    filtered = filtered.loc[~filtered.index.isin(anomaly_indices)].copy()
if filtered.empty:
    st.warning("No campaigns match the current sidebar filters.")
    st.stop()

export_data = analyzed_full.loc[
    analyzed_full.index.isin(filtered.index)
].copy()
if exclude_anomalies:
    export_data = export_data.loc[~export_data["Anomaly_Flag"]]
display_filtered = convert_money_columns(filtered, exchange_rate)
display_export = label_currency_columns(
    convert_money_columns(export_data, exchange_rate), currency_label
)
with st.sidebar:
    st.download_button(
        "Download filtered + enriched CSV",
        data=display_export.to_csv(index=False).encode("utf-8"),
        file_name="marketing_campaigns_enriched.csv",
        mime="text/csv",
        width="stretch",
    )
    st.download_button(
        "Download active dataset (.csv)",
        data=source_data.to_csv(index=False).encode("utf-8"),
        file_name=f"{Path(source_name).stem}_workspace.csv",
        mime="text/csv",
        width="stretch",
    )
    st.caption(f"Amounts converted from USD at a fixed illustrative rate for {currency_label}.")
    st.caption(f"{len(filtered):,} campaigns in current view")

tabs = st.tabs(
    [
        "Executive Overview",
        "Funnel & Channel Analytics",
        "Data Mining Studio",
        "AI & What-If Simulator",
        "Data Explorer & Audit",
        "🤖 AI Analyst Co-Pilot",
        "ℹ️ About & Credits",
    ]
)

with tabs[0]:
    st.header("Executive Overview")
    current_summary = summarize(filtered)
    duration_days = max(1, (end_date - start_date).days + 1)
    prior_start = (pd.Timestamp(start_date) - pd.Timedelta(days=duration_days)).date()
    prior_end = (pd.Timestamp(start_date) - pd.Timedelta(days=1)).date()
    prior_dates = full_data["Date"].dt.date.between(prior_start, prior_end)
    previous = apply_dimensions(
        full_data,
        selected_platforms,
        selected_types,
        selected_audiences,
        selected_regions,
    ).loc[prior_dates]
    previous = previous.loc[previous["ROI (%)"] >= min_roi]
    if exclude_anomalies:
        anomaly_indices = analyzed_full.index[analyzed_full["Anomaly_Flag"]]
        previous = previous.loc[~previous.index.isin(anomaly_indices)]
    prior_summary = summarize(previous) if not previous.empty else {}

    metrics = [
        ("Total Impressions", "impressions", lambda value: f"{value:,.0f}"),
        (
            "Total Ad Spend",
            "ad_spend",
            lambda value: money(value, currency_symbol, exchange_rate),
        ),
        (
            "Total Revenue",
            "revenue",
            lambda value: money(value, currency_symbol, exchange_rate),
        ),
        ("Avg CTR", "ctr", lambda value: f"{value:.2f}%"),
        ("Total Conversions", "conversions", lambda value: f"{value:,.0f}"),
        (
            "Customer Acquisition Cost",
            "cac",
            lambda value: money(value, currency_symbol, exchange_rate),
        ),
        ("Return on Ad Spend", "roas", lambda value: f"{value:.2f}x"),
        ("Overall Marketing ROI", "roi", lambda value: f"{value:.1f}%"),
    ]
    for row_start in range(0, len(metrics), 4):
        metric_columns = st.columns(4)
        for column, (label, key, formatter) in zip(
            metric_columns, metrics[row_start : row_start + 4]
        ):
            delta = (
                percent_delta(current_summary[key], prior_summary[key])
                if prior_summary
                else None
            )
            column.metric(
                label,
                formatter(current_summary[key]),
                delta=delta,
                delta_color="inverse" if key == "cac" else "normal",
            )
    if not prior_summary:
        st.caption("Period-over-period deltas appear when the immediately preceding period has data.")

    st.subheader("Weekly investment, revenue & conversion trend")
    weekly = (
        filtered.set_index("Date")
        .resample("W")
        .agg(Ad_Spend=("Ad_Spend", "sum"), Revenue=("Revenue", "sum"), Conversions=("Conversions", "sum"))
        .reset_index()
        .sort_values("Date")
    )
    weekly["Spend_MA"] = weekly["Ad_Spend"].rolling(4, min_periods=1).mean()
    weekly["Revenue_MA"] = weekly["Revenue"].rolling(4, min_periods=1).mean()
    for column in ["Ad_Spend", "Revenue", "Spend_MA", "Revenue_MA"]:
        weekly[column] *= exchange_rate
    trend = go.Figure()
    trend.add_trace(go.Scatter(x=weekly["Date"], y=weekly["Ad_Spend"], name="Ad spend", mode="lines", line={"color": PALETTE[0]}))
    trend.add_trace(go.Scatter(x=weekly["Date"], y=weekly["Revenue"], name="Revenue", mode="lines", line={"color": PALETTE[1]}))
    trend.add_trace(go.Scatter(x=weekly["Date"], y=weekly["Spend_MA"], name="Spend 4-week MA", line={"dash": "dot", "color": PALETTE[2]}))
    trend.add_trace(go.Scatter(x=weekly["Date"], y=weekly["Revenue_MA"], name="Revenue 4-week MA", line={"dash": "dot", "color": PALETTE[3]}))
    trend.add_trace(
        go.Scatter(
            x=weekly["Date"],
            y=weekly["Conversions"],
            name="Conversions",
            yaxis="y2",
            mode="lines+markers",
            line={"color": PALETTE[4]},
        )
    )
    trend.update_layout(
        template="plotly_white",
        xaxis_title="Week",
        yaxis_title=f"Spend / revenue ({currency_label})",
        yaxis={"tickprefix": currency_symbol},
        yaxis2={"title": "Conversions", "overlaying": "y", "side": "right"},
        legend={"orientation": "h", "y": 1.12},
        margin={"t": 55},
    )
    st.plotly_chart(trend, width="stretch")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Platform performance")
        platform_summary = display_filtered.groupby("Platform", as_index=False).agg(
            Revenue=("Revenue", "sum"),
            Ad_Spend=("Ad_Spend", "sum"),
            Conversions=("Conversions", "sum"),
        )
        platform_summary = platform_summary.rename(
            columns={
                "Revenue": f"Revenue ({currency_label})",
                "Ad_Spend": f"Ad Spend ({currency_label})",
            }
        )
        long_platform = platform_summary.melt(
            id_vars="Platform", var_name="Metric", value_name="Value"
        )
        chart = px.bar(
            long_platform,
            x="Platform",
            y="Value",
            color="Metric",
            barmode="group",
            color_discrete_sequence=PALETTE[:3],
        )
        chart.update_layout(template="plotly_white", legend_title="")
        chart.update_yaxes(title=f"Amount in {currency_label} / conversions")
        st.plotly_chart(chart, width="stretch")
    with col_b:
        st.subheader("Investment hierarchy")
        tree = display_filtered.groupby(
            ["Platform", "Campaign_Type", "Target_Audience"], as_index=False
        ).agg(Ad_Spend=("Ad_Spend", "sum"), **{"ROI (%)": ("ROI (%)", "mean")})
        chart = px.treemap(
            tree,
            path=["Platform", "Campaign_Type", "Target_Audience"],
            values="Ad_Spend",
            color="ROI (%)",
            color_continuous_scale=PALETTE,
            hover_data={"Ad_Spend": ":,.2f", "ROI (%)": ":.1f"},
        )
        chart.update_traces(
            hovertemplate=(
                "%{label}<br>Ad Spend: "
                + currency_symbol
                + "%{value:,.2f}<extra></extra>"
            )
        )
        chart.update_layout(margin={"t": 15, "l": 5, "r": 5, "b": 5})
        st.plotly_chart(chart, width="stretch")

    st.subheader("Automated executive recommendations")
    platform_rollup = filtered.groupby("Platform").agg(
        roi=("ROI (%)", "mean"), cac=("CPA/CAC", "mean"), spend=("Ad_Spend", "sum")
    )
    audience_rollup = filtered.groupby("Target_Audience").agg(
        roi=("ROI (%)", "mean"), revenue=("Revenue", "sum")
    )
    if not platform_rollup.empty and not audience_rollup.empty:
        best_platform = platform_rollup["roi"].idxmax()
        valid_cac = platform_rollup["cac"].dropna()
        costly_platform = (
            valid_cac.idxmax()
            if not valid_cac.empty
            else platform_rollup["roi"].idxmin()
        )
        best_audience = audience_rollup["revenue"].idxmax()
        best_roi = platform_rollup.loc[best_platform, "roi"]
        leak_cac = platform_rollup.loc[costly_platform, "cac"]
        recommendations = [
            f"**Best ROI channel:** {best_platform} leads with an average ROI of {best_roi:.1f}%.",
            (
                f"**Highest CAC leak:** {costly_platform} averages "
                f"{money(leak_cac, currency_symbol, exchange_rate)} per conversion; "
                "review targeting and bids."
                if np.isfinite(leak_cac)
                else "**CAC review:** No attributed conversions are available to calculate CAC in this view."
            ),
            f"**Top audience segment:** {best_audience} contributes the most revenue in the selected view.",
            f"**Budget action:** Test shifting 5–10% of spend from {costly_platform} toward {best_platform}, then validate incrementality.",
        ]
        for item in recommendations:
            st.markdown(f"- {item}")

with tabs[1]:
    st.header("Deep-Dive Funnel & Channel Analytics")
    funnel_values = [
        filtered["Impressions"].sum(),
        filtered["Engagement_Count"].sum(),
        filtered["Clicks"].sum(),
        filtered["Conversions"].sum(),
    ]
    funnel_labels = ["Impressions", "Engagements", "Clicks", "Conversions"]
    funnel = go.Figure(
        go.Funnel(
            y=funnel_labels,
            x=funnel_values,
            textinfo="value+percent initial",
            marker={"color": PALETTE[:4]},
        )
    )
    funnel.update_layout(title="Campaign conversion funnel", template="plotly_white")
    st.plotly_chart(funnel, width="stretch")
    st.caption(
        "Stage drop-off: "
        + " | ".join(
            f"{funnel_labels[index]} → {funnel_labels[index + 1]}: "
            f"{(1 - funnel_values[index + 1] / funnel_values[index]) * 100:.1f}%"
            if funnel_values[index]
            else f"{funnel_labels[index]} → {funnel_labels[index + 1]}: N/A"
            for index in range(len(funnel_values) - 1)
        )
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Spend vs. ROI campaign quadrants")
        scatter = px.scatter(
            display_filtered,
            x="Ad_Spend",
            y="ROI (%)",
            size="Conversions",
            color="Platform",
            hover_name="Campaign_ID",
            hover_data=["Campaign_Type", "Target_Audience", "CPA/CAC"],
            size_max=24,
        )
        scatter.add_vline(
            x=display_filtered["Ad_Spend"].median(),
            line_dash="dash",
            line_color="#64748B",
        )
        scatter.add_hline(y=filtered["ROI (%)"].median(), line_dash="dash", line_color="#64748B")
        scatter.add_annotation(x=0.99, y=0.99, xref="paper", yref="paper", text="Scale", showarrow=False)
        scatter.add_annotation(x=0.01, y=0.01, xref="paper", yref="paper", text="Optimize / Cut", showarrow=False)
        scatter.update_layout(
            template="plotly_white",
            xaxis_title=f"Ad spend ({currency_label})",
            xaxis={"tickprefix": currency_symbol},
        )
        st.plotly_chart(scatter, width="stretch")
    with col_b:
        st.subheader("CPA volatility by campaign type")
        chart = px.box(
            display_filtered.dropna(subset=["CPA/CAC"]),
            x="Campaign_Type",
            y="CPA/CAC",
            color="Campaign_Type",
            points="outliers",
        )
        chart.update_layout(
            template="plotly_white",
            showlegend=False,
            xaxis_title="",
            yaxis_title=f"CPA / CAC ({currency_label})",
            yaxis={"tickprefix": currency_symbol},
        )
        st.plotly_chart(chart, width="stretch")

    st.subheader("ROI by platform and audience")
    heatmap = filtered.pivot_table(
        index="Platform", columns="Target_Audience", values="ROI (%)", aggfunc="mean"
    )
    chart = px.imshow(
        heatmap,
        color_continuous_scale=PALETTE,
        aspect="auto",
        labels={"color": "Mean ROI (%)"},
        text_auto=".1f",
    )
    chart.update_layout(template="plotly_white")
    st.plotly_chart(chart, width="stretch")

with tabs[2]:
    st.header("Data Mining & Segmentation Studio")
    n_clusters = st.slider("K-Means cluster count (k)", 2, 6, 4, key=f"n_clusters_{workspace_id}")
    clustered, profiles, silhouette = cluster_campaigns(filtered, n_clusters=n_clusters)
    score_text = f"{silhouette:.3f}" if silhouette is not None else "Not available"
    st.metric("Silhouette score", score_text)
    st.caption("A higher silhouette score indicates tighter, better-separated groups; use as a diagnostic, not a business KPI.")

    if not clustered.empty and clustered["Cluster_ID"].nunique() > 1:
        projection_features = [
            column
            for column in [
                "Ad_Spend",
                "Revenue",
                "Conversions",
                "CTR (%)",
                "CPA/CAC",
                "ROAS",
                "ROI (%)",
            ]
            if column in clustered
        ]
        projection = clustered[projection_features].replace([np.inf, -np.inf], np.nan)
        projection = projection.fillna(projection.median()).fillna(0)
        coordinates = PCA(n_components=2).fit_transform(
            (projection - projection.mean()) / projection.std(ddof=0).replace(0, 1)
        )
        clustered["PCA 1"], clustered["PCA 2"] = coordinates[:, 0], coordinates[:, 1]
        col_a, col_b = st.columns([1.2, 1])
        with col_a:
            st.subheader("Campaign cluster projection (PCA)")
            display_clustered = convert_money_columns(clustered, exchange_rate)
            chart = px.scatter(
                display_clustered,
                x="PCA 1",
                y="PCA 2",
                color="Cluster_Label",
                hover_name="Campaign_ID",
                hover_data=["Platform", "Ad_Spend", "ROI (%)"],
                color_discrete_sequence=PALETTE,
            )
            chart.update_layout(
                template="plotly_white",
                hoverlabel={"namelength": -1},
            )
            st.plotly_chart(chart, width="stretch")
        with col_b:
            st.subheader("Cluster business profiles")
            display_profiles = profiles.copy()
            for column in ["Average_Spend", "Average_CAC", "Average_Revenue"]:
                display_profiles[column] *= exchange_rate
            display_profiles = display_profiles.rename(
                columns={
                    "Average_Spend": f"Avg Spend ({currency_label})",
                    "Average_CTR": "Avg CTR (%)",
                    "Average_CAC": f"Avg CAC ({currency_label})",
                    "Average_ROI": "Avg ROI (%)",
                    "Average_Revenue": f"Avg Revenue ({currency_label})",
                    "Dominant_Platform": "Dominant Platform",
                }
            )
            st.dataframe(display_profiles, width="stretch", hide_index=True)

    st.subheader("Marketing KPI correlation matrix")
    numeric = filtered.select_dtypes(include=np.number)
    correlation_columns = [
        column
        for column in [
            "Impressions",
            "Clicks",
            "Engagement_Count",
            "Ad_Spend",
            "Conversions",
            "Revenue",
            "CTR (%)",
            "Conversion_Rate (%)",
            "CPC",
            "CPA/CAC",
            "ROAS",
            "ROI (%)",
        ]
        if column in numeric and numeric[column].nunique() > 1
    ]
    if len(correlation_columns) >= 2:
        correlation = numeric[correlation_columns].corr(method="pearson")
        chart = px.imshow(
            correlation,
            color_continuous_scale=[
                [0, PALETTE[3]],
                [0.5, "#FFFFFF"],
                [1, PALETTE[1]],
            ],
            zmin=-1,
            zmax=1,
            text_auto=".2f",
            aspect="auto",
        )
        chart.update_layout(template="plotly_white")
        st.plotly_chart(chart, width="stretch")
    else:
        st.info("At least two varying numeric KPIs are needed for a correlation matrix.")

    st.subheader("Statistical anomaly review")
    _, anomalies = detect_anomalies(clustered, z_threshold=z_threshold)
    if anomalies.empty:
        st.success("No high-CPA budget leaks or unusually high-ROAS campaigns were flagged.")
    else:
        display_anomalies = convert_money_columns(anomalies, exchange_rate)
        anomaly_table = display_anomalies[
            [
                "Campaign_ID",
                "Date",
                "Platform",
                "Campaign_Type",
                "Ad_Spend",
                "Conversions",
                "CPA/CAC",
                "ROAS",
                "ROI (%)",
                "Anomaly_Type",
            ]
        ].sort_values("ROI (%)", ascending=False)
        st.dataframe(
            label_currency_columns(anomaly_table, currency_label),
            width="stretch",
            hide_index=True,
        )

    if schema_flags["text_available"]:
        render_text_mining(filtered, schema_flags["sentiment_available"])
    else:
        st.caption("Text mining is hidden because this dataset has no customer-comment column.")

with tabs[3]:
    st.header("AI Prediction & What-If Simulator")
    with st.expander("Model validation and feature audit", expanded=True):
        if conversion_model is None:
            st.info("Conversion model validation is unavailable for this data.")
        else:
            metric_a, metric_b = st.columns(2)
            metric_a.metric("Holdout accuracy", f"{conversion_model.metrics['accuracy']:.1%}")
            auc = conversion_model.metrics["roc_auc"]
            metric_b.metric("Holdout ROC-AUC", f"{auc:.3f}" if np.isfinite(auc) else "N/A")
            st.caption(
                "Random 75/25 stratified holdout where feasible. High conversion is defined as "
                "conversion rate at or above the source-data median."
            )
            feature_chart = px.bar(
                conversion_model.feature_importance.head(15).sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Random Forest feature importance (top 15)",
                color="Feature",
                color_discrete_sequence=PALETTE,
            )
            feature_chart.update_layout(
                template="plotly_white", yaxis_title="", showlegend=False
            )
            st.plotly_chart(feature_chart, width="stretch")

    left, middle, right = st.columns(3)
    with left:
        if schema_flags["text_available"]:
            render_sentiment_analyzer(sentiment_model, workspace_id)
        else:
            st.caption("Sentiment analysis is hidden because there is no customer-comment column.")

    with middle:
        st.subheader("Campaign conversion predictor")
        selected_platform = st.selectbox("Platform", dimension_options["Platform"], key=f"predict_platform_{workspace_id}")
        selected_campaign = st.selectbox("Campaign type", dimension_options["Campaign type"], key=f"predict_campaign_{workspace_id}")
        selected_audience = st.selectbox("Target audience", dimension_options["Target audience"], key=f"predict_audience_{workspace_id}")
        selected_region = st.selectbox("Region", dimension_options["Region"], key=f"predict_region_{workspace_id}")
        impressions_input = st.slider("Impressions", 1_000, 250_000, 50_000, step=1_000, key=f"predict_impressions_{workspace_id}")
        max_clicks = min(25_000, impressions_input)
        clicks_input = st.slider(
            "Clicks",
            10,
            max_clicks,
            min(1_500, max_clicks),
            step=100,
            key=f"predict_clicks_{workspace_id}",
        )
        spend_input = st.slider(
            f"Ad spend ({currency_label})",
            max(1, int(round(25 * exchange_rate))),
            max(100, int(round(10_000 * exchange_rate))),
            int(round(800 * exchange_rate)),
            step=max(1, int(round(25 * exchange_rate))),
            key=f"predict_spend_{workspace_id}",
        )
        predictor_record = pd.DataFrame(
            [
                {
                    "Platform": selected_platform,
                    "Campaign_Type": selected_campaign,
                    "Target_Audience": selected_audience,
                    "Region": selected_region,
                    "Impressions": impressions_input,
                    "Clicks": clicks_input,
                    "Ad_Spend": spend_input / exchange_rate,
                }
            ]
        )
        if conversion_model is not None:
            prediction = predict_conversion(conversion_model, predictor_record).iloc[0]
            st.metric(
                "Predicted conversion class",
                prediction["Predicted_Conversion"],
                f"{prediction['High_Conversion_Probability']:.1%} high-conversion probability",
            )

    with right:
        st.subheader("Budget reallocation simulator")
        total_budget = float(filtered["Ad_Spend"].sum())
        st.caption(
            f"Total budget held fixed: "
            f"{money(total_budget, currency_symbol, exchange_rate)}"
        )
        allocations = {}
        for platform in ["Instagram", "LinkedIn", "YouTube", "X"]:
            current_share = (
                float(filtered.loc[filtered["Platform"] == platform, "Ad_Spend"].sum() / total_budget)
                if total_budget
                else 0.25
            )
            allocations[platform] = st.slider(
                f"{platform} budget share (%)",
                0,
                100,
                int(round(current_share * 100)),
                key=f"budget_{workspace_id}_{platform}",
            )
        allocation_total = sum(allocations.values())
        if allocation_total == 0:
            normalized = {platform: 0.25 for platform in allocations}
            st.warning("All allocations are zero; an even 25% split is used for projection.")
        else:
            normalized = {
                platform: value / allocation_total
                for platform, value in allocations.items()
            }
        st.caption(
            "Entered mix is normalized to 100%: "
            + ", ".join(f"{key} {value:.0%}" for key, value in normalized.items())
        )
        # Aggregate ratios are calculated from sums, not means of row-level rates.
        platform_rates = filtered.groupby("Platform").agg(
            spend=("Ad_Spend", "sum"),
            revenue=("Revenue", "sum"),
            conversions=("Conversions", "sum"),
        )
        platform_rates["revenue_per_spend"] = np.divide(
            platform_rates["revenue"], platform_rates["spend"],
            out=np.zeros(len(platform_rates)), where=platform_rates["spend"].to_numpy() > 0,
        )
        platform_rates["conversions_per_spend"] = np.divide(
            platform_rates["conversions"], platform_rates["spend"],
            out=np.zeros(len(platform_rates)), where=platform_rates["spend"].to_numpy() > 0,
        )
        projected_roas = sum(
            normalized[p] * platform_rates.loc[p, "revenue_per_spend"]
            if p in platform_rates.index
            else 0
            for p in normalized
        )
        projected_conversion_yield = sum(
            normalized[p] * platform_rates.loc[p, "conversions_per_spend"]
            if p in platform_rates.index
            else 0
            for p in normalized
        )
        projected_revenue = total_budget * projected_roas
        projected_conversions = total_budget * projected_conversion_yield
        projected_roi = (projected_revenue - total_budget) / total_budget * 100 if total_budget else 0
        st.metric(
            "Projected revenue",
            money(projected_revenue, currency_symbol, exchange_rate),
        )
        st.metric("Projected conversions", f"{projected_conversions:,.0f}")
        st.metric("Projected ROI", f"{projected_roi:.1f}%")
        st.caption("Projection holds total budget constant and assumes each platform retains its historical average efficiency.")

with tabs[4]:
    st.header("Full Data Explorer & Audit Log")
    st.caption(
        "Showing filtered source rows with engineered KPIs, full-source cluster labels, "
        "model predictions, and anomaly flags."
    )
    search = st.text_input(
        "Search visible campaign values",
        placeholder="Campaign ID, platform, comment…",
        key=f"explorer_search_{workspace_id}",
    )
    explorer = label_currency_columns(display_export, currency_label)
    if search.strip():
        search_mask = explorer.astype(str).apply(
            lambda column: column.str.contains(search, case=False, na=False)
        ).any(axis=1)
        explorer = explorer.loc[search_mask]
    st.dataframe(explorer, width="stretch", hide_index=True)
    st.subheader("Descriptive statistics")
    descriptive = label_currency_columns(
        display_export, currency_label
    ).describe(include="all").T
    for column in descriptive.select_dtypes(include=["object"]).columns:
        descriptive[column] = descriptive[column].map(
            lambda value: str(value) if pd.notna(value) else ""
        )
    st.dataframe(descriptive, width="stretch")

with tabs[5]:
    st.header("🤖 AI Analyst Co-Pilot")
    st.caption(
        "Ask executive questions about the campaigns currently visible under your sidebar filters."
    )
    if gemini_api_key.strip():
        st.info(
            "Gemini mode is enabled. Only aggregate KPIs, breakdowns, anomaly summaries, "
            "cluster averages, and your prompt/recent chat turns are sent to Google."
        )
    else:
        st.info(
            "Demo Mode: prompts are answered locally from the filtered data. "
            "Enter a Gemini API key in the sidebar for conversational LLM reasoning."
        )

    quick_prompts = [
        "Summarize top ROI drivers",
        "Identify budget leaks & high CAC channels",
        "Compare audience performance",
        "Generate an executive board summary",
    ]
    quick_columns = st.columns(4)
    for index, (column, quick_prompt) in enumerate(zip(quick_columns, quick_prompts)):
        if column.button(quick_prompt, key=f"copilot_quick_{workspace_id}_{index}"):
            st.session_state[f"_copilot_pending_prompt_{workspace_id}"] = quick_prompt

    copilot_history_key = f"copilot_messages_{workspace_id}"
    pending_prompt_key = f"_copilot_pending_prompt_{workspace_id}"
    chat_history = st.session_state.setdefault(copilot_history_key, [])
    for message in chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    typed_prompt = st.chat_input(
        "Ask about ROI drivers, CAC, anomalies, audiences, or campaign segments…",
        key=f"copilot_chat_{workspace_id}",
    )
    prompt = typed_prompt or st.session_state.pop(pending_prompt_key, None)
    if prompt:
        st.session_state.pop(pending_prompt_key, None)
        prior_history = list(chat_history)
        summary = build_copilot_summary(
            filtered,
            z_threshold,
            currency_label,
            currency_symbol,
            exchange_rate,
        )
        chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        if gemini_api_key.strip():
            from google.genai.errors import APIError

            try:
                answer = ask_gemini(
                    gemini_api_key.strip(),
                    prompt,
                    summary,
                    prior_history,
                )
            except (APIError, ValueError) as error:
                answer = (
                    f"Gemini could not complete this request: {error}. "
                    "Check the API key, quota, and network access, then try again."
                )
                chat_history.append({"role": "assistant", "content": answer})
                with st.chat_message("assistant"):
                    st.error(answer)
            else:
                chat_history.append({"role": "assistant", "content": answer})
                with st.chat_message("assistant"):
                    st.markdown(answer)
        else:
            answer = local_copilot_response(prompt, summary)
            chat_history.append({"role": "assistant", "content": answer})
            with st.chat_message("assistant"):
                st.markdown(answer)

with tabs[6]:
    st.header("About & Credits")
    st.markdown("### Developed By Ajhar")
    st.markdown(
        "An executive decision-support workbench for exploring digital marketing "
        "performance, customer feedback, campaign segments, and investment scenarios."
    )
    with st.container(border=True):
        st.subheader("Project overview")
        st.write(
            "The workbench combines multidimensional campaign reporting with "
            "auditable data-mining and machine-learning tools. Independent "
            "workspaces preserve each project's dataset, currency, and analyst filters."
        )
    overview_columns = st.columns(2)
    with overview_columns[0]:
        with st.container(border=True):
            st.subheader("Methodology")
            st.markdown(
                "- **Marketing KPIs:** CTR, conversion rate, CPC, CAC, ROAS, and ROI.\n"
                "- **K-Means clustering:** standardized campaign metrics, cluster profiles, and silhouette diagnostics.\n"
                "- **TF-IDF NLP:** positive/negative customer themes and sentiment classification.\n"
                "- **Predictive modeling:** conversion propensity with holdout accuracy, ROC-AUC, and feature importance.\n"
                "- **Anomaly review:** high-CPA leaks and unusually high-ROAS campaigns."
            )
    with overview_columns[1]:
        with st.container(border=True):
            st.subheader("Technology")
            st.markdown(
                "**Python · Streamlit · Pandas · Scikit-learn · Plotly · SQLite**"
            )
            st.caption(
                "Designed for transparent exploration. Forecasts and budget scenarios "
                "are decision aids, not causal estimates."
            )

st.markdown(
    """
    <footer class="workbench-footer">
      <strong>ENTERPRISE DIGITAL MARKETING INTELLIGENCE WORKBENCH</strong>
      <span>Developed By Ajhar</span>
      <span>Python · Streamlit · Scikit-learn · Plotly · SQLite</span>
    </footer>
    """,
    unsafe_allow_html=True,
)
