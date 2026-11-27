"""Reusable campaign segmentation, anomaly detection, and text-mining utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

CLUSTER_NAMES = [
    "Underperforming Spend",
    "Niche Performers",
    "High-Volume Cash Cows",
    "High-ROI Stars",
]

CLUSTER_FEATURES = [
    "Impressions",
    "Clicks",
    "Engagement_Count",
    "Ad_Spend",
    "Conversions",
    "Revenue",
    "CTR (%)",
    "Conversion_Rate (%)",
    "CPA/CAC",
    "ROAS",
    "ROI (%)",
]


def cluster_campaigns(
    data: pd.DataFrame, n_clusters: int = 4, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, float | None]:
    """Scale campaign KPIs, cluster them, and assign interpretable profile names."""
    result = data.copy()
    if "Campaign_ID" not in result:
        result["Campaign_ID"] = [f"AUTO-{index:06d}" for index in range(1, len(result) + 1)]
    if "Platform" not in result:
        result["Platform"] = "General"
    for column in [
        "Ad_Spend",
        "CTR (%)",
        "CPA/CAC",
        "ROI (%)",
        "Revenue",
    ]:
        if column not in result:
            result[column] = 0.0
        result[column] = pd.to_numeric(result[column], errors="coerce")
    usable = [column for column in CLUSTER_FEATURES if column in result.columns]
    if len(result) < max(3, n_clusters) or len(usable) < 2:
        result["Cluster_ID"] = -1
        result["Cluster_Label"] = "Insufficient data"
        return result, pd.DataFrame(), None

    values = result[usable].replace([np.inf, -np.inf], np.nan)
    values = values.fillna(values.median()).fillna(0)
    scaled = StandardScaler().fit_transform(values)
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(scaled)
    result["Cluster_ID"] = labels
    score = (
        float(silhouette_score(scaled, labels))
        if len(np.unique(labels)) > 1 and len(result) > n_clusters
        else None
    )

    profiles = result.groupby("Cluster_ID", observed=True).agg(
        Campaigns=("Campaign_ID", "count"),
        Average_Spend=("Ad_Spend", "mean"),
        Average_CTR=("CTR (%)", "mean"),
        Average_CAC=("CPA/CAC", "mean"),
        Average_ROI=("ROI (%)", "mean"),
        Average_Revenue=("Revenue", "mean"),
    )
    profiles["Dominant_Platform"] = result.groupby("Cluster_ID")["Platform"].agg(
        lambda values: values.mode().iloc[0] if not values.mode().empty else "Unknown"
    )

    # Rank profiles jointly on return, conversion cost, and delivery scale.
    roi_rank = profiles["Average_ROI"].rank(pct=True)
    cac_rank = profiles["Average_CAC"].rank(pct=True, ascending=False)
    scale_rank = profiles["Average_Revenue"].rank(pct=True)
    profiles["_business_score"] = 0.55 * roi_rank + 0.30 * cac_rank + 0.15 * scale_rank
    ordered_ids = profiles.sort_values("_business_score").index.tolist()
    names = _cluster_names(n_clusters)
    label_map = {
        cluster_id: names[min(rank, len(names) - 1)]
        for rank, cluster_id in enumerate(ordered_ids)
    }
    result["Cluster_Label"] = result["Cluster_ID"].map(label_map)
    profiles["Cluster_Label"] = profiles.index.map(label_map)
    profiles = profiles.drop(columns="_business_score").reset_index()
    return result, profiles, score


def _cluster_names(n_clusters: int) -> list[str]:
    if n_clusters == 4:
        return CLUSTER_NAMES
    return [f"Performance Segment {index + 1}" for index in range(n_clusters)]


def detect_anomalies(
    data: pd.DataFrame, z_threshold: float = 2.5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag high-CPA budget leaks and unusually high-ROAS viral winners."""
    result = data.copy()
    result["Anomaly_Flag"] = False
    result["Anomaly_Type"] = ""
    if result.empty:
        return result, result.copy()

    for metric, label, direction in [
        ("CPA/CAC", "High CPA budget leak", 1),
        ("ROAS", "Viral ROAS winner", 1),
    ]:
        if metric not in result.columns:
            continue
        values = pd.to_numeric(result[metric], errors="coerce")
        # Log scaling keeps naturally right-skewed campaign ratios from flooding
        # the review table with ordinary tail observations.
        scoring_values = np.log1p(values.clip(lower=0))
        dispersion = scoring_values.std(ddof=0)
        if pd.notna(dispersion) and dispersion > 0:
            z_scores = (scoring_values - scoring_values.mean()) / dispersion
            z_mask = z_scores >= z_threshold if direction > 0 else z_scores <= -z_threshold
        else:
            z_mask = pd.Series(False, index=result.index)
        q1, q3 = scoring_values.quantile([0.25, 0.75])
        iqr = q3 - q1
        iqr_mask = (
            scoring_values > q3 + 1.5 * iqr
            if direction > 0
            else scoring_values < q1 - 1.5 * iqr
        )
        flagged = (z_mask | iqr_mask) & values.gt(0) & values.notna()
        result.loc[flagged, "Anomaly_Flag"] = True
        existing = result.loc[flagged, "Anomaly_Type"]
        result.loc[flagged, "Anomaly_Type"] = np.where(
            existing.eq(""), label, existing + "; " + label
        )
    return result, result.loc[result["Anomaly_Flag"]].copy()


def extract_keywords(
    comments: pd.Series | list[str],
    top_n: int = 12,
    ngram_range: tuple[int, int] = (1, 2),
) -> pd.DataFrame:
    """Rank useful unigrams and bigrams by average TF-IDF across comments."""
    texts = pd.Series(comments).dropna().astype(str)
    texts = texts[texts.str.strip().ne("")]
    if texts.empty:
        return pd.DataFrame(columns=["Keyword", "Score"])
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=ngram_range,
        max_features=2_000,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
    )
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        return pd.DataFrame(columns=["Keyword", "Score"])
    scores = np.asarray(matrix.mean(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()
    ranked = np.argsort(scores)[::-1][:top_n]
    return pd.DataFrame(
        {"Keyword": terms[ranked], "Score": scores[ranked]}
    ).sort_values("Score", ascending=True)


def mine_sentiment_keywords(
    data: pd.DataFrame, top_n: int = 12
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return high-signal terms for positive value drivers and negative pain points."""
    if not {"Customer_Comment", "Actual_Sentiment"}.issubset(data.columns):
        empty = pd.DataFrame(columns=["Keyword", "Score"])
        return empty, empty.copy()
    positive = extract_keywords(
        data.loc[data["Actual_Sentiment"].eq("Positive"), "Customer_Comment"],
        top_n=top_n,
    )
    negative = extract_keywords(
        data.loc[data["Actual_Sentiment"].eq("Negative"), "Customer_Comment"],
        top_n=top_n,
    )
    return positive, negative
