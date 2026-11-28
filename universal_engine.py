"""Domain-neutral profiling, unsupervised learning, and text analytics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from data_mining import cluster_numeric_features, detect_numeric_anomalies, mine_text_themes
from model import infer_column_roles, normalize_numeric_series

DOMAINS = {
    "marketing": "Marketing Analytics",
    "hr": "HR & Workforce Performance",
    "crm": "Customer & CRM Intelligence",
    "finance": "Financial / Sales Operations",
}


def _column_text(columns: list[Any]) -> str:
    return " ".join(str(column).casefold().replace("_", " ") for column in columns)


def classify_domain(frame: pd.DataFrame, roles: dict[str, list[str]] | None = None) -> str:
    columns = list(frame.columns)
    text = _column_text(columns)
    if any(token in text for token in ("impression", "ad spend", "campaign", "click", "roas")):
        return DOMAINS["marketing"]
    if any(token in text for token in ("employee", "department", "salary", "performance score", "tenure", "attrition")):
        return DOMAINS["hr"]
    if any(token in text for token in ("customer", "crm", "email", "lead", "segment", "lifetime value")):
        return DOMAINS["crm"]
    if any(token in text for token in ("revenue", "sales", "profit", "invoice", "transaction", "amount", "price")):
        return DOMAINS["finance"]
    roles = roles or infer_column_roles(frame)
    if roles["text"] and not roles["numeric"]:
        return "Qualitative Document / Text Corpus"
    if not roles["numeric"]:
        return "Qualitative Document / Text Corpus"
    return "General Operational Analytics"


def analyze_dataset(frame: pd.DataFrame, random_state: int = 42) -> dict[str, Any]:
    """Infer dataset structure and compute domain-neutral summaries and segments."""
    if frame.empty:
        raise ValueError("The uploaded dataset has no rows to analyze.")
    source = frame.copy().reset_index(drop=True)
    roles = infer_column_roles(source)
    numeric_columns = roles["numeric"]
    metrics: dict[str, dict[str, float | None]] = {}
    enriched = source.copy()
    for column in numeric_columns:
        values = normalize_numeric_series(source[column])
        enriched[column] = values
        valid = values.dropna()
        if valid.empty:
            continue
        ordered = valid
        date_columns = roles["date"]
        if date_columns:
            order = pd.to_datetime(source.loc[valid.index, date_columns[0]], errors="coerce")
            ordered = valid.loc[order.sort_values(kind="stable").index]
        start, end = float(ordered.iloc[0]), float(ordered.iloc[-1])
        metrics[column] = {
            "sum": float(valid.sum()),
            "mean": float(valid.mean()),
            "median": float(valid.median()),
            "std": float(valid.std(ddof=0)) if len(valid) > 1 else 0.0,
            "growth_pct": (
                (end - start) / abs(start) * 100
                if len(valid) > 1 and start != 0
                else None
            ),
        }

    category_columns = roles["categorical"]
    for column in category_columns:
        enriched[column] = source[column].fillna("Unknown").astype(str)

    clustering = cluster_numeric_features(enriched, numeric_columns, random_state)
    enriched = clustering["data"]
    enriched["Projection 1"] = clustering["projection"][:, 0]
    enriched["Projection 2"] = clustering["projection"][:, 1]
    anomaly = detect_numeric_anomalies(enriched, numeric_columns, random_state)
    enriched["Anomaly_Flag"] = anomaly["flags"]
    enriched["Anomaly_Score"] = anomaly["scores"]
    if roles["date"]:
        enriched[roles["date"][0]] = pd.to_datetime(
            enriched[roles["date"][0]], errors="coerce"
        )
    text_analysis = mine_text_themes(source, roles["text"])
    profiles = clustering["profiles"]
    descriptions = []
    for _, row in profiles.iterrows():
        means = [
            f"{column}: {row[column]:,.2f}"
            for column in numeric_columns[:3]
            if column in row and pd.notna(row[column])
        ]
        descriptions.append(
            f"{row['Cluster_Label']} covers {int(row['Rows']):,} records"
            + (f"; above/below average on {', '.join(means)}." if means else ".")
        )
    return {
        "data": enriched,
        "source": source,
        "domain": classify_domain(source, roles),
        "roles": roles,
        "metrics": metrics,
        "profiles": profiles,
        "cluster_features": clustering["features"],
        "silhouette": clustering["silhouette"],
        "projection": clustering["projection"],
        "cluster_descriptions": descriptions,
        "anomalies": enriched.loc[enriched["Anomaly_Flag"]].copy(),
        "text": text_analysis,
    }


def summarize_for_copilot(result: dict[str, Any], max_groups: int = 5) -> dict[str, Any]:
    data = result["data"]
    group_summary = {}
    for dimension in result["roles"]["categorical"][:3]:
        if data[dimension].nunique() > 1 and result["roles"]["numeric"]:
            metric = result["roles"]["numeric"][0]
            grouped = data.groupby(dimension, dropna=False)[metric].agg(["count", "mean", "sum"])
            group_summary[dimension] = [
                {
                    "group": str(index),
                    "count": int(row["count"]),
                    "mean": round(float(row["mean"]), 3),
                    "sum": round(float(row["sum"]), 3),
                }
                for index, row in grouped.nlargest(max_groups, "sum").iterrows()
            ]
    return {
        "domain": result["domain"],
        "rows": int(len(data)),
        "columns": list(map(str, data.columns)),
        "numeric_metrics": result["metrics"],
        "group_breakdowns": group_summary,
        "cluster_profiles": result["profiles"].to_dict(orient="records"),
        "anomalies": int(result["data"]["Anomaly_Flag"].sum()),
        "keywords": result["text"]["keywords"].head(10).to_dict(orient="records"),
    }


def local_answer(prompt: str, summary: dict[str, Any]) -> str:
    query = prompt.casefold()
    metrics = summary["numeric_metrics"]
    if not metrics:
        return (
            f"This {summary['domain']} dataset has {summary['rows']:,} records and "
            f"{len(summary['columns'])} columns, but no numeric measures were detected."
        )
    ranked = sorted(metrics.items(), key=lambda item: item[1]["sum"] or 0, reverse=True)
    if any(word in query for word in ("anomal", "outlier", "unusual")):
        return (
            f"The analysis flagged {summary['anomalies']:,} records as potential anomalies. "
            "Inspect their source values and context before treating them as errors."
        )
    if any(word in query for word in ("cluster", "segment", "group")):
        descriptions = [
            f"- {item['Cluster_Label']}: {item['Rows']} records"
            for item in summary["cluster_profiles"]
        ]
        return "Unsupervised segments in this dataset:\n" + (
            "\n".join(descriptions) if descriptions else "There are too few distinct numeric rows to form clusters."
        )
    if any(word in query for word in ("keyword", "feedback", "comment", "text")):
        terms = summary["keywords"]
        return "Most frequent text themes: " + (
            ", ".join(str(term["Keyword"]) for term in terms)
            if terms else "no usable text themes were detected."
        )
    if any(word in query for word in ("trend", "growth", "change")):
        metric, values = max(
            metrics.items(),
            key=lambda item: abs(item[1]["growth_pct"] or 0),
        )
        growth = values["growth_pct"]
        return (
            f"The largest first-to-last change is {metric}: "
            + (f"{growth:+.1f}%." if growth is not None else "not measurable from an ordered series.")
        )
    metric, values = ranked[0]
    return (
        f"This {summary['domain']} view covers {summary['rows']:,} rows. "
        f"The largest aggregate is {metric} ({values['sum']:,.2f}); its mean is "
        f"{values['mean']:,.2f} and median is {values['median']:,.2f}. "
        f"{summary['anomalies']:,} potential anomalies were flagged. "
        "These are descriptive signals, not causal findings."
    )

