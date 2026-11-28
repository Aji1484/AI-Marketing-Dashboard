"""Marketing KPI engineering and auditable campaign/sentiment models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CAMPAIGN_NUMERIC_FEATURES = ["Impressions", "Clicks", "Ad_Spend"]
CAMPAIGN_CATEGORICAL_FEATURES = [
    "Platform",
    "Campaign_Type",
    "Target_Audience",
    "Region",
]
REQUIRED_COLUMNS = [
    "Campaign_ID",
    "Date",
    "Platform",
    "Campaign_Type",
    "Target_Audience",
    "Region",
    "Impressions",
    "Clicks",
    "Engagement_Count",
    "Ad_Spend",
    "Conversions",
    "Revenue",
    "Customer_Comment",
    "Actual_Sentiment",
]

COLUMN_ALIASES = {
    "Campaign_ID": ["campaign id", "campaign", "campaign name", "ad id", "id"],
    "Date": ["date", "day", "timestamp", "created at", "campaign date"],
    "Platform": ["platform", "channel", "source", "network", "publisher", "medium"],
    "Campaign_Type": ["campaign type", "type", "objective", "campaign objective"],
    "Target_Audience": ["target audience", "audience", "segment", "customer segment"],
    "Region": ["region", "market", "country", "geography", "location"],
    "Impressions": ["impressions", "impression", "views", "reach", "ad views"],
    "Clicks": ["clicks", "click", "link clicks", "visits", "sessions"],
    "Engagement_Count": ["engagement count", "engagements", "interactions", "likes"],
    "Ad_Spend": ["ad spend", "spend", "cost", "budget", "media cost", "amount spent"],
    "Conversions": ["conversions", "conversion", "sales", "purchases", "leads", "orders"],
    "Revenue": ["revenue", "sales revenue", "order value", "value", "gmv"],
    "Customer_Comment": ["customer comment", "comment", "review", "text", "feedback"],
    "Actual_Sentiment": ["actual sentiment", "sentiment", "sentiment label", "review sentiment"],
}

TEXT_COLUMN_HINTS = (
    "comment", "review", "feedback", "description", "message", "notes",
    "response", "email body", "free text", "narrative", "reason",
)


def normalize_numeric_series(series: pd.Series) -> pd.Series:
    """Parse common numeric strings without turning identifiers into measures."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    cleaned = (
        series.astype("string")
        .str.replace(r"[$€£₹¥,%\s]", "", regex=True)
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce").replace([np.inf, -np.inf], np.nan)


def infer_column_roles(data: pd.DataFrame) -> dict[str, list[str]]:
    """Infer numeric measures, categorical dimensions, dates, and free text."""
    roles: dict[str, list[str]] = {
        "numeric": [],
        "categorical": [],
        "date": [],
        "text": [],
        "identifier": [],
    }
    for column in data.columns:
        name = str(column)
        normalized = _normalized_header(name)
        values = data[column]
        if (
            pd.api.types.is_datetime64_any_dtype(values)
            or any(token in normalized for token in ("date", "time", "timestamp", "month", "year"))
        ):
            parsed_dates = pd.to_datetime(values, errors="coerce")
            if len(values) and parsed_dates.notna().mean() >= 0.65:
                roles["date"].append(name)
                continue
        is_identifier = any(
            token in normalized for token in ("id", "uuid", "zipcode", "postalcode", "phone")
        )
        if is_identifier:
            roles["identifier"].append(name)
            continue
        numeric = normalize_numeric_series(values)
        if len(values) and numeric.notna().mean() >= 0.75 and numeric.nunique(dropna=True) > 1:
            roles["numeric"].append(name)
            continue
        lowered = name.casefold().replace("_", " ")
        strings = values.dropna().astype(str)
        average_length = float(strings.str.len().mean()) if not strings.empty else 0
        text_hint = any(hint in lowered for hint in TEXT_COLUMN_HINTS)
        if text_hint or average_length >= 45:
            roles["text"].append(name)
            continue
        if values.nunique(dropna=True) <= min(100, max(20, len(values) * 0.5)):
            roles["categorical"].append(name)
    return roles


def _normalized_header(value: object) -> str:
    return "".join(character for character in str(value).casefold() if character.isalnum())


def suggest_column_mapping(data: pd.DataFrame) -> dict[str, str | None]:
    """Suggest one-to-one canonical mappings using normalized headers and aliases."""
    headers = list(data.columns)
    normalized_headers = {_normalized_header(header): header for header in headers}
    aliases = {
        canonical: {_normalized_header(canonical), *(_normalized_header(alias) for alias in variants)}
        for canonical, variants in COLUMN_ALIASES.items()
    }
    mapping: dict[str, str | None] = {}
    used: set[str] = set()
    for canonical in REQUIRED_COLUMNS:
        selected = next(
            (
                normalized_headers[alias]
                for alias in aliases[canonical]
                if alias in normalized_headers
                and normalized_headers[alias] not in used
            ),
            None,
        )
        mapping[canonical] = selected
        if selected is not None:
            used.add(selected)
    return mapping


def normalize_campaign_data(
    data: pd.DataFrame,
    mapping: dict[str, str | None] | None = None,
) -> tuple[pd.DataFrame, dict[str, bool]]:
    """Map flexible CSV columns to the stable internal schema and synthesize gaps."""
    if data.empty:
        raise ValueError("The uploaded dataset contains no rows.")
    mapping = mapping or suggest_column_mapping(data)
    result = pd.DataFrame(index=data.index)
    for canonical in REQUIRED_COLUMNS:
        source = mapping.get(canonical)
        if source is not None and source in data.columns:
            result[canonical] = data[source]

    text_available = (
        mapping.get("Customer_Comment") is not None
        and "Customer_Comment" in result
        and result["Customer_Comment"].fillna("").astype(str).str.strip().ne("").any()
    )
    sentiment_available = (
        mapping.get("Actual_Sentiment") is not None
        and "Actual_Sentiment" in result
        and result["Actual_Sentiment"].fillna("").astype(str).str.strip().ne("").any()
    )

    row_count = len(data)
    if "Campaign_ID" not in result:
        result["Campaign_ID"] = [f"AUTO-{index:06d}" for index in range(1, row_count + 1)]
    if "Date" not in result:
        result["Date"] = pd.date_range(
            end=pd.Timestamp.today().normalize(), periods=row_count, freq="D"
        )
    result["Date"] = pd.to_datetime(result["Date"], errors="coerce")
    invalid_dates = result["Date"].isna()
    if invalid_dates.any():
        fallback_dates = pd.date_range(
            end=pd.Timestamp.today().normalize(), periods=row_count, freq="D"
        )
        result.loc[invalid_dates, "Date"] = fallback_dates[invalid_dates.to_numpy()]

    for column, default in [
        ("Platform", "General"),
        ("Campaign_Type", "General"),
        ("Target_Audience", "General"),
        ("Region", "General"),
    ]:
        if column not in result:
            result[column] = default
        result[column] = result[column].fillna(default).astype(str).replace("", default)

    for column in ["Impressions", "Clicks", "Engagement_Count", "Ad_Spend", "Conversions", "Revenue"]:
        if column in result:
            result[column] = pd.to_numeric(
                result[column].astype(str).str.replace(r"[$€£₹¥,]", "", regex=True),
                errors="coerce",
            )

    if "Clicks" not in result:
        result["Clicks"] = (
            (result["Impressions"].fillna(0) * 0.02).round()
            if "Impressions" in result
            else 0
        )
    result["Clicks"] = result["Clicks"].fillna(0).clip(lower=0)
    if "Impressions" not in result:
        result["Impressions"] = result["Clicks"] * 10
    result["Impressions"] = result["Impressions"].fillna(0).clip(lower=0)
    if "Engagement_Count" not in result:
        result["Engagement_Count"] = result["Clicks"] * 1.8
    result["Engagement_Count"] = result["Engagement_Count"].fillna(
        result["Clicks"] * 1.8
    ).clip(lower=0)
    if "Ad_Spend" not in result:
        result["Ad_Spend"] = result["Clicks"] * 1.5
    result["Ad_Spend"] = result["Ad_Spend"].fillna(
        result["Clicks"] * 1.5
    ).clip(lower=0)
    if "Conversions" not in result:
        result["Conversions"] = (result["Clicks"] * 0.05).round()
    result["Conversions"] = result["Conversions"].fillna(
        (result["Clicks"] * 0.05).round()
    ).clip(lower=0)
    if "Revenue" not in result:
        result["Revenue"] = result["Conversions"] * 100
    result["Revenue"] = result["Revenue"].fillna(
        result["Conversions"] * 100
    ).clip(lower=0)
    if "Customer_Comment" not in result:
        result["Customer_Comment"] = ""
    result["Customer_Comment"] = result["Customer_Comment"].fillna("").astype(str)
    if "Actual_Sentiment" not in result:
        result["Actual_Sentiment"] = "Unknown"
    result["Actual_Sentiment"] = (
        result["Actual_Sentiment"].fillna("Unknown").astype(str).replace("", "Unknown")
    )
    result["Campaign_ID"] = result["Campaign_ID"].fillna("").astype(str)
    blank_ids = result["Campaign_ID"].str.strip().eq("")
    result.loc[blank_ids, "Campaign_ID"] = [
        f"AUTO-{index:06d}" for index in range(1, blank_ids.sum() + 1)
    ]

    for column in ["Impressions", "Clicks", "Engagement_Count", "Ad_Spend", "Conversions", "Revenue"]:
        result[column] = result[column].replace([np.inf, -np.inf], np.nan).fillna(0)
    result["Date"] = pd.to_datetime(result["Date"])
    result = result[REQUIRED_COLUMNS].reset_index(drop=True)
    return result, {
        "text_available": bool(text_available),
        "sentiment_available": bool(sentiment_available),
    }


def validate_schema(data: pd.DataFrame) -> list[str]:
    """Return warnings only; normalize_campaign_data supplies optional fields."""
    mapping = suggest_column_mapping(data)
    return [
        f"No recognized {column.replace('_', ' ').lower()} column; a sensible default will be generated."
        for column in ["Ad_Spend", "Impressions", "Clicks"]
        if mapping.get(column) is None
    ]


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add standard marketing efficiency KPIs with safe zero-denominator handling."""
    result = data.copy()
    impressions = pd.to_numeric(result["Impressions"], errors="coerce").fillna(0)
    clicks = pd.to_numeric(result["Clicks"], errors="coerce").fillna(0)
    conversions = pd.to_numeric(result["Conversions"], errors="coerce").fillna(0)
    spend = pd.to_numeric(result["Ad_Spend"], errors="coerce").fillna(0)
    revenue = pd.to_numeric(result["Revenue"], errors="coerce").fillna(0)
    result["CTR (%)"] = np.where(impressions > 0, clicks / impressions * 100, 0)
    result["Conversion_Rate (%)"] = np.where(clicks > 0, conversions / clicks * 100, 0)
    result["CPC"] = np.where(clicks > 0, spend / clicks, 0)
    result["CPA/CAC"] = np.where(conversions > 0, spend / conversions, np.nan)
    result["ROAS"] = np.where(spend > 0, revenue / spend, 0)
    result["ROI (%)"] = np.where(spend > 0, (revenue - spend) / spend * 100, 0)
    return result.replace([np.inf, -np.inf], np.nan)


@dataclass
class ConversionModel:
    pipeline: Pipeline
    metrics: dict[str, float]
    feature_importance: pd.DataFrame
    positive_rate_threshold: float


def train_conversion_model(data: pd.DataFrame, random_state: int = 42) -> ConversionModel:
    """Train and holdout-validate a random-forest high-conversion classifier."""
    required = CAMPAIGN_NUMERIC_FEATURES + CAMPAIGN_CATEGORICAL_FEATURES + ["Conversions"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Conversion model is missing columns: {', '.join(missing)}")
    frame = data[required].copy()
    frame["Conversion_Rate_Target"] = np.divide(
        pd.to_numeric(frame["Conversions"], errors="coerce").fillna(0),
        pd.to_numeric(frame["Clicks"], errors="coerce").fillna(0),
        out=np.zeros(len(frame), dtype=float),
        where=pd.to_numeric(frame["Clicks"], errors="coerce").fillna(0).to_numpy() > 0,
    )
    threshold = float(frame["Conversion_Rate_Target"].median())
    target = (frame["Conversion_Rate_Target"] >= threshold).astype(int)
    features = frame[CAMPAIGN_NUMERIC_FEATURES + CAMPAIGN_CATEGORICAL_FEATURES].copy()
    for column in CAMPAIGN_NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")
        features[column] = features[column].fillna(features[column].median()).fillna(0)
    for column in CAMPAIGN_CATEGORICAL_FEATURES:
        features[column] = features[column].fillna("Unknown").astype(str)

    preprocessor = ColumnTransformer(
        [
            ("numeric", "passthrough", CAMPAIGN_NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CAMPAIGN_CATEGORICAL_FEATURES,
            ),
        ]
    )
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=180,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    if len(frame) < 10 or target.nunique() < 2:
        raise ValueError("At least 10 rows and both conversion classes are needed to train.")
    stratify = target if target.value_counts().min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=random_state,
        stratify=stratify,
    )
    pipeline.fit(x_train, y_train)
    predicted = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    metrics = {"accuracy": float(accuracy_score(y_test, predicted))}
    metrics["roc_auc"] = (
        float(roc_auc_score(y_test, probabilities))
        if y_test.nunique() == 2
        else float("nan")
    )
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importance = pipeline.named_steps["classifier"].feature_importances_
    feature_importance = (
        pd.DataFrame({"Feature": names, "Importance": importance})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    return ConversionModel(pipeline, metrics, feature_importance, threshold)


def predict_conversion(
    model: ConversionModel, records: pd.DataFrame
) -> pd.DataFrame:
    """Return human-readable predicted class and high-conversion probability."""
    features = records[
        CAMPAIGN_NUMERIC_FEATURES + CAMPAIGN_CATEGORICAL_FEATURES
    ].copy()
    for column in CAMPAIGN_NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce").fillna(0)
    for column in CAMPAIGN_CATEGORICAL_FEATURES:
        features[column] = features[column].fillna("Unknown").astype(str)
    probabilities = model.pipeline.predict_proba(features)[:, 1]
    return pd.DataFrame(
        {
            "Predicted_Conversion": np.where(probabilities >= 0.5, "High", "Low"),
            "High_Conversion_Probability": probabilities,
        },
        index=records.index,
    )


@dataclass
class SentimentModel:
    pipeline: Pipeline
    classes: np.ndarray


def train_sentiment_model(data: pd.DataFrame) -> SentimentModel:
    """Fit a TF-IDF/logistic-regression sentiment model on labeled comments."""
    frame = data[["Customer_Comment", "Actual_Sentiment"]].dropna()
    frame = frame[frame["Customer_Comment"].astype(str).str.strip().ne("")]
    if len(frame) < 6 or frame["Actual_Sentiment"].nunique() < 2:
        raise ValueError("At least 6 labeled comments across 2+ sentiments are required.")
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=5_000,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1_000, class_weight="balanced")),
        ]
    )
    pipeline.fit(frame["Customer_Comment"].astype(str), frame["Actual_Sentiment"])
    return SentimentModel(pipeline, pipeline.named_steps["classifier"].classes_)


def predict_sentiment(
    model: SentimentModel, text: str, top_words: int = 5
) -> tuple[str, float, list[str]]:
    """Predict sentiment, confidence, and terms most associated with that class."""
    probabilities = model.pipeline.predict_proba([text])[0]
    class_index = int(np.argmax(probabilities))
    sentiment = str(model.classes[class_index])
    confidence = float(probabilities[class_index])
    vectorizer = model.pipeline.named_steps["tfidf"]
    classifier = model.pipeline.named_steps["classifier"]
    vector = vectorizer.transform([text])
    feature_names = vectorizer.get_feature_names_out()
    active = vector.indices
    if classifier.coef_.shape[0] == 1:
        weights = classifier.coef_[0]
        signed = weights if sentiment == classifier.classes_[1] else -weights
    else:
        signed = classifier.coef_[class_index]
    ranked = sorted(
        active,
        key=lambda index: float(vector[0, index] * signed[index]),
        reverse=True,
    )
    keywords = [
        str(feature_names[index])
        for index in ranked[:top_words]
        if vector[0, index] > 0
    ]
    return sentiment, confidence, keywords
