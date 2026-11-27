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


def validate_schema(data: pd.DataFrame) -> list[str]:
    """Return user-readable schema issues; an empty list means the file is usable."""
    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    errors = [f"Missing required column: {column}" for column in missing]
    if "Date" in data.columns and not pd.to_datetime(data["Date"], errors="coerce").notna().any():
        errors.append("Date must contain at least one valid date.")
    for column in [
        "Impressions",
        "Clicks",
        "Engagement_Count",
        "Ad_Spend",
        "Conversions",
        "Revenue",
    ]:
        if column in data.columns and not pd.to_numeric(data[column], errors="coerce").notna().any():
            errors.append(f"{column} must contain at least one numeric value.")
    return errors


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
