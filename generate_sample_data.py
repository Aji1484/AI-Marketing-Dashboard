"""Generate a reproducible, synthetic social media marketing dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd

RANDOM_SEED = 42
ROW_COUNT = 1_000
OUTPUT_FILE = "social_media_marketing_data.csv"

PLATFORMS = ["Instagram", "LinkedIn", "YouTube", "X"]
CAMPAIGN_TYPES = [
    "Brand Awareness",
    "Lead Generation",
    "Retargeting",
    "Product Launch",
    "Influencer",
]
AUDIENCES = ["Gen Z", "Millennials", "Gen X", "B2B Decision Makers"]
REGIONS = ["North America", "Europe", "APAC", "LATAM"]

COMMENT_BANK = {
    "Positive": [
        "Love the easy setup and helpful support",
        "Great quality and excellent value for money",
        "The new features save our team time",
        "Fast delivery and a simple experience",
        "Helpful product with reliable results",
        "Amazing design and very easy to use",
        "Excellent service, the team is responsive",
        "Works perfectly and the quality is outstanding",
    ],
    "Neutral": [
        "The product arrived and works as described",
        "I am still comparing the available plans",
        "The update includes a few new features",
        "Setup took a little time but was manageable",
        "The service is available in my region",
        "I have used the product for a few weeks",
    ],
    "Negative": [
        "Confusing setup and difficult onboarding",
        "Slow support and delayed response",
        "Too expensive for the limited features",
        "The app crashes and has performance issues",
        "Poor delivery updates and a frustrating process",
        "Missing features make the workflow difficult",
        "Unexpected fees and unclear pricing",
        "Hard to use and the documentation is confusing",
    ],
}


def generate_dataset(row_count: int = ROW_COUNT, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create correlated, seasonal campaign observations with occasional outliers."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=366, freq="D")
    date_values = rng.choice(dates, size=row_count, replace=True)
    platforms = rng.choice(PLATFORMS, row_count, p=[0.34, 0.22, 0.24, 0.20])
    campaign_types = rng.choice(
        CAMPAIGN_TYPES, row_count, p=[0.24, 0.25, 0.19, 0.17, 0.15]
    )
    audiences = rng.choice(
        AUDIENCES, row_count, p=[0.27, 0.34, 0.18, 0.21]
    )
    regions = rng.choice(REGIONS, row_count, p=[0.39, 0.27, 0.23, 0.11])

    platform_spend_factor = pd.Series(platforms).map(
        {"Instagram": 1.0, "LinkedIn": 1.42, "YouTube": 1.2, "X": 0.88}
    ).to_numpy()
    platform_ctr = pd.Series(platforms).map(
        {"Instagram": 0.034, "LinkedIn": 0.026, "YouTube": 0.029, "X": 0.031}
    ).to_numpy()
    campaign_conversion_factor = pd.Series(campaign_types).map(
        {
            "Brand Awareness": 0.72,
            "Lead Generation": 1.38,
            "Retargeting": 1.72,
            "Product Launch": 1.12,
            "Influencer": 0.92,
        }
    ).to_numpy()
    audience_conversion_factor = pd.Series(audiences).map(
        {
            "Gen Z": 0.86,
            "Millennials": 1.08,
            "Gen X": 1.02,
            "B2B Decision Makers": 1.27,
        }
    ).to_numpy()
    month = pd.DatetimeIndex(date_values).month.to_numpy()
    seasonal_factor = 1.0 + 0.18 * np.sin(2 * np.pi * (month - 1) / 12)

    spend = rng.lognormal(mean=6.0, sigma=0.55, size=row_count) * platform_spend_factor
    spend *= seasonal_factor
    impressions = rng.lognormal(mean=8.8, sigma=0.72, size=row_count).astype(int)
    impressions = np.maximum(500, impressions)
    ctr = np.clip(rng.normal(platform_ctr, 0.009), 0.004, 0.095)
    clicks = np.maximum(1, rng.binomial(impressions, ctr))

    engagement_rate = np.clip(
        rng.normal(0.13, 0.055, row_count)
        + np.where(np.isin(platforms, ["Instagram", "YouTube"]), 0.035, 0),
        0.025,
        0.48,
    )
    engagement_count = np.maximum(
        clicks, rng.binomial(impressions, engagement_rate)
    )
    conversion_rate = np.clip(
        rng.normal(0.06, 0.03, row_count)
        * campaign_conversion_factor
        * audience_conversion_factor,
        0.012,
        0.62,
    )
    conversions = rng.binomial(clicks, conversion_rate)
    conversions = np.maximum(conversions, rng.binomial(clicks, 0.015))

    average_order_value = rng.normal(118, 34, row_count)
    average_order_value += np.where(audiences == "B2B Decision Makers", 105, 0)
    average_order_value += np.where(
        np.isin(campaign_types, ["Product Launch", "Retargeting"]), 20, 0
    )
    revenue = np.maximum(0, conversions * np.maximum(24, average_order_value))

    sentiment_probability = np.clip(
        0.48
        + np.where(campaign_types == "Retargeting", 0.06, 0)
        - np.where(campaign_types == "Brand Awareness", 0.035, 0),
        0.25,
        0.72,
    )
    sentiment = rng.choice(
        ["Positive", "Neutral", "Negative"],
        row_count,
        p=[
            sentiment_probability.mean() * 0.61,
            0.24,
            1 - sentiment_probability.mean() * 0.61 - 0.24,
        ],
    )
    comments = [
        rng.choice(COMMENT_BANK[label]) for label in sentiment
    ]

    # A small number of intentionally extreme observations mimic real campaign spikes.
    outlier_count = min(row_count, max(1, row_count // 80))
    outlier_indices = rng.choice(row_count, size=outlier_count, replace=False)
    for index in outlier_indices[: len(outlier_indices) // 2]:
        revenue[index] *= rng.uniform(4.0, 9.0)
    for index in outlier_indices[len(outlier_indices) // 2 :]:
        spend[index] *= rng.uniform(3.0, 6.0)

    data = pd.DataFrame(
        {
            "Campaign_ID": [f"CMP-{i:05d}" for i in range(1, row_count + 1)],
            "Date": pd.to_datetime(date_values).strftime("%Y-%m-%d"),
            "Platform": platforms,
            "Campaign_Type": campaign_types,
            "Target_Audience": audiences,
            "Region": regions,
            "Impressions": impressions,
            "Clicks": clicks,
            "Engagement_Count": engagement_count,
            "Ad_Spend": np.round(spend, 2),
            "Conversions": conversions,
            "Revenue": np.round(revenue, 2),
            "Customer_Comment": comments,
            "Actual_Sentiment": sentiment,
        }
    )
    return data.sort_values("Date").reset_index(drop=True)


if __name__ == "__main__":
    dataset = generate_dataset()
    dataset.to_csv(OUTPUT_FILE, index=False)
    print(f"Generated {len(dataset):,} rows at {OUTPUT_FILE}")
