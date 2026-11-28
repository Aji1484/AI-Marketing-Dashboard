# Enterprise Digital Marketing & Social Media AI Analytics Workbench

An executive-oriented portfolio application for exploring social campaign
performance, segmenting campaigns, reviewing anomalies, mining customer
feedback, and testing campaign scenarios. The application is built with Python
and Streamlit; no separate frontend build step is required.

## Business problem

Marketing leaders need to compare channel efficiency without losing sight of
volume, customer acquisition cost, audience fit, or customer sentiment. This
workbench brings those views together in a reproducible analysis workflow. It
helps an analyst answer questions such as:

- Which platform and audience combinations generate stronger returns?
- Where are spend and conversion inefficiencies appearing in the funnel?
- Which campaigns behave like high-value segments, and which deserve review?
- What recurring themes appear in positive and negative customer comments?
- How do campaign inputs relate to the likelihood of above-median conversion?
- What might happen if a fixed budget were allocated differently by platform?

The included data is synthetic and designed for demonstration and learning. It
is not a representation of any real company, customer, or campaign.

## Project layout

```text
.
├── .streamlit/
│   └── config.toml
├── app.py
├── database.py
├── data_mining.py
├── generate_sample_data.py
├── model.py
├── universal_engine.py
├── README.md
├── requirements.txt
└── social_media_marketing_data.csv
```

### Module responsibilities

- `generate_sample_data.py` creates a reproducible 1,000-row dataset with
  seasonal spend, platform and campaign effects, correlated funnel outcomes,
  sentiment-tagged comments, and a small set of extreme observations.
- `model.py` validates the source schema, engineers business KPIs, trains the
  campaign-conversion and sentiment models, and exposes domain-neutral column
  role inference and numeric coercion.
- `database.py` stores named analysis workspaces, datasets, currencies, filters,
  and column mappings in a local SQLite database (`workbench.sqlite3`), with
  portable JSON backup and restore support.
- `data_mining.py` contains scaled K-Means segmentation, CPA/ROAS outlier
  detection, numeric-table clustering, Isolation Forest anomaly detection,
  and TF-IDF keyword extraction.
- `universal_engine.py` profiles arbitrary table/document datasets, classifies
  likely domains, calculates numeric summaries, clusters, anomaly scores, and
  text themes without requiring marketing-specific columns.
- `app.py` provides the interactive seven-tab Streamlit analyst experience,
  flexible multi-format ingestion, currency display, workspace management,
  and AI co-pilot.
- `.streamlit/config.toml` applies the executive navy and slate theme; Plotly
  charts use a distinct multi-color palette.

## Source data dictionary

The supplied CSV contains 14 source columns:

| Column | Meaning |
|---|---|
| `Campaign_ID` | Unique synthetic campaign observation ID |
| `Date` | Observation date during 2024 |
| `Platform` | Instagram, LinkedIn, YouTube, or X |
| `Campaign_Type` | Brand Awareness, Lead Generation, Retargeting, Product Launch, or Influencer |
| `Target_Audience` | Gen Z, Millennials, Gen X, or B2B Decision Makers |
| `Region` | North America, Europe, APAC, or LATAM |
| `Impressions` | Ad exposures |
| `Clicks` | Click-through events |
| `Engagement_Count` | Aggregate social engagement events |
| `Ad_Spend` | Campaign investment in dollars |
| `Conversions` | Attributed conversion events |
| `Revenue` | Attributed revenue in dollars |
| `Customer_Comment` | Synthetic customer feedback text |
| `Actual_Sentiment` | Synthetic Positive, Neutral, or Negative training label |

CSV, Excel, Word, PowerPoint, and plain-text uploads are supported. Embedded
document tables are read as tabular input; documents without tables are
analyzed as customer-comment text. Custom tabular uploads may use aliases such
as `spend`, `cost`, or `budget`
for `Ad_Spend`; `views` or `reach` for `Impressions`; `sales`, `purchases`, or
`leads` for `Conversions`; `channel`, `source`, or `network` for `Platform`;
and `comment`, `review`, `text`, or `feedback` for `Customer_Comment`. The
headers are mapped automatically without a manual confirmation step. Marketing
datasets receive conservative defaults for missing canonical fields, including
generated IDs and dates, `General` categories, engagements estimated as clicks
× 1.8, spend estimated as clicks × 1.5 when absent, conversions estimated as
clicks × 5%, and revenue estimated as conversions × 100. Other domains are
profiled directly from their detected numeric, categorical, date, and text
columns rather than being forced into a marketing schema.

The dashboard opens directly without a login. The **Workspace / Project
Manager** starts with a protected `Default Sample Study` and supports creating,
switching, renaming, and deleting independent projects. A workspace keeps its
dataset, currency, filters, and mapping in SQLite. Uploading a dataset only
replaces the active workspace's data for the current session until saved as a
new project. Download a workspace JSON backup to carry the dataset and project
settings across devices; CSV files can also be restored as new workspaces.

The SQLite database is local to the app's filesystem. Deployments with
ephemeral storage need a persistent volume to retain workspaces between
restarts. The app creates a random visitor ID (`sid`) in Streamlit session
state. It uses and updates the URL `sid` only when the URL already contains
one; opening the base URL in a new tab creates a fresh isolated session.
Sharing a URL that already contains `sid` shares access to that visitor's
workspaces, so treat it like a private access link.

The currency selector converts display values using fixed illustrative
exchange rates relative to USD. It is not a live foreign-exchange service;
underlying model inputs remain in USD.

## KPI definitions

The dashboard derives these campaign-level fields in `model.py`. A zero
denominator returns zero for rate/efficiency metrics, except CPA/CAC, which is
left missing when there are no conversions.

| KPI | Formula | Interpretation |
|---|---|---|
| CTR (%) | `Clicks / Impressions × 100` | Share of impressions generating clicks |
| Conversion Rate (%) | `Conversions / Clicks × 100` | Share of clicks converting |
| CPC | `Ad Spend / Clicks` | Spend per click |
| CPA/CAC | `Ad Spend / Conversions` | Spend per attributed conversion |
| ROAS | `Revenue / Ad Spend` | Revenue generated per dollar of ad spend |
| ROI (%) | `(Revenue − Ad Spend) / Ad Spend × 100` | Return after subtracting ad spend |

The headline CAC is computed from total spend divided by total conversions,
while campaign-level CPA/CAC is calculated per row. ROAS and ROI do not
include non-media costs, attribution adjustments, or lifetime value.

## Analytics and modeling methods

### Campaign segmentation

Campaign metrics are standardized with `StandardScaler` and grouped using
K-Means. Analysts can choose between 2 and 6 clusters. A silhouette score is
reported as a separation diagnostic; it is not proof that the clusters are
stable or economically meaningful. Cluster profiles include average spend,
CTR, CAC, ROI, revenue, and the most common platform. For four clusters, the
business-facing labels are ranked using a composite of ROI, CAC, and revenue;
other values of *k* receive neutral segment names. A two-component PCA
projection supports visual inspection.

### Statistical anomaly detection

High CPA/CAC observations are surfaced as potential budget leaks and unusually
high ROAS observations as potential viral winners. Because these ratios are
typically right-skewed, the detector evaluates `log1p`-transformed values and
combines a positive Z-score threshold (controlled in the sidebar) with the
conventional 1.5-IQR fence. These are review flags, not automatic data
corrections: campaigns can be legitimately unusual, and IQR flags can persist
regardless of the selected Z-score threshold.

### Text mining

Positive and negative customer comments are analyzed separately using
unigram/bigram TF-IDF. The charts rank terms by mean TF-IDF weight. This
highlights recurring language but does not establish causality or capture
context, sarcasm, or multi-language meaning.

### Conversion prediction and validation

A Random Forest classifier uses impressions, clicks, spend, platform, campaign
type, audience, and region to predict whether the campaign conversion rate is
at or above the source-data median. It excludes revenue and conversions from
the feature set to avoid directly leaking the outcome into prediction.

The reported accuracy and ROC-AUC are calculated on a reproducible random
75/25 holdout (stratified when class counts allow it). Feature importance is
the fitted Random Forest impurity-based importance and should be treated as
associational rather than causal. For a production deployment, use
time-aware/group-aware validation, calibration, class-specific metrics,
monitoring, and a documented attribution policy.

The sentiment analyzer is a TF-IDF plus Logistic Regression classifier fitted
to the dataset's `Actual_Sentiment` labels. Its displayed confidence is the
model's predicted class probability, not a guarantee of correctness. The
influential-word explanation displays matched terms weighted by the predicted
class coefficients.

### Budget scenario

The what-if panel normalizes the four entered platform shares to 100%, holds
the selected-view total spend fixed, and applies each platform's historical
revenue/spend and conversions/spend ratios. It is a transparent, static
scenario—not a causal forecast—and assumes historical efficiency remains
constant at the new allocation.

## Dashboard guide

1. **Executive Overview** — headline KPIs with prior-period deltas, weekly
   spend/revenue/conversion trends, platform comparison, spend hierarchy, and
   dynamic strategic recommendations.
2. **Funnel & Channel Analytics** — impressions-to-conversion funnel, spend/ROI
   quadrants, CPA distribution, and platform/audience ROI heatmap.
3. **Data Mining Studio** — configurable K-Means, PCA view, profile table,
   KPI correlation heatmap, anomaly review, and positive/negative keyword bars.
4. **AI & What-If Simulator** — model validation and feature importance, live
   sentiment analysis, conversion scoring, and platform budget scenario.
5. **Data Explorer & Audit** — searchable, filtered data with engineered and
   mined fields plus descriptive statistics.
6. **AI Analyst Co-Pilot** — quick executive prompts and chat grounded in
   filtered aggregates; uses local Demo Mode when no Gemini key is supplied.
7. **About & Credits** — project overview, analytics methodology, technology
   stack, and developer credit.

Sidebar filters apply to dashboard analyses and the CSV export. The export
includes the filtered source rows, engineered KPIs, four-cluster labels,
conversion prediction and probability, and anomaly flag/type. The clustering
label in the export is generated with the default four-cluster solution.

## Run locally

Use Python 3.10 or newer. From the project directory:

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python generate_sample_data.py
streamlit run app.py
```

If PowerShell prevents environment activation, run the environment's Python
directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe generate_sample_data.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate_sample_data.py
streamlit run app.py
```

The app opens locally at the URL printed by Streamlit (typically
`http://localhost:8501`). A generated CSV is included for immediate use; rerun
the generator to recreate it deterministically.

## Deploy with Streamlit Community Cloud

1. Push the project files, including `requirements.txt` and the generated CSV,
   to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and select
   `app.py` as the entry point.
3. Deploy. The app reads the CSV alongside `app.py`; no secrets or external
   services are required.

For private or production datasets, use access controls and an approved
deployment environment. Do not commit sensitive customer information.

## Limitations and responsible interpretation

- All included records and comments are synthetic; results are for portfolio
  demonstration and should not inform real budget decisions.
- Revenue attribution and conversion definitions are assumed, not validated.
- A campaign-day style sample does not model customer-level treatment effects.
- Correlation, feature importance, clustering, and budget scenarios are
  descriptive/associational, not causal evidence.
- Review anomaly flags with campaign owners before making changes.
- Protect custom-upload data and follow applicable privacy, consent, and
  retention requirements.
