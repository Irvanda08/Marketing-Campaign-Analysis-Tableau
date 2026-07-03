# Marketing Campaign Performance Analysis: Python & Tableau 📢📊

![Project Status](https://img.shields.io/badge/Status-Completed-success)
![Tools](https://img.shields.io/badge/Tools-Python%20%7C%20Tableau-blue)
![Domain](https://img.shields.io/badge/Domain-Marketing%20Analytics-green)

---

Tableau Public : https://public.tableau.com/app/profile/irvanda.nugroho/viz/BenedictusIrvandaNugroho-MarketingAnalysis/Dashboard1

Slides         : https://canva.link/4uncdd1mwe7a9cx

## 📌 Business Overview & Problem Statement

Companies allocate marketing budgets across many channels and campaign types, but without data-driven evaluation it's difficult to know which combination is actually efficient. Industry reports from Rakuten Marketing/eMarketer (2024) and Epitomise Research show that **26% of marketing budget is wasted on the wrong channel**, and up to **60% of budget can be wasted due to allocation without data**.

This project uses **Python** (data cleaning, statistical testing, EDA) and **Tableau** (interactive dashboarding) to audit the performance of 100,000 marketing campaign records — evaluating channel efficiency, funnel drop-off patterns, and audience characteristics to produce a more targeted budget allocation recommendation.

> **"Which marketing channels, campaign types, and audience segments deliver the best return on investment, and where in the customer journey is the biggest opportunity for improvement?"**

---

## 🗂️ Repository Structure

```
marketing-campaign-performance-analysis
│
├── README.md                                  # Main project documentation
├── notebook/
│   └── assignment_fixed.ipynb                 # Full Python script (cleaning, testing, EDA, feature engineering)
├── data/
│   └── marketing_campaign_dataset.csv          # Raw dataset (100,000 rows)
├── output/
│   └── marketing_cleaned.csv                   # Cleaned & feature-engineered dataset
└── report/
    └── Marketing_Campaign_Performance_Analysis.pdf   # Full presentation deck (Tableau dashboards + insights)
```

---

## 🗃️ Dataset & Schema

This project uses **1 table** from a public Kaggle marketing dataset (100,000 rows, 16 columns):

| Column | Description |
|--------|-------------|
| `Campaign_ID` | Unique ID for each marketing campaign |
| `Company` | Company/brand running the campaign |
| `Campaign_Type` | Campaign category (Display, Search, Social Media, Email, Influencer) |
| `Target_Audience` | Targeted audience segment (e.g. Men 18–24) |
| `Duration` | Campaign length in days |
| `Channel_Used` | Marketing channel (Facebook Ads, Instagram, Email, Google Ads, YouTube, Website) |
| `Conversion_Rate` | Percentage of users who converted (purchase, sign-up, etc.) |
| `Acquisition_Cost` | Customer Acquisition Cost (CAC) |
| `ROI` | Return on Investment |
| `Location` | Geographic target (city) |
| `Language` | Campaign language |
| `Clicks` | Total clicks received |
| `Impressions` | Total ad impressions |
| `Engagement_Score` | Combined engagement metric (clicks, comments, shares) |
| `Customer_Segment` | Targeted/engaged customer segment |
| `Date` | Campaign activity date (2021) |

**Key challenge identified:** The dataset is perfectly clean (no missing values, no duplicates, no IQR outliers) and uniformly distributed across all categorical and numeric fields — confirmed via D'Agostino-Pearson and Shapiro-Wilk normality tests. This meant correlation analysis between raw numeric/encoded variables showed **near-zero linear relationships**, so the analysis shifted focus toward category-level aggregation (channel, campaign type, funnel stage, audience segment) rather than linear correlation, which is where the meaningful business signal was found.

---

## 💻 Tech Stack & Analysis Pipeline

Data cleaning and statistical analysis were performed in **Python** (Pandas, NumPy, Matplotlib, Seaborn, SciPy, Scikit-learn), and the final interactive dashboards were built in **Tableau**.

### 1. Data Understanding & Cleaning

**Initial Inspection:**
```python
df = pd.read_csv('marketing_campaign_dataset.csv')
df.info()
df.describe()
df.duplicated().sum()          # Result: 0 duplicates
(df.isnull().sum() / len(df)) * 100   # Result: 0% missing values across all columns
```

**Outlier Detection (IQR Method):**
```python
num_cols = ['Conversion_Rate', 'Acquisition_Cost', 'ROI', 'Clicks', 'Impressions', 'Engagement_Score']
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
# Result: 0 outliers detected in all numeric columns
```

### 2. Data Preprocessing

**Type Conversion & Cleaning:**
```python
# Convert Date to proper datetime
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# Clean Duration column (remove text, convert to integer)
if df['Duration'].dtype == 'object':
    df['Duration'] = df['Duration'].str.replace(' days', '').astype(int)
```

**Feature Engineering (Splitting Target Audience):**
```python
def extract_gender(audience):
    if audience == 'All Ages':
        return 'All'
    return audience.split(' ')[0]   # Men / Women

def extract_age(audience):
    if audience == 'All Ages':
        return 'All Ages'
    return audience.split(' ')[1]   # 18-24, 25-34, 35-44

df['Gender'] = df['Target_Audience'].apply(extract_gender)
df['Age_Category'] = df['Target_Audience'].apply(extract_age)
```

**Calculated Metrics:**
```python
# Click-Through Rate (CTR) -> measures ad appeal
df['CTR'] = df['Clicks'] / df['Impressions']

# Cost per Click (CPC) -> measures cost efficiency per click
df['CPC'] = df['Acquisition_Cost'] / df['Clicks']
```

### 3. Statistical Testing

**Normality Testing (D'Agostino-Pearson & Shapiro-Wilk):**
```python
from scipy.stats import normaltest, shapiro

# D'Agostino-Pearson (full dataset, n > 5000)
for col in num_cols:
    statistic, p_value = normaltest(df[col].dropna())

# Shapiro-Wilk (5,000-row random sample, per library limitation)
for col in num_cols:
    sample_data = df[col].sample(5000, random_state=42)
    stat, p_value = shapiro(sample_data)
```
**Hypothesis:** H₀: data follows a normal distribution. H₁: data does not follow a normal distribution — rejected at p ≤ 0.05.
**Result:** Data distribution is uniform, not normal, across all numeric columns.

### 4. Correlation & Encoding

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
cat_cols_to_encode = [
    'Company', 'Campaign_Type', 'Gender', 'Age_Category', 'Target_Audience',
    'Duration', 'Channel_Used', 'Location', 'Language', 'Customer_Segment'
]
for col in cat_cols_to_encode:
    df[f'{col}_Encoded'] = le.fit_transform(df[col])

full_correlation_matrix = df.corr(numeric_only=True)
```
**Result:** Nearly all correlation values are close to 0, confirming no single variable linearly and strongly drives ROI or Conversion Rate.

### 5. Tableau Dashboards

Two interactive dashboards were built for reusable reporting:

- **Dashboard 1 — Campaign & Channel Performance:** ROI per channel, CAC per channel, monthly ROI trend, CTR per campaign type, with Campaign Type and Channel Used filters.
- **Dashboard 2 — Funnel and Audience Analysis:** Impression → Click → Conversion funnel, funnel breakdown per channel, engagement score per segment, conversion rate per gender and age.

---

## 🔍 Key Insights & Findings

### 1. 📺 YouTube is the Most Cost-Efficient Channel

Email has the highest ROI (5.011) but also the **most expensive CAC ($12,554)**. YouTube ranks second in ROI (5.008) with the **lowest CAC ($12,479)** — a savings of **$75 per acquired customer** compared to Email, making it the best return-per-dollar channel at scale.

| Channel | Avg. ROI | Avg. CAC |
|---------|---------|---------|
| Email | 5,011 | $12,554 |
| YouTube | 5,008 | $12,479 |
| Website | 5,005 | $12,500 |
| Google Ads | 5,005 | $12,538 |
| Facebook | 5,005 | $12,508 |
| Instagram | 4,977 | $12,515 |

### 2. 🖼️ Display Campaigns Drive the Most Clicks

**Display campaigns have the highest CTR at 10.03%**, indicating this format (banner ads shown while browsing) is the most effective at capturing attention in the awareness stage of the funnel. ROI trend across 2021 stayed stable month-to-month, indicating no significant seasonal effect on campaign strategy.

### 3. 🚨 The Real Bottleneck is Post-Click, Not the Ad Itself

Out of **551 million total impressions**, only **54.9 million became clicks** (90% drop-off), and of those clicks only **4.4 million converted** (92% drop-off) — consistently across every channel with no exceptions.

| Funnel Stage | Volume | Drop-off |
|-------------|--------|---------|
| Impression | 551,029,557 | — |
| Click | 54,916,726 | 90% |
| Conversion | 4,395,440 | 92% |

This indicates the issue isn't ad attention — it's what happens after the click. Landing page quality, load speed, offer clarity, and conversion flow are the most critical areas to optimize.

### 4. 🎯 Priority Audience Segments are Identified

**Men 18–24 and Women 35–44 have the highest conversion rate (8.04%)**, despite being at opposite ends of the age spectrum. Women 25–34 has the lowest CR (7.95%), suggesting this group needs more intensive nurturing before converting. By segment, **Outdoor Adventurers has the highest engagement score (5.54)**, while Health & Wellness (5.46) represents an underutilized opportunity for more personalized, educational content.

### 5. 🌍 Location, Language, and Duration Show No Meaningful Impact

ROI variance across 5 cities is only 0.048 (4.974–5.022) — statistically insignificant. The 5 campaign languages and 3 campaign durations (15/30/45/60 days) likewise show no meaningful correlation with ROI or Conversion Rate, confirming that channel, campaign type, and audience targeting are the levers that actually matter in this dataset.

---

## 💡 Strategic Recommendations

**1. Reallocate Budget from Email to YouTube**
Shift a portion of budget from Email to YouTube. Although Email's ROI is marginally higher, YouTube's lower CAC ($12,479 vs $12,554) saves approximately **$75 per acquired customer**, improving efficiency at scale.

**2. Optimize the Post-Click Experience**
Since the largest funnel drop-off (92%) happens after the click, run **A/B testing** on landing pages, page load speed, offer clarity, and checkout/sign-up flow to recover conversions that ads are already successfully attracting.

**3. Prioritize Display Campaigns for Awareness**
With the highest CTR (10.03%), Display campaigns should anchor top-of-funnel awareness efforts, while other formats are optimized for down-funnel conversion.

**4. Narrow Targeting to Priority Segments**
Focus targeting on **Men 18–24** and **Women 35–44** for the highest conversion rate (8.04%), and **Tech Enthusiasts** for the lowest CAC ($12,463) — the best combination of responsiveness and cost efficiency.

**5. Treat Health & Wellness as a Growth Opportunity**
Despite lower current engagement (5.46), this segment isn't proven unviable — it's a candidate for a more personalized, educational content strategy rather than reduced investment.

---

## 🖥️ Dashboard Preview

> Two interactive Tableau dashboards were built to support executive-level decision making.

**Dashboard 1**

<img width="1632" height="773" alt="Screenshot 2026-06-21 223450" src="https://github.com/user-attachments/assets/7cb42f27-f1c8-4a22-96d5-d830e1409ba9" />

**Dashboard 2**

<img width="1632" height="776" alt="Screenshot 2026-06-21 223520" src="https://github.com/user-attachments/assets/c435c074-f3a3-4e41-81b8-8107d9d8f98a" />

---

## 📂 Dataset Information

| Attribute | Detail |
|-----------|--------|
| **Dataset** | Marketing Campaign Performance Dataset |
| **Source** | [Kaggle — Marketing Campaign Dataset](https://www.kaggle.com/) |
| **Year** | Campaign year 2021 |
| **Rows** | 100,000 |
| **Columns** | 16 |
| **Tools** | Python (Pandas, Seaborn, SciPy, Scikit-learn) + Tableau |

---

## 👤 Author

**Benedictus Irvanda Nugroho**
Data Analytics Portfolio Project · 2026

Focused on transforming raw business data into actionable insights through systematic data cleaning, rigorous exploratory analysis, and business intelligence reporting.

* **LinkedIn:** [irvandanugroho](https://linkedin.com/in/irvandanugroho/)
* **GitHub:** [Irvanda08](https://github.com/Irvanda08)
* **Email:** irvandanugroho08@gmail.com

---

*This project was completed as part of a professional Data Analytics portfolio (2026).*
