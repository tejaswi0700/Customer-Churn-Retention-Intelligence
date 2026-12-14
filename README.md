# ChurnLens | Customer Churn & Retention Intelligence

An end-to-end customer churn analytics, machine learning,
and retention decision-support project using telecom
customer data.

ChurnLens combines historical customer analysis, interactive
Tableau dashboards, machine learning-based churn predictions,
and scenario-based retention campaign simulations to support
data-driven customer retention decisions.

## Live Application & Interactive Dashboards

Explore ChurnLens through the following deployed deliverables:

| Deliverable | Description | Access |
|---|---|---|
| Streamlit Application | Interactive churn predictions, model evaluation, and retention campaign simulation | [Launch ChurnLens](https://churnlens-retention.streamlit.app) |
| Tableau Public Dashboards | Historical customer churn analysis, revenue impact, service adoption, and customer segmentation | [Explore Tableau Dashboards](https://public.tableau.com/app/profile/tejaswi.d1925/viz/ChurnLensDashboard/Overview) |

---

## 1. Business Problem

Customer churn is a significant challenge for subscription-based
businesses, affecting recurring revenue, customer lifetime value,
and long-term business growth.

Identifying customers who are likely to churn is only one part
of the problem. Businesses must also understand customer churn
patterns, evaluate retention opportunities, and balance the
potential benefits of retention campaigns against their costs.

ChurnLens was developed to address these challenges by combining
descriptive analytics, predictive modeling, data visualization,
and business-oriented retention analysis.

## 2. Project Objectives

- Understand historical customer churn patterns and revenue impact.
- Identify customer segments with higher churn rates.
- Analyze customer characteristics, service adoption, tenure,
  and contractual arrangements associated with churn.
- Develop machine learning models to predict customer churn.
- Compare model performance using classification metrics and
  business-relevant trade-offs.
- Enable batch and individual customer churn predictions.
- Evaluate the potential financial impact of retention campaigns.
- Deliver analytical insights through interactive Tableau
  dashboards and a deployed Streamlit application.

## 3. Dataset Overview

**Dataset:** IBM Telco Customer Churn

[Access the Dataset](data/Telco-Customer-Churn.csv)

The dataset contains historical information about 7,043 telecom
customers, including demographic characteristics, subscribed
services, contract information, billing details, and churn status.

| Metric | Value |
|---|---:|
| Total Customers | 7,043 |
| Churned Customers | 1,869 |
| Retained Customers | 5,174 |
| Overall Churn Rate | 26.54% |
| Overall Retention Rate | 73.46% |
| Historical Revenue Impact | $139.13K |

The historical revenue impact represents the aggregated monthly
charges associated with churned customers, rather than verified
future revenue losses.

### Dataset Limitations

- The dataset represents historical customer observations.
- Detailed customer interaction and complaint history is unavailable.
- Historical retention campaign outcomes are unavailable.
- Observed relationships do not establish causal relationships.
- The dataset does not provide sufficient longitudinal information
  to forecast churn at a specific future date.
- Retention campaign costs, customer value, and campaign success
  rates are treated as configurable simulation assumptions.

## 4. Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Database | PostgreSQL, SQL |
| Data Processing | Pandas, NumPy |
| Exploratory Analysis | Python, SQL |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Business Intelligence | Tableau, Tableau Public |
| Application Development | Streamlit |
| Deployment | Streamlit Community Cloud |
| Development Environment | Jupyter Notebook |
| Version Control | GitHub |

## 5. End-to-End Project Workflow

```mermaid
flowchart TD
    A[IBM Telco Customer Churn Dataset] --> B[Data Quality Assessment]
    B --> C[PostgreSQL Database]
    C --> D[Exploratory Data Analysis]
    D --> E[Tableau Dashboards]
    D --> F[Feature Engineering and Selection]
    F --> G[Machine Learning Development]
    G --> H[Random Forest]
    G --> I[XGBoost]
    H --> J[Model Evaluation and Threshold Selection]
    I --> J
    J --> K[Streamlit Application]
    K --> L[Batch and Individual Predictions]
    K --> M[Retention Campaign Simulation]
```

## 6. Data Quality Assessment and Preparation

The dataset was evaluated before proceeding with exploratory
analysis and machine learning development.

Data quality checks included:

- Dataset dimensions and column-level inspection.
- Missing values and blank string identification.
- Duplicate record validation.
- Data type validation and conversion.
- Numerical range and negative value checks.
- Categorical value inspection.
- Customer service consistency checks.
- Investigation of relationships between tenure, monthly
  charges, and total charges.

### Key Data Quality Findings

- No duplicate customer records were identified.
- Eleven records contained blank TotalCharges values.
- All eleven customers had zero tenure and were retained.
- MonthlyCharges values were available for these customers.
- No negative values were identified in tenure, MonthlyCharges,
  or TotalCharges.
- TotalCharges was converted into a numerical data type.
- No customers were identified without both phone and
  internet services.

TotalCharges was not assumed to equal tenure multiplied by
MonthlyCharges, since historical charges may vary over a
customer's subscription period.

The dataset was loaded into PostgreSQL to support structured
data access and analytical exploration.

## 7. Exploratory Data Analysis

Exploratory data analysis was conducted to understand customer
behavior, service adoption, and historical churn patterns.

### Customer Characteristics

- Gender
- Senior citizen status
- Partner status
- Dependent status

### Customer Services

- Phone service
- Single-line and multiple-line subscriptions
- DSL and fiber optic internet services
- Online security
- Online backup
- Device protection
- Technical support
- Streaming TV
- Streaming movies

### Subscription and Billing Characteristics

- Customer tenure
- Contract type
- Monthly charges
- Total charges
- Add-on service adoption

The analysis examined customer counts, churn rates, service
adoption patterns, tenure distributions, and revenue impact
across customer segments.

### Key Historical Findings

| Customer Segment | Churn Rate |
|---|---:|
| Overall Customer Base | 26.54% |
| Month-to-Month Contract | 42.71% |
| One-Year Contract | 11.27% |
| Two-Year Contract | 2.83% |
| Fiber Optic Internet | 41.89% |
| DSL Internet | 18.96% |
| No Internet Service | 7.40% |
| Senior Citizens | 41.68% |
| Non-Senior Citizens | 23.61% |
| Customers Without Partner | 32.96% |
| Customers With Partner | 19.66% |
| Customers Without Dependents | 31.28% |
| Customers With Dependents | 15.45% |

Key observations include:

- Month-to-month customers exhibited substantially higher
  historical churn rates than customers with longer contracts.
- Fiber optic customers exhibited higher historical churn
  rates than DSL customers.
- Senior citizens exhibited higher churn rates than
  non-senior citizens.
- Customers without partners or dependents exhibited higher
  historical churn rates.
- Early-tenure customers represented an important segment
  for further retention analysis.
- Phone-only customer analysis identified lower observed
  churn rates among multiple-line customers than single-line
  customers across the examined demographic segments.

These findings describe historical associations and should
not be interpreted as evidence of causation.

## 8. Feature Engineering and Selection

Seven predictive features were selected for the final
machine learning models.

| Feature | Description |
|---|---|
| tenure | Customer subscription duration in months |
| PhoneService | Phone service subscription status |
| MultipleLines | Multiple phone line subscription status |
| InternetService | Internet service category |
| addon_count | Number of subscribed add-on services |
| Contract | Customer contract type |
| MonthlyCharges | Customer monthly subscription charges |

The engineered addon_count feature summarizes customer
adoption of additional services, including:

- Online Security
- Online Backup
- Device Protection
- Tech Support
- Streaming TV
- Streaming Movies

The final models use these features to estimate customer
churn probabilities and generate classification predictions.

## 9. Machine Learning Development

Two classification algorithms were selected for the final
predictive application:

- Random Forest
- XGBoost

The model development workflow included data preparation,
feature selection, model training, cross-validation,
hyperparameter tuning, classification threshold selection,
and held-out test-set evaluation.

The dataset was separated into training and test datasets
using a stratified train-test split.

Classification thresholds were selected using out-of-fold
predictions during model development.

The final models were evaluated using a common held-out
test dataset containing 1,409 customers.

### Classification Thresholds

| Model | Selected Threshold |
|---|---:|
| Random Forest | 0.60 |
| XGBoost | 0.30 |

Model-specific thresholds allow the application to account
for differences in prediction behavior and the trade-off
between identifying potential churners and unnecessary
retention outreach.

## 10. Model Performance and Evaluation

### Classification Performance

| Evaluation Metric | Random Forest | XGBoost |
|---|---:|---:|
| Accuracy | 78.07% | 76.65% |
| Precision | 56.65% | 54.16% |
| Recall | 74.06% | 78.34% |
| F1-Score | 64.19% | 64.04% |
| ROC-AUC | 85.27% | 85.56% |

### Confusion Matrix Results

| Classification Outcome | Random Forest | XGBoost |
|---|---:|---:|
| True Positives | 277 | 293 |
| False Positives | 212 | 248 |
| True Negatives | 823 | 787 |
| False Negatives | 97 | 81 |

### Prediction Summary

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| Customers Flagged for Churn | 489 | 541 |
| Customers Predicted as Retained | 920 | 868 |

A total of 462 customers were flagged for churn by both models.

### Model Performance Interpretation

- Random Forest achieved higher accuracy and precision.
- XGBoost achieved higher recall and slightly higher ROC-AUC.
- XGBoost identified 16 additional actual churners.
- Random Forest generated 36 fewer false positives.
- Both models demonstrated comparable overall discrimination.

The application also includes:

- Confusion matrix visualizations.
- ROC curve comparison.
- Precision-recall curve comparison.
- Feature importance visualizations.
- Business-oriented model performance interpretation.

Feature importance represents a feature's contribution to
the respective model's importance measure. It does not
establish causality or represent a customer's probability
of churn.

## 11. Retention Strategy and Financial Impact

ChurnLens extends predictive modeling into business
decision support through an interactive retention campaign
simulation.

The simulation evaluates potential retention outcomes using
predictions and actual churn labels from the held-out
test dataset.

### Configurable Campaign Assumptions

- Retention cost per contacted customer.
- Expected value saved per retained customer.
- Retention campaign success rate.

### Financial Calculation Framework

```text
Campaign Expenditure
= Customers Contacted × Cost per Contact

Expected Customers Saved
= True Positives × Campaign Success Rate

Expected Value Saved
= Expected Customers Saved × Value per Retained Customer

Net Financial Benefit
= Expected Value Saved - Campaign Expenditure

ROI (%)
= (Net Financial Benefit / Campaign Expenditure) × 100
```

Campaign costs apply to every contacted customer, while
the assumed campaign success rate applies only to targeted
customers who would otherwise churn.

### Example Retention Campaign Scenario

| Campaign Assumption | Value |
|---|---:|
| Cost per Contacted Customer | $50 |
| Value per Retained Customer | $500 |
| Campaign Success Rate | 30% |

### Simulated Financial Results

| Business Metric | Random Forest | XGBoost |
|---|---:|---:|
| Customers Contacted | 489 | 541 |
| Actual Churners Targeted | 277 | 293 |
| Expected Customers Saved | 83.1 | 87.9 |
| Campaign Expenditure | $24,450 | $27,050 |
| Expected Value Saved | $41,550 | $43,950 |
| Net Financial Benefit | $17,100 | $16,900 |
| Return on Investment | 69.94% | 62.48% |

### Business Interpretation

Under the illustrated campaign assumptions:

- Random Forest produces a higher estimated net financial
  benefit and ROI.
- XGBoost identifies more actual churners and is expected
  to retain more customers.
- Random Forest requires lower campaign expenditure.
- The preferred model depends on whether the business
  prioritizes financial efficiency or customer retention volume.

These results are simulated estimates, not realized financial
returns. Actual campaign effectiveness would require
validation through real-world retention campaigns or
controlled experiments.

## 12. Streamlit Application

ChurnLens was developed and deployed as an interactive
Streamlit application to make analytical insights and
machine learning predictions accessible through a
user-friendly interface.

### Overview Dashboard

- Historical customer churn and retention KPIs.
- Customer segment churn analysis.
- Random Forest and XGBoost prediction summaries.
- Model agreement and feature importance.
- Session-level new customer prediction summaries.

### Batch Customer Churn Prediction

- CSV-based customer dataset upload.
- Dataset preview and validation.
- Data quality and model input checks.
- Model-ready feature preparation.
- Customer-level churn probabilities and predictions.
- Identification of customers flagged by both models.
- Addition of predictions to the current session.

### Individual Customer Prediction

- Interactive customer information form.
- Customer service and subscription inputs.
- Random Forest and XGBoost churn probabilities.
- Model-specific classification outcomes.
- Saving customer predictions to the current session.

### Retention Insights

- Interactive campaign assumption configuration.
- Model-level retention impact comparison.
- Expected customers saved.
- Campaign expenditure and expected value saved.
- Net financial benefit and ROI comparison.
- Business interpretation and recommendations.

### Model Performance

- Model evaluation overview.
- Classification threshold information.
- Classification performance metrics.
- Confusion matrices.
- ROC and precision-recall curves.
- Interpretation of model performance trade-offs.

### About the Project

Provides background information about the project,
dataset, predictive features, and application purpose.

## 13. Tableau Dashboards

Two interactive Tableau dashboards were developed to
communicate historical customer churn and revenue insights.

### Customer Churn Overview

Provides an executive-level view of:

- Total, churned, and retained customers.
- Overall customer churn rate.
- Historical revenue impact.
- Customer distribution by tenure and contract.
- Internet and phone service adoption.
- Add-on service adoption.
- Monthly charges across customer segments.

### Customer Churn Drivers

Provides detailed historical churn analysis across:

- Internet service categories.
- Contract types.
- Customer tenure groups.
- Revenue impact across customer segments.
- Add-on service adoption among churned customers.
- Gender, senior citizen, partner, and dependent status.

Interactive filters support customer segment exploration
across both dashboards.

## 14. Application Screenshots

### 14.1 Overview Dashboard

Historical customer churn KPIs and customer segment
churn analysis.

![Historical Customer Insights](screenshots/01_overview.png)

Machine learning prediction summaries, model agreement,
and feature importance.

![Machine Learning Predictions](screenshots/02_overview_ml.png)

### 14.2 Batch Customer Churn Prediction

CSV upload, dataset validation, feature preparation,
and customer-level churn prediction results.

![Batch Customer Churn Prediction](screenshots/03_batch_prediction.png)

### 14.3 Individual Customer Prediction

Interactive customer inputs, model-specific churn
probabilities, and classification outcomes.

![Individual Customer Prediction](screenshots/04_individual_prediction.png)

### 14.4 Retention Insights

Configurable retention campaign assumptions and
model-level financial impact.

![Retention Campaign Simulation](screenshots/05_retention_insights.png)

Financial impact comparison and business interpretation
based on simulated campaign outcomes.

![Retention Financial Impact](screenshots/06_retention_financial_impact.png)

### 14.5 Model Performance

Classification metrics, selected thresholds, and
confusion matrix comparison.

![Model Performance Comparison](screenshots/07_model_performance.png)

ROC curves, precision-recall curves, and model
performance interpretation.

![Model Evaluation Curves](screenshots/08_model_evaluation_curves.png)

### 14.6 Tableau — Customer Churn Overview

Historical customer churn and revenue intelligence.

![Tableau Customer Churn Overview](screenshots/09_tableau_overview.png)

### 14.7 Tableau — Customer Churn Drivers

Detailed customer segment churn and revenue analysis.

![Tableau Customer Churn Drivers](screenshots/10_tableau_churn_drivers.png)

## 15. Repository Structure

```text
Customer-Churn-Retention-Intelligence/
│
├── Tableau Workbook/
│   └── Tableau dashboard resources
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── doc/
│   └── Project documentation
│
├── notebooks/
│   ├── Data preparation and analysis notebooks
│   ├── Machine learning development notebooks
│   └── saved_models/
│
├── screenshots/
│   └── Application and Tableau screenshots
│
├── streamlit_app/
│   └── app.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 16. Installation and Usage

The deployed application can be accessed directly without
installing the project locally.

[Open ChurnLens](https://churnlens-retention.streamlit.app)

To run the application locally:

### Clone the Repository

```bash
git clone https://github.com/tejaswi0700/Customer-Churn-Retention-Intelligence.git

cd Customer-Churn-Retention-Intelligence
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Launch the Streamlit Application

```bash
streamlit run streamlit_app/app.py
```

The application uses the saved model and data artifacts
available within the repository.

## 17. Project Limitations

- Historical customer data may not reflect current
  customer behavior.
- Predictive performance may vary when applied to
  different customer populations.
- Classification thresholds may require reassessment
  as business objectives or customer behavior change.
- Feature importance does not establish causal
  relationships.
- Financial simulations depend on configurable
  campaign assumptions.
- Expected customer retention and financial benefits
  have not been validated through real-world campaigns.
- Held-out test-set campaign analysis uses known churn
  outcomes and should not be interpreted as observed
  outcomes for newly scored customers.
- New customer predictions are maintained within the
  current application session.

## 18. Future Enhancements

Potential future enhancements include:

- Integration with live customer data sources.
- Persistent storage of customer predictions.
- Automated data processing and prediction pipelines.
- Model monitoring and data drift detection.
- Customer-level prediction explanations using SHAP.
- Customer lifetime value-based retention prioritization.
- Retention campaign optimization under budget constraints.
- Experimental validation of retention campaign outcomes.
- Uplift modeling to estimate incremental campaign impact.
- Automated model retraining and deployment workflows.

## 19. Conclusion

ChurnLens demonstrates an end-to-end approach to customer
churn and retention intelligence by integrating historical
data analysis, database management, business intelligence,
machine learning, interactive application development,
and financial decision support.

The project highlights how predictive analytics can be
extended beyond identifying potential churners to evaluating
the business trade-offs associated with customer retention.

Rather than selecting a model solely based on statistical
performance, ChurnLens enables comparison of models through
both predictive performance and simulated business outcomes.

## Author

**Tejaswi Dommaraju**

Data Analytics | Business Intelligence | Machine Learning

[GitHub Profile](https://github.com/tejaswi0700)

---

**Data Source:** IBM Telco Customer Churn Dataset

Developed as an end-to-end analytics and machine learning
portfolio project.
