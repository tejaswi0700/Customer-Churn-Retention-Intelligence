import streamlit as st
from pathlib import Path
import plotly.express as px
import pandas as pd
import textwrap
import joblib
import plotly.graph_objects as go
import hashlib
from sklearn.metrics import confusion_matrix
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="ChurnLens | Overview",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Initialize session state for customer predictions

if "batch_uploaded_df" not in st.session_state:
    st.session_state.batch_uploaded_df = None

if "batch_validation_df" not in st.session_state:
    st.session_state.batch_validation_df = None

if "batch_validation_errors" not in st.session_state:
    st.session_state.batch_validation_errors = []

if "batch_results" not in st.session_state:
    st.session_state.batch_results = None

if "individual_results" not in st.session_state:
    st.session_state.individual_results = []



if "batch_file_id" not in st.session_state:
    st.session_state.batch_file_id = None

if "batch_file_name" not in st.session_state:
    st.session_state.batch_file_name = None

if "batch_uploader_version" not in st.session_state:
    st.session_state.batch_uploader_version = 0


if (
    "new_customer_predictions" not in st.session_state
    or not isinstance(
        st.session_state.new_customer_predictions,
        pd.DataFrame
    )
):
    st.session_state.new_customer_predictions = pd.DataFrame()

if "individual_prediction_result" not in st.session_state:
    st.session_state.individual_prediction_result = None

if "individual_prediction_inputs" not in st.session_state:
    st.session_state.individual_prediction_inputs = None





# st.set_page_config(
#     page_title="ChurnLens | Overview",
#     page_icon="📊",
#     layout="wide",
#     initial_sidebar_state="expanded"
# )


# # creating the ChurnLens sidebar



# # --------------------------------------------------
# # 1. Page configuration
# # --------------------------------------------------

# st.set_page_config(
#     page_title="ChurnLens | Overview",
#     page_icon="📊",
#     layout="wide",
#     initial_sidebar_state="expanded"
# )

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Saved machine learning model paths
MODEL_DIR = PROJECT_ROOT / "notebooks" / "saved_models"

RF_MODEL_PATH = MODEL_DIR / "random_forest_pipeline.joblib"
XGB_MODEL_PATH = MODEL_DIR / "xgboost_pipeline.joblib"

X_TEST_PATH = MODEL_DIR / "X_test.csv"
Y_TEST_PATH = MODEL_DIR / "y_test.csv"
# Historical dataset location
DATA_PATH = PROJECT_ROOT / "data" / "Telco-Customer-Churn.csv"


@st.cache_data
def load_historical_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_models():
    rf_pipeline = joblib.load(RF_MODEL_PATH)
    xgb_pipeline = joblib.load(XGB_MODEL_PATH)

    return rf_pipeline, xgb_pipeline

@st.cache_data
def load_test_labels():
    return pd.read_csv(Y_TEST_PATH)

@st.cache_data
def load_test_data():
    return pd.read_csv(X_TEST_PATH)


def get_feature_importance(pipeline):
    # Access the fitted preprocessing and model steps
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["model"]

    # Get feature names after preprocessing
    feature_names = preprocessor.get_feature_names_out()

    # Get importance scores from the trained classifier
    importance_values = classifier.feature_importances_

    # Create a dataframe
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance_values
    })

    # Sort by importance
    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    return importance_df


def aggregate_feature_importance(importance_df):

    feature_mapping = {
        "tenure": "Tenure",
        "PhoneService": "Phone Service",
        "MultipleLines": "Multiple Lines",
        "InternetService": "Internet Service",
        "addon_count": "Add-on Count",
        "Contract": "Contract",
        "MonthlyCharges": "Monthly Charges"
    }

    def identify_original_feature(encoded_name):
        # Remove preprocessing prefixes
        name = encoded_name.replace("categorical__", "")
        name = name.replace("numerical__", "")

        # Match original features
        for original, display_name in feature_mapping.items():
            if name == original or name.startswith(original + "_"):
                return display_name

        raise ValueError(f"Unrecognized feature: {encoded_name}")

    result = importance_df.copy()

    result["Original Feature"] = result["Feature"].apply(
        identify_original_feature
    )

    # Combine importance of encoded categories
    result = (
        result.groupby("Original Feature", as_index=False)["Importance"]
        .sum()
        .sort_values("Importance", ascending=False)
    )

    result["Importance (%)"] = result["Importance"] * 100

    return result


def calculate_segment_churn(df):
    segment_columns = {
        "Age Group": ("SeniorCitizen", {
            1: "Senior Citizens",
            0: "Non-Senior Citizens"
        }),
        "Internet Service": ("InternetService", {
            "Fiber optic": "Fiber Optic",
            "DSL": "DSL",
            "No": "No Internet"
        }),
        "Dependents": ("Dependents", {
            "No": "Without Dependents",
            "Yes": "With Dependents"
        }),
        "Partner Status": ("Partner", {
            "No": "Without Partner",
            "Yes": "With Partner"
        })
    }

    results = []

    for category, (column, labels) in segment_columns.items():
        for value, label in labels.items():
            if column == "SeniorCitizen":
                segment = df[
                    pd.to_numeric(df[column], errors="coerce") == value
                ]
            else:
                segment = df[df[column] == value]

            total = len(segment)
            churned = int(
                segment["Churn"].astype(str).str.strip()
                .str.lower().eq("yes").sum()
            )

            results.append({
                "Category": category,
                "Segment": label,
                "Total Customers": total,
                "Churned Customers": churned,
                "Churn Rate": (
                    churned / total * 100 if total > 0 else None
                )
            })

    return pd.DataFrame(results)


def create_segment_chart(segment_df, overall_rate):
    category_order = [
        "Age Group",
        "Internet Service",
        "Dependents",
        "Partner Status"
    ]

    colors = {
        "Age Group": "#2563EB",
        "Internet Service": "#123B73",
        "Dependents": "#2563EB",
        "Partner Status": "#123B73"
    }

    fig = go.Figure()
    y_labels = []
    positions = []
    group_annotations = []
    position = 0

    for category in category_order:
        group_data = segment_df[
            segment_df["Category"] == category
        ]

        group_start = position

        for _, row in group_data.iterrows():
            if row["Total Customers"] == 0:
                continue

            y_labels.append(row["Segment"])
            positions.append(position)

            fig.add_trace(go.Bar(
                x=[row["Churn Rate"]],
                y=[position],
                orientation="h",
                width=0.65,
                marker_color=colors[category],
                customdata=[[
                    row["Churned Customers"],
                    row["Total Customers"]
                ]],
                hovertemplate=(
                    "<b>" + row["Segment"] + "</b><br>"
                    "Churn Rate: %{x:.2f}%<br>"
                    "Churned Customers: %{customdata[0]:,}<br>"
                    "Total Customers: %{customdata[1]:,}"
                    "<extra></extra>"
                ),
                text=[f'{row["Churn Rate"]:.2f}%'],
                textposition="outside",
                cliponaxis=False,
                showlegend=False
            ))

            position += 1

        if position > group_start:
            group_annotations.append((category, group_start))
            position += 1

    # Overall churn rate reference line
    fig.add_vline(
        x=overall_rate,
        line_dash="dash",
        line_color="#DC2626",
        line_width=2
    )

    fig.update_layout(
        height=650,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        margin=dict(l=25, r=80, t=45, b=45),
        font=dict(color="#123B73", size=12),
        xaxis_title="Customer Churn Rate (%)",
        yaxis_title=None,
        showlegend=False,
        bargap=0.3
    )

    fig.update_yaxes(
        tickmode="array",
        tickvals=positions,
        ticktext=y_labels,
        autorange="reversed",
        showgrid=False,
        zeroline=False
    )

    fig.update_xaxes(
        range=[0, max(55, segment_df["Churn Rate"].max() + 8)],
        showgrid=True,
        gridcolor="#E4EFFD",
        ticksuffix="%"
    )

    fig.add_annotation(
        x=overall_rate,
        y=1.06,
        xref="x",
        yref="paper",
        text=f"Overall Churn: {overall_rate:.2f}%",
        showarrow=False,
        font=dict(color="#DC2626", size=12),
        xanchor="left"
    )

    return fig





rf_pipeline, xgb_pipeline = load_models()




# Extract fitted models
rf_model = rf_pipeline["model"]
xgb_model = xgb_pipeline["model"]



rf_importance = get_feature_importance(rf_model)
xgb_importance = get_feature_importance(xgb_model)

rf_aggregated = aggregate_feature_importance(rf_importance)
xgb_aggregated = aggregate_feature_importance(xgb_importance)



# Extract saved classification thresholds
rf_threshold = rf_pipeline["threshold"]
xgb_threshold = xgb_pipeline["threshold"]


# Load original test dataset
X_test = load_test_data()

# Generate churn probabilities
rf_probabilities = rf_model.predict_proba(X_test)[:, 1]
xgb_probabilities = xgb_model.predict_proba(X_test)[:, 1]

# Apply the saved thresholds
rf_predictions = (rf_probabilities >= rf_threshold).astype(int)
xgb_predictions = (xgb_probabilities >= xgb_threshold).astype(int)

# Calculate prediction KPIs
test_customers = len(X_test)

rf_flagged = int(rf_predictions.sum())
xgb_flagged = int(xgb_predictions.sum())

both_flagged = int(
    ((rf_predictions == 1) & (xgb_predictions == 1)).sum()
)
# Customers predicted not to churn
rf_retained = int((rf_predictions == 0).sum())
xgb_retained = int((xgb_predictions == 0).sum())





# Initialize the active dataset for this session
if "active_df" not in st.session_state:
    st.session_state.active_df = load_historical_data().copy()

# Read current session data
df = st.session_state.active_df

# --------------------------------------------------
# 2. Corporate Blue color palette
# --------------------------------------------------

NAVY = "#123B73"
PRIMARY_BLUE = "#2563EB"
SKY_BLUE = "#60A5FA"
LIGHT_BLUE = "#EFF6FF"
WHITE = "#FFFFFF"

# --------------------------------------------------
# 3. Custom CSS styling
# --------------------------------------------------

st.markdown(
    f"""
    <style>

    /* Main application background */
    .stApp {{
        background-color: {LIGHT_BLUE};
    }}

    /* Sidebar background */
    section[data-testid="stSidebar"] {{
        background-color: {NAVY};
    }}

    /* Sidebar text */
    section[data-testid="stSidebar"] * {{
        color: {WHITE};
    }}

    /* Sidebar radio navigation labels */
    section[data-testid="stSidebar"] div[role="radiogroup"] label {{
        padding: 12px;
        border-radius: 8px;
    }}

    /* Selected navigation item */
    section[data-testid="stSidebar"] div[role="radiogroup"]
    label:has(input:checked) {{
        background-color: {PRIMARY_BLUE};
    }}

    /* Main heading */
    h1 {{
        color: {NAVY};
    }}

    
    /* ChurnLens sidebar branding */
    section[data-testid="stSidebar"] .sidebar-brand {{
        font-size: 27px;
        font-weight: 750;
        color: #FFFFFF;
        margin-bottom: 8px;
    }}

    /* Sidebar tagline */
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
        font-size: 13px;
    }}

    /* Sidebar navigation labels */
    section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
        font-size: 15px;
        font-weight: 500;
    }}

    /* Historical KPI card outlines */
    div[data-testid="stVerticalBlockBorderWrapper"] > div[data-testid="stVerticalBlock"] {{
        border-color: #AFC6E8;
    }}

    div[data-testid="stVerticalBlockBorderWrapper"] {{
        border: 1.5px solid #AFC6E8 !important;
        border-radius: 10px;
    }}

    
    /* Main Overview section containers */
    .st-key-historical_section,
    .st-key-prediction_section,
    .st-key-new_customer_section {{
        background-color: #E2EDFC;
        border-radius: 18px;
        padding: 24px;
        margin-top: 18px;
        margin-bottom: 28px;
    }}

    /* Section titles */
    .st-key-historical_section h2,
    .st-key-prediction_section h2,
    .st-key-new_customer_section h2{{
        color: #123B73;
        font-size: 26px;
        font-weight: 700;
    }}

    /* Section descriptions */
    .st-key-historical_section p,
    .st-key-prediction_section p {{
        line-height: 1.6;
    }}



    </style>
    """,
    unsafe_allow_html=True
)







# --------------------------------------------------
# 4. Sidebar
# --------------------------------------------------

with st.sidebar:

    st.markdown(
    "<div class='sidebar-brand'>📊 ChurnLens</div>",
    unsafe_allow_html=True
    )

    st.caption("Customer Churn & Retention Intelligence")

    st.divider()

    selected_page = st.radio(
        "Navigation",
        [
            "Overview Dashboard",
            "Batch Prediction",
            "Individual Prediction",
            "Retention Insights",
            "Model Performance",
            "About the Project"
        ],
        label_visibility="collapsed"
    )

    if selected_page != "Individual Prediction":
        st.session_state["_individual_last_page"] = selected_page

# --------------------------------------------------
# 5. Main page
# --------------------------------------------------


# --------------------------------------------------
# 5. Main page
# --------------------------------------------------

if selected_page == "Overview Dashboard":
    # Historical metrics
    total_customers = len(df)

    churned_customers = (
        df["Churn"].eq("Yes").sum()
        if "Churn" in df.columns
        else None
    )

    churn_rate = (
        churned_customers / total_customers * 100
        if churned_customers is not None and total_customers > 0
        else None
    )

    
    retained_customers = (
        total_customers - churned_customers
        if churned_customers is not None
        else None
    )

    retention_rate = (
        retained_customers / total_customers * 100
        if retained_customers is not None and total_customers > 0
        else None
    )

    
    # Overview Dashboard heading
    st.title("Overview Dashboard")

    st.write(
        "Executive overview of customer churn, "
        "model predictions, and retention opportunities."
    )

    
    with st.container(key="historical_section"):

        st.markdown("## 🗄️ 01 — Historical Customer Insights")
        st.write(
            "Explore actual customer churn outcomes and patterns "
            "across different customer segments."
        )
        


        


    
    
    
    
        # Historical KPI section
        st.markdown("### Historical View — Active Dataset")

        churn_value = (
            f"{churned_customers:,}"
            if churned_customers is not None
            else "N/A"
        )


        retained_value = (
            f"{retained_customers:,}"
            if retained_customers is not None
            else "N/A"
        )

        retained_caption = (
            f"Retention Rate: {retention_rate:.2f}%"
            if retention_rate is not None
            else "Actual retention outcomes unavailable"
        )


        churn_caption = (
            f"Churn Rate: {churn_rate:.2f}%"
            if churn_rate is not None
            else "Actual churn outcomes unavailable"
        )

        historical_html = f"""
        <div style="background:#E4EFFD; padding:20px; border-radius:16px; margin:12px 0 20px;">
            <div style="display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:24px;">
                <div style="background:#FFFFFF; border:2px solid #AFC6E8; border-radius:12px; padding:20px; min-height:160px; box-sizing:border-box;">
                    <div style="font-size:15px; color:#475569;">Total Customers</div>
                    <div style="font-size:36px; font-weight:700; color:#123B73; margin-top:12px;">{total_customers:,}</div>
                </div>
                <div style="background:#FFFFFF; border:2px solid #AFC6E8; border-radius:12px; padding:20px; min-height:160px; box-sizing:border-box;">
                    <div style="font-size:15px; color:#475569;">Churned Customers</div>
                    <div style="font-size:36px; font-weight:700; color:#123B73; margin-top:12px;">{churn_value}</div>
                    <div style="font-size:13px; color:#64748B; margin-top:18px;">{churn_caption}</div>
                </div>
                
                <div style="background:#FFFFFF; border:2px solid #AFC6E8; border-radius:12px; padding:20px; min-height:160px; box-sizing:border-box;">
                    <div style="font-size:15px; color:#475569;">Retained Customers</div>
                    <div style="font-size:36px; font-weight:700; color:#123B73; margin-top:12px;">{retained_value}</div>
                    <div style="font-size:13px; color:#64748B; margin-top:18px;">{retained_caption}</div>
                </div>

            </div>
        </div>
        """

        st.html(historical_html)

        # Customer Segment Churn Analysis
        st.markdown("### Customer Segment Churn Analysis")

        if churned_customers is not None and total_customers > 0:
            segment_df = calculate_segment_churn(df)

            segment_chart = create_segment_chart(
                segment_df,
                churn_rate
            )

            with st.container(border=True):
                st.markdown("**Churn Rate by Customer Segment**")
                st.plotly_chart(
                    segment_chart,
                    use_container_width=True
                )

        
            segment_disclaimer_html = """
            <div style="
                background-color:#F4F8FF;
                border:1px solid #C5D9F4;
                border-radius:10px;
                padding:16px 20px;
                margin-top:4px;
                display:flex;
                align-items:flex-start;
                gap:12px;
            ">
                <div style="
                    font-size:20px;
                    color:#2563EB;
                    line-height:1.3;
                ">
                    &#9432;
                </div>

                <div>
                    <div style="
                        font-size:15px;
                        font-weight:600;
                        color:#123B73;
                        margin-bottom:6px;
                    ">
                        Understanding Segment Churn Rates
                    </div>

                    <div style="
                        font-size:13px;
                        line-height:1.7;
                        color:#475569;
                    ">
                        The red dashed line represents the overall churn
                        rate across all customers in the active historical
                        dataset. Bars extending beyond this line indicate
                        above-average churn, while bars ending before it
                        indicate below-average churn. Each segment's churn
                        rate is calculated using only the customers
                        belonging to that segment.
                    </div>
                </div>
            </div>
            """

            st.html(segment_disclaimer_html)
        else:
            st.info(
                "Customer segment churn analysis requires a dataset "
                "containing historical churn outcomes."
            )
    
    

    
    # Prediction KPI section
    #st.markdown("### Prediction View — Original Test Set")

    with st.container(key="prediction_section"):

        st.markdown("## 🧠 02 — Machine Learning Predictions")
        st.write(
            "Explore churn predictions generated by Random Forest "
            "and XGBoost using the original test dataset."
        )
        st.write(
            "Original held-out test set - 1,409 customers"
        )

        

        # Existing Key Predictive Features section
        st.markdown("### Key Predictive Features")

        # Keep both Random Forest and XGBoost charts here
        # Keep the feature importance disclaimer here

        # Calculate percentages
        rf_rate = (rf_flagged / test_customers) * 100
        xgb_rate = (xgb_flagged / test_customers) * 100
        both_rate = (both_flagged / test_customers) * 100

        rf_retained_rate = (rf_retained / test_customers) * 100
        xgb_retained_rate = (xgb_retained / test_customers) * 100

        # Reusable KPI card
        def prediction_kpi_card(label, value, caption):
            return f"""
            <div style="
                background:#FFFFFF;
                border:2px solid #AFC6E8;
                border-radius:12px;
                padding:20px;
                min-height:160px;
                box-sizing:border-box;
            ">
                <div style="font-size:15px; color:#475569;">
                    {label}
                </div>
                <div style="
                    font-size:36px;
                    font-weight:700;
                    color:#123B73;
                    margin-top:12px;
                ">
                    {value:,}
                </div>
                <div style="
                    font-size:13px;
                    color:#64748B;
                    margin-top:18px;
                ">
                    {caption}
                </div>
            </div>
            """

        # Create six cards
        prediction_cards = [
            prediction_kpi_card(
                "Random Forest Flagged Churn",
                rf_flagged,
                f"{rf_rate:.2f}% of test customers"
            ),
            prediction_kpi_card(
                "XGBoost Flagged Churn",
                xgb_flagged,
                f"{xgb_rate:.2f}% of test customers"
            ),
            prediction_kpi_card(
                "Flagged by Both Models",
                both_flagged,
                f"{both_rate:.2f}% of test customers"
            ),
            prediction_kpi_card(
                "Random Forest Predicted Retained",
                rf_retained,
                f"{rf_retained_rate:.2f}% of test customers"
            ),
            prediction_kpi_card(
                "XGBoost Predicted Retained",
                xgb_retained,
                f"{xgb_retained_rate:.2f}% of test customers"
            ),
            prediction_kpi_card(
                "Total Test Set Customers",
                test_customers,
                "100% of test customers"
            )
        ]

        prediction_html = f"""
        <div style="
            background:#E4EFFD;
            padding:20px;
            border-radius:16px;
            margin:12px 0 20px;
        ">
            <div style="
                display:grid;
                grid-template-columns:repeat(3,minmax(0,1fr));
                gap:20px;
            ">
                {''.join(prediction_cards)}
            </div>
        </div>
        """

        st.html(prediction_html)
    
        # Feature importance section
        st.markdown("### Feature Importance in Churn Prediction")

        def create_feature_chart(data, color):

            chart_data = data.sort_values(
                "Importance (%)",
                ascending=True
            )

            fig = px.bar(
                chart_data,
                x="Importance (%)",
                y="Original Feature",
                orientation="h",
                text="Importance (%)"
            )

            fig.update_traces(
                marker_color=color,
                texttemplate="%{text:.2f}%",
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Relative importance: %{x:.2f}%"
                    "<extra></extra>"
                )
            )

            fig.update_layout(
                height=410,
                margin=dict(l=10, r=45, t=20, b=35),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(color="#123B73", size=12),
                xaxis_title="Relative Feature Importance (%)",
                yaxis_title=None,
                showlegend=False
            )

            fig.update_xaxes(
                showgrid=True,
                gridcolor="#E4EFFD",
                rangemode="tozero"
            )

            return fig

        rf_chart = create_feature_chart(
            rf_aggregated, "#2563EB"
        )

        xgb_chart = create_feature_chart(
            xgb_aggregated, "#123B73"
        )

        rf_col, xgb_col = st.columns(2, gap="medium")

        with rf_col:
            with st.container(border=True):
                st.markdown("**Random Forest**")
                st.plotly_chart(
                    rf_chart,
                    use_container_width=True
                )

        with xgb_col:
            with st.container(border=True):
                st.markdown("**XGBoost**")
                st.plotly_chart(
                    xgb_chart,
                    use_container_width=True
                )
    
        disclaimer_html = """
        <div style="
            background-color:#F4F8FF;
            border:1px solid #C5D9F4;
            border-radius:10px;
            padding:16px 20px;
            margin-top:4px;
            display:flex;
            align-items:flex-start;
            gap:12px;
        ">
            <div style="
                font-size:20px;
                color:#2563EB;
                line-height:1.3;
            ">
                &#9432;
            </div>

            <div>
                <div style="
                    font-size:15px;
                    font-weight:600;
                    color:#123B73;
                    margin-bottom:6px;
                ">
                    Understanding Feature Importance
                </div>

                <div style="
                    font-size:13px;
                    line-height:1.7;
                    color:#475569;
                ">
                    Feature importance percentages represent each feature's
                    relative contribution to a model's importance measure.
                    They do not indicate how much a feature causes or influences
                    customer churn, the probability of churn, or the percentage
                    of customers who churn because of that feature.
                    Random Forest and XGBoost use different importance measures,
                    so their percentages should not be directly compared.
                </div>
            </div>
        </div>
        """

        st.html(disclaimer_html)


    
    with st.container(key="new_customer_section"):

        st.markdown("## 👥 03 — New Customer Predictions")

        
        
        
        saved_new_customers = st.session_state.new_customer_predictions
        
        if saved_new_customers.empty:
            st.info(
                "No new customer predictions have been added to the session yet. "
                "Visit Batch Prediction to generate and save predictions."
            )

        else:
            # Total unique new customers
            total_new_customers = saved_new_customers["customerID"].nunique()
        
            # Predicted churn counts
            rf_new_churn = int(
                (saved_new_customers["RF_Prediction"] == 1).sum()
            )
        
            xgb_new_churn = int(
                (saved_new_customers["XGB_Prediction"] == 1).sum()
            )
        
            # Customers flagged by both models
            both_new_churn = int(
                (
                    (saved_new_customers["RF_Prediction"] == 1)
                    & (saved_new_customers["XGB_Prediction"] == 1)
                ).sum()
            )

            # Predicted churn rates
            rf_new_churn_rate = (
                rf_new_churn / total_new_customers * 100
                if total_new_customers > 0 else 0
            )
        
            xgb_new_churn_rate = (
                xgb_new_churn / total_new_customers * 100
                if total_new_customers > 0 else 0
            )
            rf_new_retained = total_new_customers - rf_new_churn
            xgb_new_retained = total_new_customers - xgb_new_churn
        
            
            # Reusable KPI card styling
            def new_customer_kpi(label, value):
                return f"""
                <div style="
                    background-color: #F1F6FF;
                    border: 1px solid #C9DAF5;
                    border-radius: 12px;
                    padding: 20px 22px;
                    min-height: 115px;
                    box-sizing: border-box;
                ">
                    <div style="
                        color: #173F7A;
                        font-size: 15px;
                        font-weight: 600;
                        margin-bottom: 12px;
                    ">
                        {label}
                    </div>
                    <div style="
                        color: #173F7A;
                        font-size: 30px;
                        font-weight: 700;
                    ">
                        {value}
                    </div>
                </div>
                """

            # First row
            row1 = st.columns(3, gap="medium")
                
            with row1[0]:
                st.html(new_customer_kpi(
                    "Total New Customers",
                    f"{total_new_customers:,}"
                ))
                
            with row1[1]:
                st.html(new_customer_kpi(
                    "RF Predicted Churn",
                    f"{rf_new_churn:,}"
                ))
                
            with row1[2]:
                st.html(new_customer_kpi(
                    "XGB Predicted Churn",
                    f"{xgb_new_churn:,}"
                ))
                
            st.write("")

            # Second row
            row2 = st.columns(3, gap="medium")
            
            with row2[0]:
                st.html(new_customer_kpi(
                    "Flagged by Both",
                    f"{both_new_churn:,}"
                ))
            
            with row2[1]:
                st.html(new_customer_kpi(
                    "RF Churn Rate",
                    f"{rf_new_churn_rate:.2f}%"
                ))
            
            with row2[2]:
                st.html(new_customer_kpi(
                    "XGB Churn Rate",
                    f"{xgb_new_churn_rate:.2f}%"
                ))

            
            # Horizontal bar charts for new customer predictions
            
            st.markdown("### Predicted Customer Outcomes by Model")
            
            # Use a common scale for both charts
            max_customer_count = max(
                rf_new_churn,
                rf_new_retained,
                xgb_new_churn,
                xgb_new_retained,
                1
            )

            def create_new_customer_chart(churn_count, retained_count, color):
            
                chart_df = pd.DataFrame({
                    "Prediction": ["Churn", "Retained"],
                    "Customers": [churn_count, retained_count]
                })
            
                fig = px.bar(
                    chart_df,
                    x="Customers",
                    y="Prediction",
                    orientation="h",
                    text="Customers",
                    color_discrete_sequence=[color]
                )
            
                fig.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="%{y}: %{x:,} customers<extra></extra>"
                )

                fig.update_layout(
                    height=290,
                    margin=dict(l=20, r=55, t=15, b=45),
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    showlegend=False,
                    font=dict(color="#173F7A"),
                    xaxis=dict(
                        title="Number of Customers",
                        range=[0, max_customer_count * 1.18],
                        showgrid=True,
                        gridcolor="#E3ECFA",
                        zeroline=False,
                        tickformat=",d"
                    ),
                    yaxis=dict(
                        title=None,
                        categoryorder="array",
                        categoryarray=["Retained", "Churn"]
                    )
                )
            
                return fig


            chart_col1, chart_col2 = st.columns(2, gap="medium")
                
            with chart_col1:
                with st.container(border=True):
                    st.markdown("**Random Forest**")
                
                    rf_chart = create_new_customer_chart(
                        rf_new_churn,
                        rf_new_retained,
                        "#2563EB"
                    )
                
                    st.plotly_chart(
                        rf_chart,
                        use_container_width=True
                    )
                
            with chart_col2:
                with st.container(border=True):
                    st.markdown("**XGBoost**")
                
                    xgb_chart = create_new_customer_chart(
                        xgb_new_churn,
                        xgb_new_retained,
                        "#173F7A"
                    )
                
                    st.plotly_chart(
                        xgb_chart,
                        use_container_width=True
                    )






elif selected_page == "Batch Prediction":

    st.markdown("## 📂 Batch Customer Churn Prediction")

    st.write(
        "Upload a CSV file containing customer information to "
        "generate churn predictions using Random Forest and XGBoost."
    )

    with st.container(key="batch_upload_section"):

        st.markdown("### 01 — Upload Customer Dataset")

        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type=["csv"],
            key=f"batch_uploader_{st.session_state.batch_uploader_version}"
        )

        st.caption(
            "Upload customer records with the required model input columns. "
            "The uploaded file will be used for predictions during this session."
        )

        if st.button("Clear Current Batch", type="secondary"):
            st.session_state.batch_uploaded_df = None
            st.session_state.batch_results = None
            st.session_state.batch_validation_df = None
            st.session_state.batch_validation_errors = []
            st.session_state.batch_file_id = None
            st.session_state.batch_file_name = None
            st.session_state.batch_uploader_version += 1
    
            st.rerun()

        if (uploaded_file is not None or st.session_state.batch_uploaded_df is not None):
            
            if uploaded_file is not None:
                st.success(
                    f"File selected: {uploaded_file.name}",
                    icon="✅"
                )
            else:
                st.info(
                    "Previously uploaded customer dataset restored "
                    "from the active session."
                )


            
            try:
                
                if uploaded_file is not None:
                
                    # Identify the uploaded CSV using its contents
                    file_bytes = uploaded_file.getvalue()
                    current_file_id = hashlib.sha256(file_bytes).hexdigest()
                
                    # Check whether the uploaded CSV has changed
                    if current_file_id != st.session_state.batch_file_id:
                
                        # Clear previous batch workspace results
                        st.session_state.batch_results = None
                        st.session_state.batch_validation_df = None
                        st.session_state.batch_validation_errors = []
                
                        # Update the current file identity
                        st.session_state.batch_file_id = current_file_id
                        st.session_state.batch_file_name = uploaded_file.name
                
                    # Load and preserve the current dataset
                    uploaded_df = pd.read_csv(uploaded_file)
                    st.session_state.batch_uploaded_df = uploaded_df.copy()
                
                else:
                    uploaded_df = st.session_state.batch_uploaded_df.copy()


                required_columns = [
                    "customerID",
                    "tenure",
                    "PhoneService",
                    "MultipleLines",
                    "InternetService",
                    "Contract",
                    "MonthlyCharges"
                ]

                addon_columns = [
                    "OnlineSecurity",
                    "OnlineBackup",
                    "DeviceProtection",
                    "TechSupport",
                    "StreamingTV",
                    "StreamingMovies"
                ]

                missing_columns = [
                    col for col in required_columns
                    if col not in uploaded_df.columns
                ]

                has_addon_count = "addon_count" in uploaded_df.columns
                has_all_addons = all(
                    col in uploaded_df.columns
                    for col in addon_columns
                )

                if not has_addon_count and not has_all_addons:
                    missing_columns.append(
                        "addon_count OR all six add-on service columns"
                    )

                if missing_columns:
                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing_columns)
                    )

                elif uploaded_df.empty:
                    st.error("The uploaded CSV contains no customer records.")

                else:
                    st.success(
                        f"CSV validation passed! "
                        f"{len(uploaded_df):,} customer records found."
                    )

                    st.markdown("### 02 — Uploaded Dataset Preview")

                    st.dataframe(
                        uploaded_df.head(10),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.caption(
                        f"Showing the first 10 records out of "
                        f"{len(uploaded_df):,} uploaded customers."
                    )
                    
                    # Step 3A — Data quality and model input validation

                    st.markdown("### 03 — Data Quality and Model Input Validation")

                    validation_df = uploaded_df.copy()

                    validation_errors = []

                    
                    # Customer ID validation
                    customer_ids = validation_df["customerID"].astype("string").str.strip()
                    
                    invalid_customer_ids = (
                        customer_ids.isna()
                        | customer_ids.eq("").fillna(False)
                    ).sum()
                    
                    if invalid_customer_ids > 0:
                        validation_errors.append(
                            f"customerID: {invalid_customer_ids} missing or blank value(s)."
                        )


                    # Numerical columns
                    numeric_columns = ["tenure", "MonthlyCharges"]

                    for col in numeric_columns:
                        validation_df[col] = pd.to_numeric(
                            validation_df[col], errors="coerce"
                        )

                        invalid_count = validation_df[col].isna().sum()

                        if invalid_count > 0:
                            validation_errors.append(
                                f"{col}: {invalid_count} missing or non-numeric value(s)."
                            )

                        negative_count = (validation_df[col] < 0).sum()

                        if negative_count > 0:
                            validation_errors.append(
                                f"{col}: {negative_count} negative value(s)."
                            )

                    # Tenure must be a whole number
                    invalid_tenure = (
                        validation_df["tenure"].notna()
                        & (validation_df["tenure"] % 1 != 0)
                    ).sum()

                    if invalid_tenure > 0:
                        validation_errors.append(
                            f"tenure: {invalid_tenure} non-integer value(s)."
                        )

                    # Categorical columns
                    valid_categories = {
                        "PhoneService": ["Yes", "No"],
                        "MultipleLines": ["Yes", "No", "No phone service"],
                        "InternetService": ["DSL", "Fiber optic", "No"],
                        "Contract": ["Month-to-month", "One year", "Two year"]
                    }

                    for col, accepted_values in valid_categories.items():

                        invalid_mask = ~validation_df[col].isin(accepted_values)
                        invalid_count = invalid_mask.sum()

                        if invalid_count > 0:
                            validation_errors.append(
                                f"{col}: {invalid_count} missing or invalid value(s)."
                            )

                    
                    
                    # Step 3B — Add-on validation and feature engineering

                    addon_columns = [
                        "OnlineSecurity",
                        "OnlineBackup",
                        "DeviceProtection",
                        "TechSupport",
                        "StreamingTV",
                        "StreamingMovies"
                    ]

                    # Check whether all six add-on columns are available
                    if all(col in validation_df.columns for col in addon_columns):

                        valid_addon_values = ["Yes", "No", "No internet service"]

                        for col in addon_columns:
                            invalid_count = (
                                ~validation_df[col].isin(valid_addon_values)
                            ).sum()

                            if invalid_count > 0:
                                validation_errors.append(
                                    f"{col}: {invalid_count} missing or invalid value(s)."
                                )

                        # Calculate addon_count only if add-on values are valid
                        addon_errors = [
                            error for error in validation_errors
                            if any(error.startswith(f"{col}:") for col in addon_columns)
                        ]

                        if not addon_errors:
                            validation_df["addon_count"] = (
                                validation_df[addon_columns] == "Yes"
                                ).sum(axis=1)

                    else:
                        # Use an existing addon_count column
                        validation_df["addon_count"] = pd.to_numeric(
                            validation_df["addon_count"],
                            errors="coerce"
                        )

                        invalid_addon_count = (
                            validation_df["addon_count"].isna()
                            | (validation_df["addon_count"] < 0)
                            | (validation_df["addon_count"] > 6)
                            | (validation_df["addon_count"] % 1 != 0)
                        ).sum()

                        if invalid_addon_count > 0:
                            validation_errors.append(
                                f"addon_count: {invalid_addon_count} invalid value(s). "
                                "Expected a whole number between 0 and 6."
                            )

                    # Step 3B — Logical consistency checks

                    # PhoneService = No requires MultipleLines = No phone service
                    invalid_phone_no = (
                        (validation_df["PhoneService"] == "No")
                        & (validation_df["MultipleLines"] != "No phone service")
                    ).sum()

                    if invalid_phone_no > 0:
                        validation_errors.append(
                            f"PhoneService/MultipleLines: {invalid_phone_no} "
                            "inconsistent record(s) where PhoneService is No."
                        )

                    # PhoneService = Yes requires MultipleLines = Yes or No
                    invalid_phone_yes = (
                        (validation_df["PhoneService"] == "Yes")
                        & (~validation_df["MultipleLines"].isin(["Yes", "No"]))
                    ).sum()

                    if invalid_phone_yes > 0:
                        validation_errors.append(
                            f"PhoneService/MultipleLines: {invalid_phone_yes} "
                            "inconsistent record(s) where PhoneService is Yes."
                        )

                    # InternetService = No requires addon_count = 0
                    if "addon_count" in validation_df.columns:
                        invalid_internet_no = (
                            (validation_df["InternetService"] == "No")
                            & (validation_df["addon_count"] > 0)
                        ).sum()

                        if invalid_internet_no > 0:
                            validation_errors.append(
                                f"InternetService/addon_count: {invalid_internet_no} "
                                "inconsistent record(s) without internet service."
                            )

                    # Final validation summary
                    if validation_errors:
                        st.error(
                            "Final data validation failed. "
                            "Please correct the reported issues before prediction."
                        )

                        for error in validation_errors:
                            st.write(f"• {error}")

                    else:
                        st.success(
                            "All data quality and model input checks passed!",
                            icon="✅"
                        )

                        st.markdown("#### Model-Ready Feature Preview")

                        model_features = [
                            "tenure",
                            "PhoneService",
                            "MultipleLines",
                            "InternetService",
                            "addon_count",
                            "Contract",
                            "MonthlyCharges"
                        ]

                        st.dataframe(
                            validation_df[model_features].head(10),
                            use_container_width=True,
                            hide_index=True
                        )

                        
                        # Step 4A — Generate Batch Predictions

                        st.markdown("### 04 — Generate Churn Predictions")

                        if st.button(
                            "Generate Predictions",
                            type="primary",
                            key="generate_batch_predictions"
                        ):
                                                
                            try:
                                # Use the seven validated model features
                                X_new = validation_df[model_features].copy()

                                
                                # Use the already loaded trained models
                                # rf_model and xgb_model are defined earlier in app.py

                                rf_threshold = rf_pipeline["threshold"]
                                xgb_threshold = xgb_pipeline["threshold"]

                                # Predict churn probabilities
                                rf_probabilities = rf_model.predict_proba(X_new)[:, 1]
                                xgb_probabilities = xgb_model.predict_proba(X_new)[:, 1]

                                # Apply saved classification thresholds
                                rf_predictions = (
                                    rf_probabilities >= rf_threshold
                                ).astype(int)

                                xgb_predictions = (
                                    xgb_probabilities >= xgb_threshold
                                ).astype(int)

                                # Build customer-level prediction results
                                batch_results = uploaded_df.copy()

                                batch_results["RF_Churn_Probability"] = rf_probabilities
                                batch_results["RF_Prediction"] = rf_predictions

                                batch_results["XGB_Churn_Probability"] = xgb_probabilities
                                batch_results["XGB_Prediction"] = xgb_predictions

                                batch_results["Flagged_By_Both"] = (
                                    (rf_predictions == 1)
                                    & (xgb_predictions == 1)
                                )

                                
                                # Step 4B — Create business-friendly display columns

                                batch_results["RF_Prediction_Label"] = (
                                    batch_results["RF_Prediction"]
                                    .map({1: "Churn", 0: "Retained"})
                                )

                                batch_results["XGB_Prediction_Label"] = (
                                    batch_results["XGB_Prediction"]
                                    .map({1: "Churn", 0: "Retained"})
                                )

                                batch_results["Both_Models_Label"] = (
                                    batch_results["Flagged_By_Both"]
                                    .map({True: "Yes", False: "No"})
                                )

                                
                                # Save generated predictions for the active session
                                st.session_state.batch_results = batch_results.copy()
                                
                            except Exception as e:
                                st.error(f"Unable to generate predictions: {e}")

                        if st.session_state.batch_results is not None:
                                                
                            batch_results = st.session_state.batch_results.copy()
                                
                            st.success(
                                f"Predictions available for {len(batch_results):,} customers!",
                                icon="✅"
                            )


                                

                            st.markdown("#### Customer-Level Prediction Results")

                                
                            # Prepare a separate DataFrame for display
                            display_columns = []
                                
                            if "customerID" in batch_results.columns:
                                display_columns.append("customerID")
                                
                            display_columns += [
                                "RF_Churn_Probability",
                                "RF_Prediction_Label",
                                "XGB_Churn_Probability",
                                "XGB_Prediction_Label",
                                "Both_Models_Label"
                            ]

                            display_df = batch_results[display_columns].copy()
                                
                            # Convert probabilities from decimals to percentages
                            display_df["RF_Churn_Probability"] *= 100
                            display_df["XGB_Churn_Probability"] *= 100
                                
                            # Rename columns for business users
                            display_df = display_df.rename(columns={
                                "customerID": "Customer ID",
                                "RF_Churn_Probability": "RF Churn Probability",
                                "RF_Prediction_Label": "RF Prediction",
                                "XGB_Churn_Probability": "XGB Churn Probability",
                                "XGB_Prediction_Label": "XGB Prediction",
                                "Both_Models_Label": "Flagged by Both"
                            })
                                
                            st.dataframe(
                                display_df,
                                use_container_width=True,
                                hide_index=True,
                                column_config={
                                    "RF Churn Probability": st.column_config.NumberColumn(
                                        "RF Churn Probability",
                                        format="%.2f%%"
                                    ),
                                    "XGB Churn Probability": st.column_config.NumberColumn(
                                        "XGB Churn Probability",
                                        format="%.2f%%"
                                    )
                                }
                            )

                            
                            if st.button("Add Predictions to Session", type="primary"):
                            
                                # Get the current batch predictions
                                new_predictions = st.session_state.batch_results.copy()
                            
                                # Get previously saved predictions
                                saved_predictions = st.session_state.new_customer_predictions.copy()
                            
                                # Combine existing and newly generated predictions
                                combined_predictions = pd.concat(
                                    [saved_predictions, new_predictions],
                                    ignore_index=True
                                )
                            
                                # Keep the latest prediction for each customer
                                combined_predictions = combined_predictions.drop_duplicates(
                                    subset=["customerID"],
                                    keep="last"
                                ).reset_index(drop=True)
                            
                                # Save the updated collection
                                st.session_state.new_customer_predictions = combined_predictions
                            
                                st.success(
                                    f"Predictions saved successfully! "
                                    f"Total unique customers in session: {len(combined_predictions):,}"
                                )

                                
                            st.caption(
                                "Churn probabilities are model estimates. "
                                "A prediction of 'Churn' means the probability meets "
                                "or exceeds that model's saved classification threshold."
                            )


                        




            except Exception as e:
                st.error(f"Unable to read the uploaded CSV: {e}")



# ============================================================
# INDIVIDUAL CUSTOMER PREDICTION
# ============================================================

elif selected_page == "Individual Prediction":

    st.title("Individual Customer Prediction")
    st.write(
        "Enter customer information to predict churn using "
        "Random Forest and XGBoost."
    )

    # --------------------------------------------------------
    # 1. Initialize persistent session state
    # --------------------------------------------------------

    defaults = {
        "customer_id": "",
        "tenure": 0,
        "MonthlyCharges": 0.0,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "Contract": "Month-to-month",
        "OnlineSecurity": False,
        "OnlineBackup": False,
        "DeviceProtection": False,
        "TechSupport": False,
        "StreamingTV": False,
        "StreamingMovies": False,
    }

    if "individual_form_values" not in st.session_state:
        st.session_state.individual_form_values = defaults.copy()

    

    form = st.session_state.individual_form_values

    # --------------------------------------------------------
    # 2. Customer information
    # --------------------------------------------------------

    st.markdown("### 01 | Customer Information")

    with st.container(border=True):

        # Remove old widget keys when entering the page with saved form values.
        # The widgets will then initialize from the persistent dictionary.
        widget_keys = [
            "individual_customer_id_widget",
            "individual_tenure_widget",
            "individual_charges_widget",
            "individual_phone_widget",
            "individual_internet_widget",
            "individual_lines_widget",
            "individual_lines_disabled_widget",
            "individual_contract_widget",
            "individual_security_widget",
            "individual_backup_widget",
            "individual_device_widget",
            "individual_support_widget",
            "individual_tv_widget",
            "individual_movies_widget",
        ]

        if st.session_state.get("_individual_last_page") != "Individual Prediction":
            for widget_key in widget_keys:
                st.session_state.pop(widget_key, None)
        
        st.session_state["_individual_last_page"] = "Individual Prediction"

        customer_id = st.text_input(
            "Customer ID",
            value=form["customer_id"],
            key="individual_customer_id_widget"
        )

        col1, col2 = st.columns(2, gap="medium")

        with col1:

            tenure = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=120,
                value=int(form["tenure"]),
                step=1,
                key="individual_tenure_widget"
            )

            phone_options = ["Yes", "No"]

            phone_service = st.selectbox(
                "Phone Service",
                phone_options,
                index=phone_options.index(form["PhoneService"]),
                key="individual_phone_widget"
            )

            internet_options = ["DSL", "Fiber optic", "No"]

            internet_service = st.selectbox(
                "Internet Service",
                internet_options,
                index=internet_options.index(form["InternetService"]),
                key="individual_internet_widget"
            )

        with col2:

            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                value=float(form["MonthlyCharges"]),
                step=1.0,
                format="%.2f",
                key="individual_charges_widget"
            )

            if phone_service == "No":
                multiple_lines = "No phone service"

                st.selectbox(
                    "Multiple Lines",
                    ["No phone service"],
                    disabled=True,
                    key="individual_lines_disabled_widget"
                )
            else:
                line_options = ["No", "Yes"]
                previous_lines = form["MultipleLines"]

                if previous_lines not in line_options:
                    previous_lines = "No"

                multiple_lines = st.selectbox(
                    "Multiple Lines",
                    line_options,
                    index=line_options.index(previous_lines),
                    key="individual_lines_widget"
                )

            contract_options = [
                "Month-to-month",
                "One year",
                "Two year"
            ]

            contract = st.selectbox(
                "Contract",
                contract_options,
                index=contract_options.index(form["Contract"]),
                key="individual_contract_widget"
            )

        st.markdown("#### Additional Services")

        addon_col1, addon_col2 = st.columns(2)

        no_internet = internet_service == "No"

        with addon_col1:

            online_security = st.checkbox(
                "Online Security",
                value=form["OnlineSecurity"] if not no_internet else False,
                disabled=no_internet,
                key="individual_security_widget"
            )

            online_backup = st.checkbox(
                "Online Backup",
                value=form["OnlineBackup"] if not no_internet else False,
                disabled=no_internet,
                key="individual_backup_widget"
            )

            device_protection = st.checkbox(
                "Device Protection",
                value=form["DeviceProtection"] if not no_internet else False,
                disabled=no_internet,
                key="individual_device_widget"
            )

        with addon_col2:

            tech_support = st.checkbox(
                "Tech Support",
                value=form["TechSupport"] if not no_internet else False,
                disabled=no_internet,
                key="individual_support_widget"
            )

            streaming_tv = st.checkbox(
                "Streaming TV",
                value=form["StreamingTV"] if not no_internet else False,
                disabled=no_internet,
                key="individual_tv_widget"
            )

            streaming_movies = st.checkbox(
                "Streaming Movies",
                value=form["StreamingMovies"] if not no_internet else False,
                disabled=no_internet,
                key="individual_movies_widget"
            )

    # --------------------------------------------------------
    # 3. Preserve inputs independently of widget state
    # --------------------------------------------------------

    addon_count = sum([
        online_security,
        online_backup,
        device_protection,
        tech_support,
        streaming_tv,
        streaming_movies
    ])

    current_inputs = {
        "customer_id": customer_id.strip(),
        "tenure": int(tenure),
        "MonthlyCharges": float(monthly_charges),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "Contract": contract,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies
    }

    st.session_state.individual_form_values = current_inputs.copy()

    # Invalidate only when actual customer inputs change.
    saved_inputs = st.session_state.individual_prediction_inputs

    if (
        st.session_state.individual_prediction_result is not None
        and saved_inputs != current_inputs
    ):
        st.session_state.individual_prediction_result = None
        st.session_state.individual_prediction_inputs = None

        st.info(
            "Customer information has changed. "
            "Generate predictions again to see updated results."
        )

    # --------------------------------------------------------
    # 4. Generate prediction
    # --------------------------------------------------------

    st.markdown("### 02 | Generate Prediction")

    if st.button(
        "Generate Prediction",
        type="primary",
        key="generate_individual_prediction"
    ):

        if not customer_id.strip():
            st.error("Please enter a Customer ID.")

        elif monthly_charges <= 0:
            st.error(
                "Monthly Charges must be greater than zero."
            )

        else:

            individual_input = pd.DataFrame([{
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "addon_count": addon_count,
                "Contract": contract,
                "MonthlyCharges": monthly_charges
            }])

            try:

                rf_probability = float(
                    rf_pipeline["model"].predict_proba(
                        individual_input
                    )[0, 1]
                )

                xgb_probability = float(
                    xgb_pipeline["model"].predict_proba(
                        individual_input
                    )[0, 1]
                )

                rf_prediction = int(
                    rf_probability >= rf_pipeline["threshold"]
                )

                xgb_prediction = int(
                    xgb_probability >= xgb_pipeline["threshold"]
                )

                st.session_state.individual_prediction_result = {
                    "customerID": customer_id.strip(),
                    "RF_Churn_Probability": rf_probability,
                    "RF_Prediction": rf_prediction,
                    "XGB_Churn_Probability": xgb_probability,
                    "XGB_Prediction": xgb_prediction,
                    "Flagged_By_Both": int(
                        rf_prediction == 1 and xgb_prediction == 1
                    )
                }

                st.session_state.individual_prediction_inputs = (
                    current_inputs.copy()
                )

                st.success("Predictions generated successfully!")

            except Exception as e:
                st.error(f"Unable to generate predictions: {e}")

    # --------------------------------------------------------
    # 5. Display persistent prediction results
    # --------------------------------------------------------

    result = st.session_state.individual_prediction_result

    if result is not None:

        st.markdown("### 03 | Prediction Results")

        def individual_prediction_card(
            model_name, prediction, probability, color
        ):
            outcome = "Churn" if prediction == 1 else "Retained"

            return f"""
            <div style="
                background-color:#F1F6FF;
                border:1px solid #C9DAF5;
                border-radius:12px;
                padding:22px;
                min-height:200px;
                box-sizing:border-box;
            ">
                <div style="
                    color:{color};
                    font-size:18px;
                    font-weight:700;
                    margin-bottom:18px;
                ">
                    {model_name}
                </div>

                <div style="color:#526581;font-size:14px;">
                    Predicted Outcome
                </div>

                <div style="
                    color:#173F7A;
                    font-size:26px;
                    font-weight:700;
                    margin-bottom:16px;
                ">
                    {outcome}
                </div>

                <hr style="
                    border:none;
                    border-top:1px solid #C9DAF5;
                    margin-bottom:14px;
                ">

                <div style="color:#526581;font-size:14px;">
                    Churn Probability
                </div>

                <div style="
                    color:{color};
                    font-size:30px;
                    font-weight:700;
                ">
                    {probability:.2%}
                </div>
            </div>
            """

        result_col1, result_col2 = st.columns(
            2, gap="medium"
        )

        with result_col1:
            st.html(individual_prediction_card(
                "Random Forest",
                result["RF_Prediction"],
                result["RF_Churn_Probability"],
                "#2563EB"
            ))

        with result_col2:
            st.html(individual_prediction_card(
                "XGBoost",
                result["XGB_Prediction"],
                result["XGB_Churn_Probability"],
                "#173F7A"
            ))

        # ----------------------------------------------------
        # 6. Add prediction to shared session collection
        # ----------------------------------------------------

        st.markdown("#### Save Customer Prediction")

        if st.button(
            "Add Prediction to Session",
            type="primary",
            key="save_individual_prediction"
        ):

            individual_df = pd.DataFrame([result.copy()])

            saved_df = (
                st.session_state.new_customer_predictions.copy()
            )

            combined_df = pd.concat(
                [saved_df, individual_df],
                ignore_index=True
            )

            # Replace an existing customer's previous prediction
            combined_df = combined_df.drop_duplicates(
                subset=["customerID"],
                keep="last"
            ).reset_index(drop=True)

            st.session_state.new_customer_predictions = (
                combined_df.copy()
            )

            st.success(
                f"Customer {result['customerID']} saved! "
                f"Total unique customers in session: "
                f"{len(combined_df):,}"
            )


elif selected_page == "Retention Insights":

    st.title("Retention Insights")

    st.write(
        "Evaluate the potential financial impact of customer "
        "retention campaigns using held-out test-set predictions."
    )

    st.markdown("### 01 | Campaign Configuration")

    with st.container(border=True):

        input_col1, input_col2 = st.columns(2, gap="medium")

        with input_col1:
            retention_cost = st.number_input(
                "Retention Cost per Contacted Customer ($)",
                min_value=0.0,
                value=50.0,
                step=5.0,
                format="%.2f",
                key="retention_cost"
            )

        with input_col2:
            value_saved = st.number_input(
                "Value Saved per Retained Customer ($)",
                min_value=0.0,
                value=500.0,
                step=25.0,
                format="%.2f",
                key="retention_value_saved"
            )

        campaign_success_rate = st.slider(
            "Retention Campaign Success Rate (%)",
            min_value=0,
            max_value=100,
            value=30,
            step=5,
            key="retention_success_rate"
        )

        st.info(
            "Campaign costs apply to every contacted customer. "
            "The assumed success rate applies only to targeted "
            "customers who would otherwise churn. "
            "Financial results are simulated estimates."
        )

        
        # --------------------------------------------------------
        # 02 | Retention Campaign Financial Calculations
        # --------------------------------------------------------
        
    # Load actual churn labels from held-out test set
    y_test = load_test_labels()["actual_churn"].to_numpy()
        
    # Ensure predictions and actual labels have matching lengths
    if not (
        len(y_test) == len(rf_predictions) == len(xgb_predictions)
    ):
        st.error(
            "Test labels and model predictions have mismatched lengths."
        )
        st.stop()

    # Convert campaign success rate from percentage to decimal
    success_rate = campaign_success_rate / 100


    def calculate_retention_metrics(
        actual, predicted, retention_cost, value_saved, success_rate
    ):
        # Customers correctly predicted to churn
        true_positives = int(
            ((actual == 1) & (predicted == 1)).sum()
        )
        
        # Customers incorrectly predicted to churn
        false_positives = int(
            ((actual == 0) & (predicted == 1)).sum()
        )
        
        customers_contacted = true_positives + false_positives
        
        expected_saved = true_positives * success_rate
        
        campaign_expenditure = customers_contacted * retention_cost
        
        expected_value_saved = expected_saved * value_saved
        
        net_financial_benefit = (
            expected_value_saved - campaign_expenditure
        )
        
        roi = (
            (net_financial_benefit / campaign_expenditure) * 100
            if campaign_expenditure > 0
            else None
        )
        
        targeting_precision = (
            (true_positives / customers_contacted) * 100
            if customers_contacted > 0
            else None
        )

        return {
            "Customers Contacted": customers_contacted,
            "Actual Churners Targeted": true_positives,
            "False Positives": false_positives,
            "Expected Customers Saved": expected_saved,
            "Campaign Expenditure": campaign_expenditure,
            "Expected Value Saved": expected_value_saved,
            "Net Financial Benefit": net_financial_benefit,
            "ROI (%)": roi,
            "Targeting Precision (%)": targeting_precision
        }


    # Random Forest retention metrics
    rf_retention_metrics = calculate_retention_metrics(
        y_test,
        rf_predictions,
        retention_cost,
        value_saved,
        success_rate
    )
            
    # XGBoost retention metrics
    xgb_retention_metrics = calculate_retention_metrics(
        y_test,
        xgb_predictions,
        retention_cost,
        value_saved,
        success_rate
    )
            
    #
    # --------------------------------------------------------
    # 02 | Model-Level Retention Impact
    # --------------------------------------------------------

    st.markdown("### 02 | Model-Level Retention Impact")
    
    
    
    def retention_kpi(label, value):
        return f"""
        <div style="
            background-color:#FFFFFF;
            border:2px solid #AAC5EB;
            border-radius:16px;
            padding:20px;
            min-height:135px;
            box-sizing:border-box;
            display:flex;
            flex-direction:column;
            justify-content:space-between;
        ">
            <div style="
                color:#475569;
                font-size:15px;
                font-weight:400;
                margin-bottom:16px;
            ">
                {label}
            </div>
    
            <div style="
                color:#173F7A;
                font-size:30px;
                font-weight:700;
            ">
                {value}
            </div>
        </div>
        """



    def display_retention_model_panel(model_name, threshold, metrics):
    
        with st.container(border=True):
    
            st.markdown(f"#### {model_name}")
            st.caption(f"Classification Threshold: {threshold:.2f}")
    
            kpi_col1, kpi_col2 = st.columns(2, gap="small")
    
            with kpi_col1:
                st.html(retention_kpi(
                    "Customers Contacted",
                    f"{metrics['Customers Contacted']:,}"
                ))
    
            with kpi_col2:
                st.html(retention_kpi(
                    "Expected Customers Saved",
                    f"{metrics['Expected Customers Saved']:,.1f}"
                ))
    
            kpi_col3, kpi_col4 = st.columns(2, gap="small")
    
            with kpi_col3:
                st.html(retention_kpi(
                    "Campaign Expenditure",
                    f"${metrics['Campaign Expenditure']:,.2f}"
                ))
    
            with kpi_col4:
                st.html(retention_kpi(
                    "Expected Value Saved",
                    f"${metrics['Expected Value Saved']:,.2f}"
                ))
    
            kpi_col5, kpi_col6 = st.columns(2, gap="small")
    
            with kpi_col5:
                st.html(retention_kpi(
                    "Net Financial Benefit",
                    f"${metrics['Net Financial Benefit']:,.2f}"
                ))

            with kpi_col6:
                st.html(retention_kpi(
                    "ROI",
                    (
                        f"{metrics['ROI (%)']:.2f}%"
                        if metrics["ROI (%)"] is not None
                        else "N/A"
                    )
                ))
    
            st.divider()
    
            st.caption(
                f"Actual Churners Targeted: "
                f"{metrics['Actual Churners Targeted']:,}"
            )
    
            precision = metrics["Targeting Precision (%)"]
    
            st.caption(
                "Targeting Precision: "
                + (
                    f"{precision:.2f}%"
                    if precision is not None
                    else "N/A"
                )
            )


    rf_col, xgb_col = st.columns(2, gap="medium")

    with rf_col:
        display_retention_model_panel(
            "Random Forest",
            rf_threshold,
            rf_retention_metrics
        )

    with xgb_col:
        display_retention_model_panel(
            "XGBoost",
            xgb_threshold,
            xgb_retention_metrics
        )

    
    # --------------------------------------------------------
    # 03 | Financial Impact Comparison
    # --------------------------------------------------------
    
    st.markdown("### 03 | Financial Impact Comparison")
    
    # Prepare comparison data from existing calculations
    financial_comparison_df = pd.DataFrame({
        "Model": ["Random Forest", "XGBoost"],
        "Campaign Expenditure": [
            rf_retention_metrics["Campaign Expenditure"],
            xgb_retention_metrics["Campaign Expenditure"]
        ],
        "Expected Value Saved": [
            rf_retention_metrics["Expected Value Saved"],
            xgb_retention_metrics["Expected Value Saved"]
        ],
        "Net Financial Benefit": [
            rf_retention_metrics["Net Financial Benefit"],
            xgb_retention_metrics["Net Financial Benefit"]
        ],
        "ROI (%)": [
            rf_retention_metrics["ROI (%)"],
            xgb_retention_metrics["ROI (%)"]
        ]
    })

    expenditure_color = "#94A3B8"
    value_saved_color = "#2563EB"
    net_benefit_color = "#173F7A"
    roi_color = "#2563EB"
    
    # --------------------------------------------------------
    # Chart 1: Campaign Expenditure vs Expected Value Saved
    # --------------------------------------------------------

    with st.container(border=True):
    
        st.markdown(
            "#### Campaign Expenditure vs. Expected Value Saved"
        )
    
        fig_campaign = go.Figure()
    
        fig_campaign.add_trace(go.Bar(
            x=financial_comparison_df["Model"],
            y=financial_comparison_df["Campaign Expenditure"],
            name="Campaign Expenditure",
            marker_color=expenditure_color,
            text=financial_comparison_df["Campaign Expenditure"],
            texttemplate="$%{text:,.0f}",
            textposition="outside"
        ))
    
        fig_campaign.add_trace(go.Bar(
            x=financial_comparison_df["Model"],
            y=financial_comparison_df["Expected Value Saved"],
            name="Expected Value Saved",
            marker_color=value_saved_color,
            text=financial_comparison_df["Expected Value Saved"],
            texttemplate="$%{text:,.0f}",
            textposition="outside"
        ))

        
        fig_campaign.update_layout(
            barmode="group",
            height=400,
            margin=dict(l=35, r=35, t=50, b=35),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font=dict(
                family="Arial",
                size=14,
                color="#526581"
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.08,
                xanchor="center",
                x=0.5
            ),
            xaxis=dict(
                title=None,
                showline=False,
                showgrid=False,
                tickfont=dict(size=13, color="#526581")
            ),
            yaxis=dict(
                title="Amount ($)",
                tickprefix="$",
                gridcolor="#E3ECFA",
                zeroline=False,
                tickfont=dict(size=12, color="#526581")
            )
        )

    
        st.plotly_chart(
            fig_campaign,
            use_container_width=True
        )

    # --------------------------------------------------------
    # Charts 2 and 3: Net Benefit and ROI
    # --------------------------------------------------------
    
    chart_col1, chart_col2 = st.columns(2, gap="medium")
    
    with chart_col1:
    
        with st.container(border=True):
    
            st.markdown("#### Net Financial Benefit")
    
            fig_net = go.Figure()
    
            fig_net.add_trace(go.Bar(
                x=financial_comparison_df["Model"],
                y=financial_comparison_df["Net Financial Benefit"],
                marker_color=net_benefit_color,
                text=financial_comparison_df["Net Financial Benefit"],
                texttemplate="$%{text:,.0f}",
                textposition="outside",
                showlegend=False
            ))
    
            
            fig_net.update_layout(
                height=360,
                margin=dict(l=35, r=35, t=40, b=35),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(
                    family="Arial",
                    size=14,
                    color="#526581"
                ),
                xaxis=dict(
                    title=None,
                    showline=False,
                    showgrid=False,
                    tickfont=dict(size=13, color="#526581")
                ),
                yaxis=dict(
                    title="Net Benefit ($)",
                    tickprefix="$",
                    gridcolor="#E3ECFA",
                    zeroline=True,
                    zerolinecolor="#CBD5E1",
                    tickfont=dict(size=12, color="#526581")
                )
            )

    
            st.plotly_chart(
                fig_net,
                use_container_width=True
            )

    with chart_col2:
    
        with st.container(border=True):
    
            st.markdown("#### Return on Investment (ROI)")
    
            fig_roi = go.Figure()
    
            fig_roi.add_trace(go.Bar(
                x=financial_comparison_df["Model"],
                y=financial_comparison_df["ROI (%)"],
                marker_color=roi_color,
                text=financial_comparison_df["ROI (%)"],
                texttemplate="%{text:.2f}%",
                textposition="outside",
                showlegend=False
            ))
    
            
            fig_roi.update_layout(
                height=360,
                margin=dict(l=35, r=35, t=40, b=35),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(
                    family="Arial",
                    size=14,
                    color="#526581"
                ),
                xaxis=dict(
                    title=None,
                    showline=False,
                    showgrid=False,
                    tickfont=dict(size=13, color="#526581")
                ),
                yaxis=dict(
                    title="ROI (%)",
                    ticksuffix="%",
                    gridcolor="#E3ECFA",
                    zeroline=True,
                    zerolinecolor="#CBD5E1",
                    tickfont=dict(size=12, color="#526581")
                )
            )

    
            st.plotly_chart(
                fig_roi,
                use_container_width=True
            )

    
    # --------------------------------------------------------
    # 04 | Dynamic Business Interpretation
    # --------------------------------------------------------
    
    st.markdown("### 04 | Business Interpretation")
    
    rf_net = rf_retention_metrics["Net Financial Benefit"]
    xgb_net = xgb_retention_metrics["Net Financial Benefit"]
    
    rf_roi = rf_retention_metrics["ROI (%)"]
    xgb_roi = xgb_retention_metrics["ROI (%)"]
    
    rf_saved = rf_retention_metrics["Expected Customers Saved"]
    xgb_saved = xgb_retention_metrics["Expected Customers Saved"]
    
    rf_targeted = rf_retention_metrics["Actual Churners Targeted"]
    xgb_targeted = xgb_retention_metrics["Actual Churners Targeted"]
    
    rf_contacted = rf_retention_metrics["Customers Contacted"]
    xgb_contacted = xgb_retention_metrics["Customers Contacted"]


    with st.container(border=True):
    
        # ----------------------------------------------------
        # 1. Financial Performance
        # ----------------------------------------------------
    
        st.markdown("#### Financial Performance")
    
        net_difference = abs(rf_net - xgb_net)
    
        if rf_net > xgb_net:
            st.write(
                f"**Random Forest generates the higher estimated "
                f"net financial benefit.** "
                f"It delivers ${rf_net:,.2f}, compared with "
                f"${xgb_net:,.2f} for XGBoost, "
                f"an advantage of ${net_difference:,.2f}."
            )
    
        elif xgb_net > rf_net:
            st.write(
                f"**XGBoost generates the higher estimated "
                f"net financial benefit.** "
                f"It delivers ${xgb_net:,.2f}, compared with "
                f"${rf_net:,.2f} for Random Forest, "
                f"an advantage of ${net_difference:,.2f}."
            )

        else:
            st.write(
                "**Both models generate the same estimated "
                "net financial benefit** "
                f"of ${rf_net:,.2f}."
            )
    
        st.divider()
    
        # ----------------------------------------------------
        # 2. Customer Retention Impact
        # ----------------------------------------------------

        st.markdown("#### Customer Retention Impact")
    
        saved_difference = abs(rf_saved - xgb_saved)
    
        if rf_saved > xgb_saved:
            st.write(
                f"**Random Forest is expected to save more customers.** "
                f"It identifies {rf_targeted:,} actual churners "
                f"and is expected to retain {rf_saved:,.1f} customers, "
                f"compared with {xgb_saved:,.1f} for XGBoost. "
                f"That represents {saved_difference:,.1f} additional "
                f"expected customers retained."
            )
    
        elif xgb_saved > rf_saved:
            st.write(
                f"**XGBoost is expected to save more customers.** "
                f"It identifies {xgb_targeted:,} actual churners "
                f"and is expected to retain {xgb_saved:,.1f} customers, "
                f"compared with {rf_saved:,.1f} for Random Forest. "
                f"That represents {saved_difference:,.1f} additional "
                f"expected customers retained."
            )
    
        else:
            st.write(
                "**Both models are expected to save the same "
                f"number of customers:** {rf_saved:,.1f}."
            )

        st.divider()
    
        # ----------------------------------------------------
        # 3. Business Recommendation
        # ----------------------------------------------------
    
        st.markdown("#### Business Recommendation")

        if rf_net <= 0 and xgb_net <= 0:
    
            st.warning(
                "Neither model generates a positive estimated "
                "net financial benefit under the current campaign "
                "assumptions. Consider reducing retention costs, "
                "improving campaign effectiveness, or revisiting "
                "the targeting strategy before launching."
            )
    
        elif rf_net > xgb_net:
    
            st.success(
                "Random Forest is the preferred model when "
                "maximizing estimated net financial benefit "
                "under the current assumptions."
            )
    
        elif xgb_net > rf_net:
    
            st.success(
                "XGBoost is the preferred model when "
                "maximizing estimated net financial benefit "
                "under the current assumptions."
            )
    
        else:
    
            st.info(
                "Both models deliver equal estimated net "
                "financial benefit. Compare customer coverage, "
                "ROI, and operational requirements before "
                "selecting a retention strategy."
            )

        # ----------------------------------------------------
        # 4. ROI Comparison
        # ----------------------------------------------------
    
        if rf_roi is not None and xgb_roi is not None:
    
            if rf_roi > xgb_roi:
                st.write(
                    f"**ROI comparison:** Random Forest achieves "
                    f"{rf_roi:.2f}% ROI versus {xgb_roi:.2f}% "
                    f"for XGBoost."
                )
    
            elif xgb_roi > rf_roi:
                st.write(
                    f"**ROI comparison:** XGBoost achieves "
                    f"{xgb_roi:.2f}% ROI versus {rf_roi:.2f}% "
                    f"for Random Forest."
                )
    
            else:
                st.write(
                    f"**ROI comparison:** Both models achieve "
                    f"{rf_roi:.2f}% ROI."
                )
    
        st.caption(
            "These recommendations are based on simulated "
            "campaign outcomes using held-out test-set labels. "
            "Actual retention effectiveness and financial "
            "returns would require validation through a "
            "real-world campaign or controlled experiment."
        )



elif selected_page == "Model Performance":

    st.title("Model Performance")

    st.write(
        "Evaluate Random Forest and XGBoost on held-out test "
        "data using their saved classification thresholds."
    )

    # --------------------------------------------------------
    # 01 | Model Evaluation Overview
    # --------------------------------------------------------

    st.markdown("### 01 | Model Evaluation Overview")

    with st.container(border=True):

        def performance_overview_kpi(label, value):
            return f"""
            <div style="
                background-color:#FFFFFF;
                border:2px solid #AAC5EB;
                border-radius:16px;
                padding:20px;
                min-height:135px;
                box-sizing:border-box;
                display:flex;
                flex-direction:column;
                justify-content:space-between;
            ">
                <div style="
                    color:#526581;
                    font-size:15px;
                ">
                    {label}
                </div>

                <div style="
                    color:#173F7A;
                    font-size:30px;
                    font-weight:700;
                ">
                    {value}
                </div>
            </div>
            """

        overview_col1, overview_col2, overview_col3 = st.columns(
            3, gap="medium"
        )

        with overview_col1:
            st.html(performance_overview_kpi(
                "Test Set Customers",
                f"{len(X_test):,}"
            ))

        with overview_col2:
            st.html(performance_overview_kpi(
                "Random Forest Threshold",
                f"{rf_threshold:.2f}"
            ))

        with overview_col3:
            st.html(performance_overview_kpi(
                "XGBoost Threshold",
                f"{xgb_threshold:.2f}"
            ))

        st.caption(
            "All model evaluations use the same held-out test "
            "dataset. Classification predictions are generated "
            "using each model's saved decision threshold."
        )

        
        # --------------------------------------------------------
        # 02 | Classification Performance Metrics
        # --------------------------------------------------------
        
        st.markdown("### 02 | Classification Performance Metrics")
        
        # Load actual churn labels from the held-out test set
        y_test = load_test_labels()["actual_churn"].to_numpy()
        
        # Validate dataset alignment by row count
        if not (
            len(y_test) == len(rf_predictions) == len(xgb_predictions)
            == len(rf_probabilities) == len(xgb_probabilities)
        ):
            st.error("Test labels and model predictions have mismatched lengths.")
            st.stop()

        # Calculate evaluation metrics
        def calculate_classification_metrics(actual, predicted, probabilities):
            return {
                "Accuracy": accuracy_score(actual, predicted),
                "Precision": precision_score(actual, predicted, zero_division=0),
                "Recall": recall_score(actual, predicted, zero_division=0),
                "F1-score": f1_score(actual, predicted, zero_division=0),
                "ROC-AUC": roc_auc_score(actual, probabilities)
            }

        rf_performance = calculate_classification_metrics(
            y_test, rf_predictions, rf_probabilities
        )
        
        xgb_performance = calculate_classification_metrics(
            y_test, xgb_predictions, xgb_probabilities
        )

        # Prepare comparison table
        performance_df = pd.DataFrame({
            "Metric": list(rf_performance.keys()),
            "Random Forest": [
                rf_performance[metric] for metric in rf_performance
            ],
            "XGBoost": [
                xgb_performance[metric] for metric in xgb_performance
            ]
        })

        # Display metrics as percentages
        display_performance_df = performance_df.copy()
        
        for column in ["Random Forest", "XGBoost"]:
            display_performance_df[column] = (
                display_performance_df[column] * 100
            ).map(lambda value: f"{value:.2f}%")
        
        with st.container(border=True):
            st.markdown("#### Model Performance Comparison")
        
            st.dataframe(
                display_performance_df,
                hide_index=True,
                use_container_width=True
            )
        
            st.caption(
                "Accuracy, precision, recall, and F1-score use each "
                "model's saved classification threshold. ROC-AUC uses "
                "predicted probabilities across all possible thresholds."
            )
        

        
        # --------------------------------------------------------
        # 03 | Confusion Matrix Analysis
        # --------------------------------------------------------
        
        st.markdown("### 03 | Confusion Matrix Analysis")
                
        rf_cm = confusion_matrix(y_test, rf_predictions, labels=[0, 1])
        xgb_cm = confusion_matrix(y_test, xgb_predictions, labels=[0, 1])


        def display_confusion_matrix(cm, model_name, color_scale):
        
            tn, fp, fn, tp = cm.ravel()
        
            labels = [
                [f"TN<br>{tn:,}", f"FP<br>{fp:,}"],
                [f"FN<br>{fn:,}", f"TP<br>{tp:,}"]
            ]
        
            fig = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Predicted Retained", "Predicted Churn"],
                    y=["Actual Retained", "Actual Churn"],
                    text=labels,
                    texttemplate="%{text}",
                    textfont=dict(size=17),
                    colorscale=color_scale,
                    showscale=False,
                    hovertemplate=(
                        "Actual: %{y}<br>"
                        "Predicted: %{x}<br>"
                        "Customers: %{z:,}<extra></extra>"
                    )
                )
            )

            fig.update_layout(
                height=380,
                margin=dict(l=25, r=25, t=20, b=25),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(
                    family="Arial",
                    size=13,
                    color="#526581"
                ),
                xaxis=dict(
                    title="Predicted Class",
                    side="bottom"
                ),
                yaxis=dict(
                    title="Actual Class",
                    autorange="reversed"
                )
            )

            with st.container(border=True):
                st.markdown(f"#### {model_name}")
        
                st.plotly_chart(
                    fig,
                    use_container_width=True
                )
        
                st.caption(
                    f"True Positives: {tp:,} | "
                    f"False Positives: {fp:,} | "
                    f"False Negatives: {fn:,} | "
                    f"True Negatives: {tn:,}"
                )


        cm_col1, cm_col2 = st.columns(2, gap="medium")
        
        with cm_col1:
            display_confusion_matrix(
                rf_cm,
                "Random Forest",
                "Blues"
            )
        
        with cm_col2:
            display_confusion_matrix(
                xgb_cm,
                "XGBoost",
                "Blues"
            )


        
        # --------------------------------------------------------
        # 04 | ROC and Precision-Recall Analysis
        # --------------------------------------------------------
        
        st.markdown("### 04 | ROC and Precision-Recall Analysis")
        
        # ROC curve data
        rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_probabilities)
        xgb_fpr, xgb_tpr, _ = roc_curve(y_test, xgb_probabilities)

        with st.container(border=True):
        
            st.markdown("#### ROC Curve Comparison")
        
            fig_roc = go.Figure()
        
            fig_roc.add_trace(go.Scatter(
                x=rf_fpr,
                y=rf_tpr,
                mode="lines",
                name=f"Random Forest (AUC: {rf_performance['ROC-AUC']:.3f})",
                line=dict(color="#2563EB", width=3)
            ))
        
            fig_roc.add_trace(go.Scatter(
                x=xgb_fpr,
                y=xgb_tpr,
                mode="lines",
                name=f"XGBoost (AUC: {xgb_performance['ROC-AUC']:.3f})",
                line=dict(color="#173F7A", width=3)
            ))
        
            fig_roc.add_trace(go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Classifier",
                line=dict(color="#94A3B8", dash="dash", width=2)
            ))

            fig_roc.update_layout(
                height=430,
                margin=dict(l=40, r=30, t=35, b=40),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(family="Arial", size=13, color="#526581"),
                xaxis=dict(
                    title="False Positive Rate",
                    range=[0, 1],
                    gridcolor="#E3ECFA"
                ),
                yaxis=dict(
                    title="True Positive Rate (Recall)",
                    range=[0, 1],
                    gridcolor="#E3ECFA"
                ),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="center",
                    x=0.5
                )
            )

            st.plotly_chart(fig_roc, use_container_width=True)

        
        # Precision-Recall curve data
        rf_precision_curve, rf_recall_curve, _ = precision_recall_curve(
            y_test, rf_probabilities
        )
        
        xgb_precision_curve, xgb_recall_curve, _ = precision_recall_curve(
            y_test, xgb_probabilities
        )

        rf_ap = average_precision_score(y_test, rf_probabilities)
        xgb_ap = average_precision_score(y_test, xgb_probabilities)

        with st.container(border=True):
        
            st.markdown("#### Precision–Recall Curve Comparison")
        
            fig_pr = go.Figure()
        
            fig_pr.add_trace(go.Scatter(
                x=rf_recall_curve,
                y=rf_precision_curve,
                mode="lines",
                name=f"Random Forest (AP: {rf_ap:.3f})",
                line=dict(color="#2563EB", width=3)
            ))
        
            fig_pr.add_trace(go.Scatter(
                x=xgb_recall_curve,
                y=xgb_precision_curve,
                mode="lines",
                name=f"XGBoost (AP: {xgb_ap:.3f})",
                line=dict(color="#173F7A", width=3)
            ))

            # Baseline precision equals churn prevalence in the test set
            churn_prevalence = y_test.mean()
        
            fig_pr.add_hline(
                y=churn_prevalence,
                line_dash="dash",
                line_color="#94A3B8",
                annotation_text="Baseline Churn Rate",
                annotation_position="bottom right"
            )
        
            fig_pr.update_layout(
                height=430,
                margin=dict(l=40, r=30, t=35, b=40),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(family="Arial", size=13, color="#526581"),
                xaxis=dict(
                    title="Recall",
                    range=[0, 1],
                    gridcolor="#E3ECFA"
                ),
                yaxis=dict(
                    title="Precision",
                    range=[0, 1],
                    gridcolor="#E3ECFA"
                ),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="center",
                    x=0.5
                )
            )

            st.plotly_chart(fig_pr, use_container_width=True)
        
            st.caption(
                "ROC-AUC measures discrimination across thresholds. "
                "Average Precision (AP) summarizes precision-recall "
                "performance across thresholds. These curves use "
                "predicted probabilities rather than only the saved "
                "classification thresholds."
            )

        
        # --------------------------------------------------------
        # 05 | Model Performance Interpretation
        # --------------------------------------------------------
        
        st.markdown("### 05 | Model Performance Interpretation")
        
        # Extract confusion matrix values
        rf_tn, rf_fp, rf_fn, rf_tp = rf_cm.ravel()
        xgb_tn, xgb_fp, xgb_fn, xgb_tp = xgb_cm.ravel()
        
        # Calculate differences in prediction errors
        fn_difference = abs(int(rf_fn) - int(xgb_fn))
        fp_difference = abs(int(rf_fp) - int(xgb_fp))

        with st.container(border=True):
        
            # ----------------------------------------------------
            # 1. Classification Performance
            # ----------------------------------------------------
        
            st.markdown("#### Classification Performance")
        
            rf_precision = rf_performance["Precision"] * 100
            xgb_precision = xgb_performance["Precision"] * 100
        
            rf_recall = rf_performance["Recall"] * 100
            xgb_recall = xgb_performance["Recall"] * 100
        
            rf_accuracy = rf_performance["Accuracy"] * 100
            xgb_accuracy = xgb_performance["Accuracy"] * 100
        
            rf_f1 = rf_performance["F1-score"] * 100
            xgb_f1 = xgb_performance["F1-score"] * 100
        
            st.write(
                f"Random Forest achieves {rf_accuracy:.2f}% accuracy "
                f"and {rf_precision:.2f}% precision, compared with "
                f"{xgb_accuracy:.2f}% accuracy and "
                f"{xgb_precision:.2f}% precision for XGBoost. "
                f"XGBoost achieves {xgb_recall:.2f}% recall, "
                f"compared with {rf_recall:.2f}% for Random Forest. "
                f"The F1-scores are {rf_f1:.2f}% and {xgb_f1:.2f}%, "
                f"respectively."
            )
        
            st.divider()

            # ----------------------------------------------------
            # 2. Missed Churners vs Unnecessary Outreach
            # ----------------------------------------------------
        
            st.markdown("#### Missed Churners vs. Unnecessary Outreach")
        
            if rf_fn < xgb_fn:
                st.write(
                    f"**Random Forest misses {fn_difference:,} fewer "
                    f"actual churners** than XGBoost."
                )
            elif xgb_fn < rf_fn:
                st.write(
                    f"**XGBoost misses {fn_difference:,} fewer "
                    f"actual churners** than Random Forest."
                )
            else:
                st.write(
                    "Both models miss the same number of actual churners."
                )

            if rf_fp < xgb_fp:
                st.write(
                    f"However, Random Forest generates "
                    f"**{fp_difference:,} fewer false positives**, "
                    f"reducing unnecessary retention outreach."
                )
            elif xgb_fp < rf_fp:
                st.write(
                    f"However, XGBoost generates "
                    f"**{fp_difference:,} fewer false positives**, "
                    f"reducing unnecessary retention outreach."
                )
            else:
                st.write(
                    "Both models generate the same number of "
                    "false positives."
                )
        
            st.divider()

            # ----------------------------------------------------
            # 3. Overall Model Discrimination
            # ----------------------------------------------------
        
            st.markdown("#### Overall Model Discrimination")
        
            st.write(
                f"Random Forest achieves a ROC-AUC of "
                f"{rf_performance['ROC-AUC']:.3f} and Average "
                f"Precision of {rf_ap:.3f}. "
                f"XGBoost achieves a ROC-AUC of "
                f"{xgb_performance['ROC-AUC']:.3f} and Average "
                f"Precision of {xgb_ap:.3f}."
            )
        
            st.write(
                "These results suggest broadly similar "
                "discrimination performance across thresholds. "
                "The small differences alone do not establish "
                "that one model is statistically superior."
            )
        
            st.divider()

            # ----------------------------------------------------
            # 4. Model Selection Guidance
            # ----------------------------------------------------
        
            st.markdown("#### Model Selection Guidance")
        
            if rf_precision > xgb_precision:
                precision_model = "Random Forest"
            elif xgb_precision > rf_precision:
                precision_model = "XGBoost"
            else:
                precision_model = None
        
            if rf_recall > xgb_recall:
                recall_model = "Random Forest"
            elif xgb_recall > rf_recall:
                recall_model = "XGBoost"
            else:
                recall_model = None
        
            if precision_model is not None:
                st.write(
                    f"**For higher targeting precision:** "
                    f"{precision_model} performs better at its "
                    f"saved classification threshold."
                )
            else:
                st.write(
                    "**For targeting precision:** Both models "
                    "perform equally at their saved thresholds."
                )

            if recall_model is not None:
                st.write(
                    f"**For identifying more actual churners:** "
                    f"{recall_model} achieves higher recall at its "
                    f"saved classification threshold."
                )
            else:
                st.write(
                    "**For identifying actual churners:** Both "
                    "models achieve equal recall."
                )
        
            st.info(
                "Model selection should consider the business "
                "objective, classification threshold, campaign "
                "costs, and expected retention value. Refer to "
                "Retention Insights for scenario-based financial "
                "comparisons."
            )
        
            st.caption(
                "All performance metrics are calculated using "
                "the held-out test dataset. Precision, recall, "
                "accuracy, and F1-score depend on the saved "
                "classification thresholds, while ROC-AUC and "
                "Average Precision summarize performance across "
                "thresholds."
            )



# --------------------------------------------------------
# ABOUT THE PROJECT
# --------------------------------------------------------

elif selected_page == "About the Project":

    st.title("About ChurnLens")

    st.write(
        "An end-to-end Customer Churn & Retention Intelligence "
        "application combining exploratory analytics, machine "
        "learning predictions, and business-oriented retention insights."
    )

    # ----------------------------------------------------
    # 01 | Project Overview
    # ----------------------------------------------------

    st.markdown("### 01 | Project Overview")

    with st.container(border=True):

        st.markdown("#### The Business Problem")

        st.write(
            "Customer churn is a significant challenge for "
            "subscription-based businesses. When customers "
            "discontinue their services, companies lose "
            "recurring revenue and may incur additional costs "
            "to acquire replacement customers."
        )

        st.write(
            "Identifying customers who are likely to churn "
            "enables businesses to proactively plan retention "
            "campaigns. However, predictive accuracy alone "
            "does not determine whether a retention strategy "
            "is financially worthwhile."
        )

        st.divider()

        st.markdown("#### Our Solution — ChurnLens")

        st.write(
            "ChurnLens is an interactive customer churn "
            "intelligence application built using Python, "
            "Streamlit, and machine learning."
        )

        st.write(
            "The application combines historical customer "
            "analysis, churn probability predictions using "
            "Random Forest and XGBoost, and scenario-based "
            "retention campaign simulations."
        )

        st.write(
            "By connecting predictive modeling with estimated "
            "campaign costs, potential customer retention, "
            "and financial returns, ChurnLens helps users "
            "explore the trade-offs involved in choosing "
            "a customer retention strategy."
        )

        st.info(
            "Project Goal: Transform customer churn predictions "
            "into actionable, financially informed retention "
            "decisions."
        )

    
    # ----------------------------------------------------
    # 02 | Business Objectives
    # ----------------------------------------------------

    st.markdown("### 02 | Business Objectives")

    with st.container(border=True):

        objectives = [
            (
                "01 | Understand Customer Churn",
                "How many customers are leaving, and how much "
                "recurring revenue is at risk?"
            ),
            (
                "02 | Identify High-Risk Segments",
                "Which customer segments experience the "
                "highest churn rates?"
            ),
            (
                "03 | Understand Churn Drivers",
                "Which customer characteristics and service "
                "attributes are associated with churn?"
            ),
            (
                "04 | Predict Customer Churn",
                "Which customers are most likely to "
                "discontinue their services?"
            ),
            (
                "05 | Evaluate Retention Strategies",
                "Which customers should be prioritized for "
                "retention, considering campaign costs and "
                "potential financial benefits?"
            )
        ]

        for index, (objective, question) in enumerate(objectives):

            st.markdown(f"#### {objective}")
            st.write(question)

            if index < len(objectives) - 1:
                st.divider()


    # --------------------------------------------------
    # 03 | Data & Methodology
    # --------------------------------------------------
    
    st.markdown("### 03 | Data & Methodology")

    with st.container(border=True):
    
        st.markdown("#### Dataset")
    
        st.markdown("""
        **Source:** IBM Telco Customer Churn Dataset
    
        The dataset contains **7,043 customer records** with
        demographic information, subscribed services,
        contract details, tenure, monthly charges,
        and historical churn outcomes.
    
        **Target Variable:** Churn (Yes / No)
        """)
    
        st.divider()
    
        st.markdown("#### Data Preparation")
    
        st.markdown("""
        - Examined missing values, duplicate records,
          and data types.
        - Conducted exploratory data analysis to
          understand customer churn patterns.
        - Selected seven predictive features.
        - Applied an 80/20 stratified train-test split
          using random state 42.
        """)

        st.divider()
    
        st.markdown("#### Predictive Modeling")
    
        st.markdown("""
        Two classification models were developed:
    
        - **Random Forest**
        - **XGBoost**
    
        Both models estimate the probability that a
        customer will discontinue their services.
    
        **Saved classification thresholds:**
        - Random Forest: 0.60
        - XGBoost: 0.30
        """)
    
        st.divider()

        st.markdown("#### Model Evaluation")
    
        st.markdown("""
        Model performance is evaluated using the
        held-out test dataset of **1,409 customers**.
    
        Evaluation metrics include:
    
        - Accuracy
        - Precision
        - Recall
        - F1-score
        - ROC-AUC
        - Average Precision
        - Confusion Matrix
    
        The application also evaluates potential
        business outcomes through simulated retention
        campaigns using configurable campaign costs,
        retention values, and success rates.
        """)
    
        st.info(
            "The retention campaign results are simulated "
            "estimates, not outcomes from actual customer "
            "retention interventions."
        )

    # --------------------------------------------------
    # 04 | Application Features
    # --------------------------------------------------
    
    st.markdown("### 04 | Application Features")

    with st.container(border=True):
    
        st.markdown("#### 01 | Overview Dashboard")
        st.markdown("""
        Explore historical customer churn patterns,
        customer segments, machine learning predictions,
        and key predictive features.
        """)
    
        st.divider()
    
        st.markdown("#### 02 | Batch Prediction")
        st.markdown("""
        Upload customer datasets and generate churn
        predictions using Random Forest and XGBoost.
        Compare predictions across both models.
        """)
    
        st.divider()

        st.markdown("#### 03 | Individual Prediction")
        st.markdown("""
        Enter customer information and generate
        individual churn probabilities and predictions.
    
        Save predictions to the current session for
        further analysis.
        """)
    
        st.divider()
    
        st.markdown("#### 04 | Retention Insights")
        st.markdown("""
        Simulate customer retention campaigns using
        configurable outreach costs, retention values,
        and campaign success rates.
    
        Compare estimated financial benefits and ROI
        across Random Forest and XGBoost.
        """)
    
        st.divider()

        st.markdown("#### 05 | Model Performance")
        st.markdown("""
        Evaluate and compare model performance using
        classification metrics, confusion matrices,
        ROC curves, and precision-recall curves.
        """)

    # --------------------------------------------------
    # 05 | Technology Stack & Tools
    # --------------------------------------------------
    
    st.markdown("### 05 | Technology Stack & Tools")
    
    with st.container(border=True):
    
        st.markdown("#### Programming Language")
    
        st.markdown("""
        **Python** — Used for data processing,
        exploratory analysis, machine learning,
        and application development.
        """)
    
        st.divider()

        st.markdown("#### Data Processing & Analysis")
    
        st.markdown("""
        - **Pandas:** Data cleaning, manipulation,
          and exploratory analysis.
        - **NumPy:** Numerical computations and
          array operations.
        - **PostgreSQL:** Relational database used
          for storing and querying customer data
          during project development.
        """)
    
        st.divider()
    
        st.markdown("#### Machine Learning")

        st.markdown("""
        - **Scikit-learn:** Data preprocessing,
          Random Forest modeling, and model evaluation.
        - **XGBoost:** Gradient-boosted classification
          for customer churn prediction.
        - **Joblib:** Saving and loading trained
          machine learning pipelines.
        """)
    
        st.divider()
    
        st.markdown("#### Data Visualization")
    
        st.markdown("""
        - **Plotly:** Interactive charts and
          visualizations within ChurnLens.
        - **Tableau:** Business intelligence dashboards
          and exploratory customer churn reporting.
        """)
    
        st.divider()

        st.markdown("#### Application Development")
    
        st.markdown("""
        - **Streamlit:** Interactive web application
          for customer churn prediction, model evaluation,
          and retention campaign simulation.
        """)
    
        st.divider()
    
        st.markdown("#### Development & Version Control")
    
        st.markdown("""
        - **Jupyter Notebook:** Exploratory analysis,
          experimentation, and model development.
        - **GitHub:** Source code management and
          project documentation.
        """)

    # --------------------------------------------------
    # 06 | Project Limitations & Future Enhancements
    # --------------------------------------------------
    
    st.markdown("### 06 | Project Limitations & Future Enhancements")
    
    with st.container(border=True):
    
        st.markdown("#### Project Limitations")

        st.markdown("""
        - **Historical Dataset:** The application uses the
          IBM Telco Customer Churn dataset, which may not
          represent current customer behavior.
    
        - **Limited Predictive Features:** The models use
          seven input features and may not capture all
          factors influencing customer churn.
    
        - **Simulated Retention Outcomes:** Campaign
          success rates, outreach costs, and retention
          values are user-defined assumptions rather
          than observed business outcomes.
    
        - **No Causal Validation:** The models identify
          patterns associated with churn but do not
          establish whether retention interventions
          will prevent customers from leaving.
    
        - **Session-Based Predictions:** Newly generated
          predictions are maintained within the current
          Streamlit session and are not permanently stored.
        """)
    
        st.divider()

        st.markdown("#### Future Enhancements")
    
        st.markdown("""
        - **Customer-Level Retention Prioritization:**
          Rank customers using predicted churn risk,
          estimated retention value, and campaign cost.
    
        - **Persistent Prediction Storage:**
          Integrate a database to store prediction
          histories across application sessions.
    
        - **Model Monitoring:**
          Monitor prediction quality, data drift,
          and changes in customer behavior.
    
        - **Retention Campaign Experimentation:**
          Evaluate actual retention effectiveness
          through controlled experiments.
    
        - **Model Explainability:**
          Introduce SHAP-based explanations to
          better understand individual predictions.
        """)

        st.info(
            "ChurnLens is a portfolio demonstration project. "
            "Its predictions and simulated financial outcomes "
            "should not be interpreted as validated real-world "
            "retention campaign results."
        )

        
        st.markdown("---")
        
        st.markdown("### Interactive Tableau Dashboard")
        
        st.write(
            "Explore the ChurnLens Tableau dashboard for an interactive "
            "analysis of historical customer churn patterns, customer "
            "segments, service adoption and monthly revenue impact."
        )
        
        st.link_button(
            "📊 Explore ChurnLens Tableau Dashboard",
            "https://public.tableau.com/app/profile/tejaswi.d1925/viz/ChurnLensDashboard/Overview"
        )




    

else:
    st.title(selected_page)
    st.info("This page will be developed in a future step.")
