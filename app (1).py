import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")

st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stApp { background-color: #0f1117; color: #ffffff; }
    h1, h2, h3 { color: #00d4ff; }
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252a3a);
        border-radius: 12px;
        padding: 20px;
        border-left: 4px solid #00d4ff;
        margin: 10px 0;
    }
    .stButton>button {
        background: linear-gradient(135deg, #00d4ff, #0099bb);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
    }
    .stSelectbox label, .stSlider label, .stNumberInput label { color: #aaaaaa; }
    .sidebar .sidebar-content { background-color: #1a1d2e; }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def generate_churn_data(n=1000):
    np.random.seed(42)
    data = {
        'tenure': np.random.randint(1, 72, n),
        'MonthlyCharges': np.round(np.random.uniform(20, 120, n), 2),
        'TotalCharges': np.round(np.random.uniform(50, 8000, n), 2),
        'gender': np.random.choice(['Male', 'Female'], n),
        'SeniorCitizen': np.random.choice([0, 1], n, p=[0.84, 0.16]),
        'Partner': np.random.choice(['Yes', 'No'], n),
        'Dependents': np.random.choice(['Yes', 'No'], n),
        'PhoneService': np.random.choice(['Yes', 'No'], n, p=[0.9, 0.1]),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n),
        'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check',
                                           'Bank transfer', 'Credit card'], n),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n),
    }
    df = pd.DataFrame(data)
    churn_prob = (
        (df['Contract'] == 'Month-to-month').astype(float) * 0.3 +
        (df['InternetService'] == 'Fiber optic').astype(float) * 0.15 +
        (df['tenure'] < 12).astype(float) * 0.2 +
        (df['MonthlyCharges'] > 70).astype(float) * 0.15 +
        np.random.uniform(0, 0.2, n)
    )
    df['Churn'] = (churn_prob > 0.45).astype(int)
    return df

@st.cache_resource
def train_model(df):
    le = LabelEncoder()
    df_enc = df.copy()
    cat_cols = ['gender', 'Partner', 'Dependents', 'PhoneService',
                'InternetService', 'Contract', 'PaymentMethod', 'PaperlessBilling']
    for col in cat_cols:
        df_enc[col] = le.fit_transform(df_enc[col])
    X = df_enc.drop('Churn', axis=1)
    y = df_enc['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob),
        'report': classification_report(y_test, y_pred, output_dict=True),
        'cm': confusion_matrix(y_test, y_pred),
        'fpr': roc_curve(y_test, y_prob)[0],
        'tpr': roc_curve(y_test, y_prob)[1],
        'feature_names': X.columns.tolist(),
        'importances': model.feature_importances_,
    }
    return model, scaler, le, X.columns.tolist(), metrics

def main():
    st.title("📉 Customer Churn Prediction")
    st.markdown("*Predict which customers are likely to churn using Machine Learning*")

    df = generate_churn_data()
    model, scaler, le, feature_names, metrics = train_model(df)

    tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Model Performance", "📈 Data Insights"])

    with tab1:
        st.subheader("Enter Customer Details")
        col1, col2, col3 = st.columns(3)
        with col1:
            tenure = st.slider("Tenure (months)", 1, 72, 12)
            monthly_charges = st.number_input("Monthly Charges ($)", 20.0, 120.0, 65.0)
            total_charges = st.number_input("Total Charges ($)", 50.0, 8000.0, 780.0)
            gender = st.selectbox("Gender", ["Male", "Female"])
        with col2:
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        with col3:
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check",
                                                       "Bank transfer", "Credit card"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

        if st.button("🔍 Predict Churn"):
            input_data = {
                'tenure': tenure, 'MonthlyCharges': monthly_charges,
                'TotalCharges': total_charges,
                'gender': 1 if gender == "Male" else 0,
                'SeniorCitizen': senior,
                'Partner': 1 if partner == "Yes" else 0,
                'Dependents': 1 if dependents == "Yes" else 0,
                'PhoneService': 1 if phone_service == "Yes" else 0,
                'InternetService': ['DSL', 'Fiber optic', 'No'].index(internet),
                'Contract': ['Month-to-month', 'One year', 'Two year'].index(contract),
                'PaymentMethod': ['Bank transfer', 'Credit card', 'Electronic check', 'Mailed check'].index(payment) if payment in ['Bank transfer', 'Credit card', 'Electronic check', 'Mailed check'] else 0,
                'PaperlessBilling': 1 if paperless == "Yes" else 0,
            }
            input_df = pd.DataFrame([input_data])
            input_sc = scaler.transform(input_df)
            pred = model.predict(input_sc)[0]
            prob = model.predict_proba(input_sc)[0][1]

            col_a, col_b = st.columns(2)
            with col_a:
                if pred == 1:
                    st.error(f"⚠️ **HIGH CHURN RISK** — {prob*100:.1f}% probability")
                    st.markdown("**Recommended Actions:**\n- Offer loyalty discount\n- Switch to long-term contract\n- Personal account manager")
                else:
                    st.success(f"✅ **LOW CHURN RISK** — {prob*100:.1f}% churn probability")
                    st.markdown("**Customer Status:**\n- Likely to stay\n- Consider upsell opportunities")
            with col_b:
                fig, ax = plt.subplots(figsize=(4, 3), facecolor='#1e2130')
                ax.set_facecolor('#1e2130')
                colors = ['#00d4ff', '#ff4757']
                bars = ax.bar(['Stay', 'Churn'], [1 - prob, prob], color=colors, width=0.5, edgecolor='none')
                ax.set_ylim(0, 1)
                ax.set_ylabel('Probability', color='white')
                ax.tick_params(colors='white')
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.set_title('Prediction Probability', color='#00d4ff', pad=10)
                st.pyplot(fig)
                plt.close()

    with tab2:
        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", f"{metrics['accuracy']*100:.1f}%")
        col2.metric("ROC-AUC Score", f"{metrics['roc_auc']:.3f}")
        col3.metric("Model", "Gradient Boosting")

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Confusion Matrix")
            fig, ax = plt.subplots(figsize=(5, 4), facecolor='#1e2130')
            ax.set_facecolor('#1e2130')
            sns.heatmap(metrics['cm'], annot=True, fmt='d', cmap='Blues',
                        xticklabels=['No Churn', 'Churn'],
                        yticklabels=['No Churn', 'Churn'], ax=ax,
                        linewidths=0.5)
            ax.set_title('Confusion Matrix', color='#00d4ff', pad=10)
            ax.tick_params(colors='white')
            st.pyplot(fig)
            plt.close()
        with col_b:
            st.subheader("ROC Curve")
            fig, ax = plt.subplots(figsize=(5, 4), facecolor='#1e2130')
            ax.set_facecolor('#1e2130')
            ax.plot(metrics['fpr'], metrics['tpr'], color='#00d4ff', lw=2,
                    label=f"AUC = {metrics['roc_auc']:.3f}")
            ax.plot([0, 1], [0, 1], 'w--', lw=1, alpha=0.5)
            ax.set_xlabel('False Positive Rate', color='white')
            ax.set_ylabel('True Positive Rate', color='white')
            ax.set_title('ROC Curve', color='#00d4ff')
            ax.tick_params(colors='white')
            ax.legend(facecolor='#1e2130', labelcolor='white')
            for spine in ax.spines.values():
                spine.set_color('#444')
            st.pyplot(fig)
            plt.close()

        st.subheader("Feature Importances")
        fig, ax = plt.subplots(figsize=(10, 4), facecolor='#1e2130')
        ax.set_facecolor('#1e2130')
        idx = np.argsort(metrics['importances'])
        ax.barh(np.array(metrics['feature_names'])[idx], metrics['importances'][idx],
                color='#00d4ff', edgecolor='none')
        ax.set_xlabel('Importance', color='white')
        ax.set_title('Feature Importances', color='#00d4ff')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_color('#444')
        st.pyplot(fig)
        plt.close()

    with tab3:
        st.subheader("Dataset Overview")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Customers", len(df))
        col2.metric("Churned Customers", int(df['Churn'].sum()))
        col3.metric("Churn Rate", f"{df['Churn'].mean()*100:.1f}%")
        st.dataframe(df.head(20), use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            fig, ax = plt.subplots(figsize=(5, 3), facecolor='#1e2130')
            ax.set_facecolor('#1e2130')
            df['Contract'].value_counts().plot(kind='bar', ax=ax, color=['#00d4ff', '#0099bb', '#006688'], edgecolor='none')
            ax.set_title('Contract Type Distribution', color='#00d4ff')
            ax.tick_params(colors='white', rotation=15)
            for spine in ax.spines.values():
                spine.set_color('#444')
            st.pyplot(fig)
            plt.close()
        with col_b:
            fig, ax = plt.subplots(figsize=(5, 3), facecolor='#1e2130')
            ax.set_facecolor('#1e2130')
            df.groupby('Churn')['MonthlyCharges'].hist(alpha=0.7, bins=30, ax=ax,
                color=['#00d4ff', '#ff4757'])
            ax.set_title('Monthly Charges by Churn', color='#00d4ff')
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color('#444')
            ax.legend(['No Churn', 'Churn'], facecolor='#1e2130', labelcolor='white')
            st.pyplot(fig)
            plt.close()

if __name__ == "__main__":
    main()
