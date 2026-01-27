"""
Credit Risk Prediction App

A simple Streamlit app for predicting credit risk.

Author: Junior Data Scientist
Date: 2024
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import sys
import os

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import CreditDataPreprocessor


# Page config
st.set_page_config(
    page_title="Credit Risk Predictor",
    page_icon="💳",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .risk-low {
    background-color: #cfe8d8;   /* slightly darker green */
    padding: 20px;
    border-radius: 10px;
    border-left: 5px solid #28a745;
    color: #0b2e1a;              /* force dark readable text */
    }

    .risk-medium {
    background-color: #fff3cd;
    padding: 20px;
    border-radius: 10px;
    border-left: 5px solid #ffc107;
    color: #5f4b00;
    }

    .risk-high {
    background-color: #f8d7da;
    padding: 20px;
    border-radius: 10px;
    border-left: 5px solid #dc3545;
    color: #5a1a1a;
    }
    
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the trained model and preprocessor."""
    try:
        with open('src/credit_risk_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    except FileNotFoundError:
        st.error("Model file not found. Please train the model first.")
        return None


def get_risk_level(probability):
    """Convert probability to risk category."""
    if probability < 0.3:
        return "Low Risk", "risk-low", "✅"
    elif probability < 0.6:
        return "Medium Risk", "risk-medium", "⚠️"
    else:
        return "High Risk", "risk-high", "❌"


def get_recommendation(probability, loan_info):
    """Generate recommendation based on risk level."""
    if probability < 0.3:
        return f"""
        **Recommendation: APPROVE LOAN**
        
        This applicant shows strong creditworthiness with a low probability of default ({probability*100:.1f}%).
        Their income-to-loan ratio and credit history indicate they can comfortably manage this loan.
        """
    elif probability < 0.6:
        return f"""
        **Recommendation: CONDITIONAL APPROVAL**
        
        This applicant has moderate risk ({probability*100:.1f}% default probability). 
        Consider:
        - Requiring a co-signer
        - Adjusting interest rate to match risk level
        - Reducing loan amount
        - Requesting additional documentation
        """
    else:
        return f"""
        **Recommendation: CAREFULLY REVIEW / LIKELY DENY**
        
        High default risk detected ({probability*100:.1f}% probability).
        Major concerns may include:
        - High loan-to-income ratio
        - Previous default history
        - Insufficient credit history
        
        If proceeding, implement strict risk mitigation measures.
        """


def main():
    # Header
    st.markdown('<h1 class="main-header">💳 Credit Risk Prediction System</h1>', unsafe_allow_html=True)
    
    st.markdown("""
    This tool helps assess the credit risk of loan applicants. Enter the applicant's information below 
    to get a risk assessment and recommendation.
    
    ---
    """)
    
    # Load model
    model_data = load_model()
    
    if model_data is None:
        st.stop()
    
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    
    # Create two columns for input
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📋 Personal Information")
        
        person_age = st.slider("Age", 18, 80, 35)
        person_income = st.number_input("Annual Income ($)", 
                                        min_value=4000, 
                                        max_value=1000000, 
                                        value=60000, 
                                        step=1000)
        person_emp_length = st.slider("Employment Length (years)", 0, 40, 5)
        
        person_home_ownership = st.selectbox(
            "Home Ownership",
            options=['RENT', 'MORTGAGE', 'OWN', 'OTHER']
        )
        
        cb_person_cred_hist_length = st.slider(
            "Credit History Length (years)", 
            2, 30, 8
        )
        
        cb_person_default_on_file = st.radio(
            "Previous Default on File?",
            options=['N', 'Y'],
            format_func=lambda x: 'No' if x == 'N' else 'Yes'
        )
    
    with col2:
        st.subheader("💰 Loan Information")
        
        loan_amnt = st.number_input("Loan Amount ($)", 
                                    min_value=500, 
                                    max_value=50000, 
                                    value=10000, 
                                    step=500)
        
        loan_int_rate = st.slider("Interest Rate (%)", 5.0, 25.0, 11.0, 0.1)
        
        loan_percent_income = st.slider(
            "Loan as % of Income", 
            0.0, 1.0, 
            min(float(loan_amnt) / float(person_income), 0.85),
            0.01
        )
        
        loan_intent = st.selectbox(
            "Loan Purpose",
            options=['PERSONAL', 'EDUCATION', 'MEDICAL', 'VENTURE', 
                    'HOMEIMPROVEMENT', 'DEBTCONSOLIDATION']
        )
        
        loan_grade = st.selectbox(
            "Loan Grade",
            options=['A', 'B', 'C', 'D', 'E', 'F', 'G'],
            help="Bank's internal risk grade (A=best, G=worst)"
        )
    
    # Predict button
    st.markdown("---")
    
    if st.button("🔍 Assess Credit Risk", type="primary", use_container_width=True):
        
        # Create input dataframe
        input_data = pd.DataFrame({
            'person_age': [person_age],
            'person_income': [person_income],
            'person_emp_length': [person_emp_length],
            'loan_amnt': [loan_amnt],
            'loan_int_rate': [loan_int_rate],
            'loan_percent_income': [loan_percent_income],
            'cb_person_cred_hist_length': [cb_person_cred_hist_length],
            'person_home_ownership': [person_home_ownership],
            'loan_intent': [loan_intent],
            'loan_grade': [loan_grade],
            'cb_person_default_on_file': [cb_person_default_on_file]
        })
        
        # Preprocess
        preprocessor = CreditDataPreprocessor()
        preprocessor.scaler = scaler
        preprocessor.feature_names = feature_names
        
        try:
            # Transform input
            input_data_processed = preprocessor.handle_missing_values(input_data)
            input_data_processed = preprocessor.create_features(input_data_processed)
            input_data_processed = preprocessor.encode_categories(input_data_processed)
            
            # Align columns with training data
            for col in feature_names:
                if col not in input_data_processed.columns:
                    input_data_processed[col] = 0
            
            input_data_processed = input_data_processed[feature_names]
            
            # Scale
            input_scaled = scaler.transform(input_data_processed)
            
            # Predict
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0][1]
            
            # Get risk level
            risk_level, risk_class, icon = get_risk_level(probability)
            
            # Display results
            st.markdown("---")
            st.markdown("## 📊 Risk Assessment Results")
            
            # Risk level box
            st.markdown(f"""
            <div class="{risk_class}">
                <h2>{icon} {risk_level}</h2>
                <h3>Default Probability: {probability*100:.2f}%</h3>
                <p>Confidence: {max(probability, 1-probability)*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Recommendation
            st.markdown("### 💡 Recommendation")
            loan_info = {
                'amount': loan_amnt,
                'income': person_income,
                'ratio': loan_percent_income
            }
            recommendation = get_recommendation(probability, loan_info)
            st.markdown(recommendation)
            
            # Key factors
            st.markdown("### 🔑 Key Risk Factors")
            
            factors_col1, factors_col2, factors_col3 = st.columns(3)
            
            with factors_col1:
                st.metric(
                    "Loan-to-Income Ratio",
                    f"{loan_percent_income*100:.1f}%",
                    delta="High" if loan_percent_income > 0.4 else "Acceptable",
                    delta_color="inverse"
                )
            
            with factors_col2:
                st.metric(
                    "Interest Rate",
                    f"{loan_int_rate:.1f}%",
                    delta="High Risk" if loan_int_rate > 15 else "Standard",
                    delta_color="inverse"
                )
            
            with factors_col3:
                prev_default_status = "Yes ⚠️" if cb_person_default_on_file == 'Y' else "No ✅"
                st.metric(
                    "Previous Default",
                    prev_default_status
                )
            
            # Additional insights
            st.markdown("### 📈 Additional Context")
            
            st.info(f"""
            **What drives this assessment?**
            
            Based on the model trained on 30,000+ historical loan records, the most important factors are:
            
            1. **Loan-to-income ratio** ({loan_percent_income*100:.1f}%): {"Higher ratios indicate stress on repayment ability" if loan_percent_income > 0.4 else "This ratio looks manageable"}
            
            2. **Previous default history**: {"⚠️ Previous default significantly increases risk" if cb_person_default_on_file == 'Y' else "✅ Clean payment history is a positive indicator"}
            
            3. **Interest rate** ({loan_int_rate:.1f}%): {"Higher rates often reflect higher perceived risk" if loan_int_rate > 15 else "Standard rate for this credit profile"}
            
            4. **Income stability**: ${person_income:,} annual income with {person_emp_length} years employment
            """)
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
            st.error("Please check your inputs and try again.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; font-size: 0.9rem;'>
        <p>⚠️ <strong>Disclaimer:</strong> This is a demonstration tool built for educational purposes. 
        Real credit decisioning involves additional factors, regulatory compliance, and human oversight.</p>
        
        <p>Built by a Junior Data Scientist | 2024</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
