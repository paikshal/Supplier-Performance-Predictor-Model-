"""
🏭 Supplier Performance Predictor — Streamlit App
Uses the Tuned Random Forest model to predict whether a new supplier
will perform GOOD or BAD, with probability scores.
"""

import streamlit as st
import pickle
import pandas as pd
import numpy as np
import random
from sklearn.preprocessing import StandardScaler

# ─── Page Config ───
st.set_page_config(
    page_title="Supplier Performance Predictor",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS for Premium Look ───
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Global Typography & Background */
    html, body, [class*="css"], .stMarkdown, p, h1, h2, h3 {
        font-family: 'Inter', sans-serif !important;
    }
    
    .stApp {
        background: #F8FAFC;
    }

    /* Container Tweaks */
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 1rem !important;
        max-width: 1400px !important;
    }
    
    /* Hide top header */
    header {visibility: hidden;}

    /* Premium Title */
    .main-title {
        text-align: center;
        margin-bottom: 0.5rem;
        margin-top: -2.5rem;
    }
    .main-title h1 {
        font-weight: 800 !important;
        font-size: 1.8rem !important;
        color: #0F172A;
        margin-bottom: 0 !important;
    }
    .main-title p {
        color: #64748B;
        font-size: 0.9rem;
        font-weight: 500;
        margin-bottom: 0.5rem !important;
    }

    /* Subtle styling for native Streamlit elements */
    div[data-testid="stSelectbox"] label, div[data-testid="stNumberInput"] label {
        font-weight: 600 !important;
        color: #334155 !important;
    }
    
    /* Elegant Predict Button */
    .stButton > button[kind="primary"] {
        width: 100%;
        background-color: #0F172A !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1rem !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
        margin-top: 0.5rem;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #1E293B !important;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    
    .stButton > button[kind="secondary"] {
        width: 100%;
        background-color: #F1F5F9 !important;
        color: #475569 !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
        padding: 0.5rem 1rem !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
        margin-top: 0.5rem;
    }
    .stButton > button[kind="secondary"]:hover {
        background-color: #E2E8F0 !important;
        color: #0F172A !important;
    }

    /* Output Cards */
    .result-card {
        background: white;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 4px 15px -3px rgba(0, 0, 0, 0.05);
        border: 1px solid #E2E8F0;
        margin-bottom: 0.5rem;
    }
    .result-good {
        border-top: 5px solid #10B981;
    }
    .result-bad {
        border-top: 5px solid #EF4444;
    }
    .result-icon { font-size: 2.2rem; margin-bottom: 0.2rem; }
    .result-title { font-size: 1.1rem; font-weight: 800; color: #0F172A; letter-spacing: 0.5px; margin-bottom: 0.2rem;}
    .result-score { font-size: 2rem; font-weight: 900; }
    .score-good { color: #10B981; }
    .score-bad { color: #EF4444; }
    .result-desc { font-size: 0.8rem; color: #64748B; font-weight: 500; margin-top: 0.2rem;}
    
    .section-header {
        font-size: 1rem;
        font-weight: 700;
        color: #1E293B;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 0.2rem;
        margin-bottom: 0.5rem;
        margin-top: 0.5rem;
    }

    /* Bar chart styling for features */
    .bar-bg {
        background: #F1F5F9;
        border-radius: 99px;
        height: 6px;
        width: 100%;
        margin-top: 2px;
        overflow: hidden;
    }
    .bar-fill {
        height: 100%;
        background: #3B82F6;
        border-radius: 99px;
    }
    .feat-row { margin-bottom: 6px; }
    .feat-label { font-size: 0.8rem; font-weight: 600; color: #475569; display: flex; justify-content: space-between; margin-bottom: 2px; }
    .feat-val { color: #0F172A; font-weight: 700; }
    
</style>
""", unsafe_allow_html=True)


# ─── Load Model & Scaler ───
@st.cache_resource
def load_model_and_scaler():
    """Load the tuned RF model and recreate the scaler from training data."""
    with open('tuned_rf_model.pkl', 'rb') as f:
        model = pickle.load(f)
    df = pd.read_csv('3.csv')
    df['IsSupplierListedComp'] = df['IsSupplierListedComp'].map({'N': 0, 'Y': 1})
    df['Supplier_Distance'] = df['Supplier_Distance'].map({'Close': 0, 'Mid': 1, 'Far': 2})
    df['SupplierValueCategory'] = df['SupplierValueCategory'].map({'Low': 0, 'Mid': 1, 'High': 2})
    df = pd.get_dummies(df, columns=['SupplierLocationCode', 'SupplierCategory'], drop_first=True, dtype=int)
    y = df['PerformInd']
    X = df.drop(columns=['PerformInd'])
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    scaler.fit(X_train)
    return model, scaler, X_train.columns.tolist()

model, scaler, feature_names = load_model_and_scaler()
THRESHOLD = 0.4

# ─── Randomize Data Function ───
def randomize_data():
    st.session_state.category = random.choice(['Gold', 'Platinum', 'Silver', 'Tin'])
    st.session_state.location = random.choice(['A', 'B', 'C', 'D', 'E', 'F'])
    st.session_state.value_cat = random.choice(['Low', 'Mid', 'High'])
    st.session_state.listed = random.choice(['No', 'Yes'])
    st.session_state.distance = random.choice(['Close', 'Mid', 'Far'])
    
    st.session_state.fin_health = random.randint(1, 30)
    st.session_state.income = random.randint(40, 130) * 100
    st.session_state.assoc_years = random.randint(1, 65)
    
    l3 = random.randint(0, 15)
    l6 = l3 + random.randint(0, 15)
    l12 = l6 + random.randint(0, 20)
    l36 = l12 + random.randint(0, 30)
    
    st.session_state.last3m = l3
    st.session_state.last6m = l6
    st.session_state.last12m = l12
    st.session_state.last36m = l36
    
    sv6 = random.randint(0, 5)
    sv12 = sv6 + random.randint(0, 5)
    sv24 = sv12 + random.randint(0, 10)
    
    st.session_state.svisit6 = sv6
    st.session_state.svisit12 = sv12
    st.session_state.svisit24 = sv24
    
    for q in ['q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'fb_last', 'fb_this']:
        st.session_state[q] = random.randint(1, 5)

# ─── Title ───
st.markdown("""
<div class="main-title">
    <h1>Supplier Performance Predictor</h1>
    <p>AI-powered assessment of supplier reliability and quality</p>
</div>
""", unsafe_allow_html=True)

# ─── Landscape Layout ───
col_profile, col_metrics, col_result = st.columns([1.1, 1.3, 1])

with col_profile:
    st.markdown('<div class="section-header">🏢 Company Profile</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1: 
        category = st.selectbox("Category", ['Gold', 'Platinum', 'Silver', 'Tin'], index=2, key='category')
        location = st.selectbox("Location Code", ['A', 'B', 'C', 'D', 'E', 'F'], index=3, key='location')
        value_cat = st.selectbox("Value Category", ['Low', 'Mid', 'High'], index=2, key='value_cat')
    with c2:
        listed = st.selectbox("Listed Company?", ['No', 'Yes'], index=0, key='listed')
        distance = st.selectbox("Distance", ['Close', 'Mid', 'Far'], index=0, key='distance')
    
    st.markdown('<div class="section-header" style="margin-top:0.5rem;">💰 Financials</div>', unsafe_allow_html=True)
    f1, f2 = st.columns(2)
    with f1: 
        financial_health = st.number_input("Financial Health (1-30)", min_value=1, max_value=30, value=8, key='fin_health')
        income = st.number_input("Income (₹)", min_value=4000, max_value=13000, value=5000, step=100, key='income')
    with f2:
        assoc_years = st.number_input("Association Years", min_value=1, max_value=65, value=30, key='assoc_years')
        
    c_btn1, c_btn2 = st.columns(2)
    with c_btn1:
        predict_clicked = st.button("Analyze Supplier", type="primary")
    with c_btn2:
        st.button("Randomize Data 🎲", type="secondary", on_click=randomize_data)

with col_metrics:
    st.markdown('<div class="section-header">📊 Activity & Visits</div>', unsafe_allow_html=True)
    v1, v2, v3 = st.columns(3)
    with v1: 
        last3m = st.number_input("Last 3M", value=7, key='last3m')
        svisit6 = st.number_input("Supplier 6M", value=2, key='svisit6')
    with v2: 
        last6m = st.number_input("Last 6M", value=12, key='last6m')
        svisit12 = st.number_input("Supplier 12M", value=5, key='svisit12')
    with v3: 
        last12m = st.number_input("Last 12M", value=16, key='last12m')
        svisit24 = st.number_input("Supplier 24M", value=9, key='svisit24')
    
    st.markdown('<div class="section-header" style="margin-top:0.5rem;">📝 Appraisal Scores</div>', unsafe_allow_html=True)
    a1, a2, a3, a4 = st.columns(4)
    with a1: 
        q1 = st.number_input("Q1", value=5, key='q1')
        q5 = st.number_input("Q5", value=5, key='q5')
    with a2: 
        q2 = st.number_input("Q2", value=5, key='q2')
        q6 = st.number_input("Q6", value=5, key='q6')
    with a3: 
        q3 = st.number_input("Q3", value=4, key='q3')
        fb_last = st.number_input("FB Last Yr", value=5, key='fb_last')
    with a4: 
        q4 = st.number_input("Q4", value=4, key='q4')
        fb_this = st.number_input("FB This Yr", value=5, key='fb_this')

    last36m = st.number_input("Last 36M Visits (Historical)", value=25, key='last36m')


# ─── Feature Vector Builder ───
def build_feature_vector():
    data = {
        'FinancialHealthScore': financial_health, 'SupplierAssociationYears': assoc_years,
        'SupplierIncome': income, 'Last3MVisit': last3m, 'Last6MVisit': last6m,
        'Last12MVisit': last12m, 'Last36MVisit': last36m, 'SupplierVisit6M': svisit6,
        'SupplierVisit12M': svisit12, 'SupplierVisit24M': svisit24,
        'Supplier_Distance': {'Close': 0, 'Mid': 1, 'Far': 2}[distance],
        'SelfAppraisalQ1': q1, 'SelfAppraisalQ2': q2, 'SelfAppraisalQ3': q3,
        'SelfAppraisalQ4': q4, 'SelfAppraisalQ5': q5, 'SelfAppraisalQ6': q6,
        'FeedbackLastYear': fb_last, 'FeedbackThisYear': fb_this,
        'SupplierValueCategory': {'Low': 0, 'Mid': 1, 'High': 2}[value_cat],
        'IsSupplierListedComp': 1 if listed == 'Yes' else 0,
        'SupplierLocationCode_B': 1 if location == 'B' else 0,
        'SupplierLocationCode_C': 1 if location == 'C' else 0,
        'SupplierLocationCode_D': 1 if location == 'D' else 0,
        'SupplierLocationCode_E': 1 if location == 'E' else 0,
        'SupplierLocationCode_F': 1 if location == 'F' else 0,
        'SupplierCategory_Platinum': 1 if category == 'Platinum' else 0,
        'SupplierCategory_Silver': 1 if category == 'Silver' else 0,
        'SupplierCategory_Tin': 1 if category == 'Tin' else 0,
    }
    df = pd.DataFrame([data])
    return df[feature_names]


# ─── Results Column ───
with col_result:
    st.markdown('<div class="section-header">🎯 Prediction</div>', unsafe_allow_html=True)
    
    if predict_clicked:
        # Validate inputs
        errors = []
        if not (last3m <= last6m <= last12m <= last36m):
            errors.append("❌ Validation Error: Ensure Last 3M ≤ 6M ≤ 12M ≤ 36M visits.")
        if not (svisit6 <= svisit12 <= svisit24):
            errors.append("❌ Validation Error: Ensure Supplier 6M ≤ 12M ≤ 24M visits.")
            
        if errors:
            for error in errors:
                st.error(error)
        else:
            X_new = build_feature_vector()
            X_scaled = scaler.transform(X_new)
            prob = model.predict_proba(X_scaled)[0]
            prob_good, prob_bad = prob[1], prob[0]
            is_good = prob_good >= THRESHOLD
    
            if is_good:
                st.markdown(f"""
                <div class="result-card result-good">
                    <div class="result-icon">✅</div>
                    <div class="result-title">Reliable Supplier</div>
                    <div class="result-score score-good">{prob_good*100:.1f}%</div>
                    <div class="result-desc">Probability of Good Performance</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-card result-bad">
                    <div class="result-icon">⚠️</div>
                    <div class="result-title">High Risk Supplier</div>
                    <div class="result-score score-bad">{prob_bad*100:.1f}%</div>
                    <div class="result-desc">Probability of Bad Performance</div>
                </div>
                """, unsafe_allow_html=True)
    
            st.markdown('<div class="section-header" style="margin-top:1rem;">Key Drivers</div>', unsafe_allow_html=True)
    
            importances = model.feature_importances_
            feat_imp = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:5]
            max_imp = feat_imp[0][1] if feat_imp else 1
            
            friendly = {
                'SupplierAssociationYears': 'Association Yrs', 'FinancialHealthScore': 'Fin Health',
                'SupplierValueCategory': 'Value Category', 'SupplierIncome': 'Income',
                'Last36MVisit': 'Visits (36M)', 'Last12MVisit': 'Visits (12M)',
            }
    
            html_bars = ""
            for feat_name, imp in feat_imp:
                pct = (imp / max_imp) * 100
                label = friendly.get(feat_name, feat_name.replace('SelfAppraisal', 'Appraisal ').replace('Supplier', ''))
                html_bars += f'<div class="feat-row"><div class="feat-label"><span>{label}</span> <span class="feat-val">{imp:.3f}</span></div><div class="bar-bg"><div class="bar-fill" style="width:{pct:.1f}%"></div></div></div>'
                
            st.markdown(f"<div>{html_bars}</div>", unsafe_allow_html=True)
            
    else:
        st.markdown("""
        <div class="result-card" style="padding: 2rem 1rem; background: transparent; border: 2px dashed #CBD5E1;">
            <div style="font-size:2.5rem; opacity:0.3; margin-bottom:0.5rem;">⚡</div>
            <h3 style="color:#64748B; font-size:1rem; font-weight:600; margin-bottom:0.2rem;">Ready to Analyze</h3>
            <p style="color:#94A3B8; font-size:0.8rem; line-height:1.3;">Enter the supplier's profile metrics and activity data, then click Analyze.</p>
        </div>
        """, unsafe_allow_html=True)
