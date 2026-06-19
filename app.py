
"""
ChurnIQ  —  Bank Customer Churn Intelligence Platform
Dataset : European_Bank.csv  (10,000 customers, 2025)
Sponsor : European Central Bank
Local   : C:\\Users\\arjun\\OneDrive\\Desktop\\unified internship\\European_Bank.csv
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib, json, pickle, os, sys
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ── resolve paths whether run from app/ or project root ──────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE) if os.path.basename(BASE) == 'app' else BASE

def p(rel): return os.path.join(ROOT, rel)

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnIQ — European Bank Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── GLOBAL CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .stApp, .main { background-color:#0F1923; color:#E8EDF2; }
  section[data-testid="stSidebar"] { background-color:#111D2B; }
  section[data-testid="stSidebar"] * { color:#A8B4C0 !important; }
  h1,h2,h3 { color:#3DD6F5 !important; }
  .metric-card {
    background:linear-gradient(135deg,#1A2535,#1F2E40);
    border:1px solid #2D3F55; border-radius:12px;
    padding:18px 22px; text-align:center; margin:4px 0;
  }
  .mv { font-size:2.1rem; font-weight:800; }
  .ml { font-size:0.82rem; color:#7A92A8; margin-top:4px; }
  .risk-Low      { color:#2ECC71!important; font-weight:800; font-size:1.5rem; }
  .risk-Medium   { color:#F39C12!important; font-weight:800; font-size:1.5rem; }
  .risk-High     { color:#E67E22!important; font-weight:800; font-size:1.5rem; }
  .risk-Critical { color:#E74C3C!important; font-weight:800; font-size:1.5rem; }
  .sec-hdr {
    background:linear-gradient(90deg,#1A2535,transparent);
    border-left:4px solid #3DD6F5; padding:9px 15px;
    border-radius:4px; margin:18px 0 10px; color:#E8EDF2;
    font-size:1.05rem; font-weight:600;
  }
  .stButton>button {
    background:linear-gradient(135deg,#3DD6F5,#2980B9)!important;
    color:#0F1923!important; font-weight:700!important;
    border:none!important; border-radius:8px!important;
    padding:.5rem 2rem!important;
  }
  .stTabs [data-baseweb="tab"] { color:#7A92A8; font-weight:600; }
  .stTabs [aria-selected="true"] { color:#3DD6F5!important;
    border-bottom-color:#3DD6F5!important; }
  div[data-testid="stMetric"] {
    background:#1A2535; border-radius:10px; padding:10px; }
  hr { border-color:#2D3F55; }
  .insight-box {
    background:#1A2535; border-left:3px solid #3DD6F5;
    padding:11px 15px; border-radius:4px; margin:7px 0;
  }
</style>
""", unsafe_allow_html=True)

# ─── LOAD ASSETS ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading ChurnIQ models…")
def load_assets():
    best   = joblib.load(p('models/best_model.pkl'))
    xgb    = joblib.load(p('models/xgboost_model.pkl'))
    rf     = joblib.load(p('models/rf_model.pkl'))
    lr     = joblib.load(p('models/lr_model.pkl'))
    scaler = joblib.load(p('models/scaler.pkl'))
    feats  = joblib.load(p('models/feature_cols.pkl'))
    with open(p('models/metadata.json')) as f:
        meta = json.load(f)
    df = pd.read_csv(p('data/European_Bank.csv'))
    return best, xgb, rf, lr, scaler, feats, meta, df

best_model, xgb_model, rf_model, lr_model, scaler, FEATS, META, DF = load_assets()

# ─── COLOUR CONSTANTS ────────────────────────────────────────────────────────
BG    = '#0F1923'
CARD  = '#1A2535'
CYAN  = '#3DD6F5'
RED   = '#E74C3C'
GRN   = '#2ECC71'
GRID  = '#2D3F55'
AMBER = '#F39C12'
THR   = META['threshold']

def fig_layout(height=320, **kw):
    base = dict(paper_bgcolor=CARD, plot_bgcolor=CARD,
                font=dict(color='#A8B4C0'),
                margin=dict(l=30,r=20,t=35,b=25),
                height=height,
                xaxis=dict(gridcolor=GRID),
                yaxis=dict(gridcolor=GRID))
    base.update(kw)   # kwargs passed in override the defaults safely
    return base

# ─── HELPER: BUILD FEATURE VECTOR ────────────────────────────────────────────
def build_fv(cs, age, tenure, balance, products, has_cc, is_active, salary, geo, gender):
    row = {
        'CreditScore'        : cs,
        'Age'                : age,
        'Tenure'             : tenure,
        'Balance'            : balance,
        'NumOfProducts'      : products,
        'HasCrCard'          : has_cc,
        'IsActiveMember'     : is_active,
        'EstimatedSalary'    : salary,
        'Geography_France'   : int(geo=='France'),
        'Geography_Germany'  : int(geo=='Germany'),
        'Geography_Spain'    : int(geo=='Spain'),
        'Gender_Female'      : int(gender=='Female'),
        'Gender_Male'        : int(gender=='Male'),
        'Balance_Salary_Ratio' : balance/(salary+1),
        'Products_Per_Year'  : products/(tenure+1),
        'Engagement_Score'   : is_active*products,
        'Age_Tenure_Interact': age*tenure,
        'Has_Zero_Balance'   : int(balance==0),
        'CreditScore_Age_Ratio': cs/(age+1),
        'Wealth_Score'       : (balance+salary)/2,
        'Product_Activity'   : products*is_active,
    }
    return pd.DataFrame([row])[FEATS]

def predict(fv):
    # best model is Gradient Boosting → uses raw features
    return float(best_model.predict_proba(fv)[:,1][0])

def risk_label(p):
    if   p < 0.20: return 'Low',      '🟢', GRN
    elif p < 0.40: return 'Medium',   '🟡', AMBER
    elif p < 0.60: return 'High',     '🟠', '#E67E22'
    else:          return 'Critical', '🔴', RED

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏦 ChurnIQ Platform")
    st.markdown("*European Bank — Retention Intelligence*")
    st.markdown("---")
    page = st.radio("", [
        "📊  Executive Dashboard",
        "🔮  Risk Calculator",
        "🔄  What-If Simulator",
        "📈  Model Performance",
        "🔍  SHAP Explainability",
    ], label_visibility='collapsed')
    st.markdown("---")
    st.markdown("**Dataset**")
    st.markdown(f"- File: `European_Bank.csv`")
    st.markdown(f"- Customers: `{len(DF):,}`")
    st.markdown(f"- Churn Rate: `{DF['Exited'].mean():.1%}`")
    st.markdown(f"- Year: `2025`")
    st.markdown("**Best Model**")
    st.markdown(f"- `{META['best_model']}`")
    st.markdown(f"- AUC: `{META['best_metrics']['ROC-AUC']:.4f}`")
    st.markdown(f"- F1: `{META['best_metrics']['F1-Score']:.4f}`")
    st.markdown("---")
    st.markdown("<small>European Central Bank Initiative<br>Predictive Intelligence Division<br>© 2025</small>",
                unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — EXECUTIVE DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊  Executive Dashboard":
    st.markdown("# 📊 Executive Dashboard")
    st.markdown("*Portfolio-level churn intelligence — European Bank 2025*")
    st.markdown("---")

    total   = len(DF)
    churned = int(DF['Exited'].sum())
    ret     = total - churned
    avg_bal_churn  = DF[DF['Exited']==1]['Balance'].mean()
    avg_bal_retain = DF[DF['Exited']==0]['Balance'].mean()

    c1,c2,c3,c4,c5 = st.columns(5)
    kpis = [
        (f"{total:,}",        "Total Customers", CYAN),
        (f"{churned:,}",      "Churned",         RED),
        (f"{ret:,}",          "Retained",        GRN),
        (f"{DF['Exited'].mean():.1%}", "Churn Rate", AMBER),
        (f"{META['best_metrics']['ROC-AUC']:.4f}", "Model AUC", '#9B59B6'),
    ]
    for col,(val,lbl,clr) in zip([c1,c2,c3,c4,c5],kpis):
        col.markdown(f"""<div class="metric-card">
            <div class="mv" style="color:{clr}">{val}</div>
            <div class="ml">{lbl}</div></div>""", unsafe_allow_html=True)

    st.markdown("")
    r1c1, r1c2 = st.columns(2)

    # Geography churn rate
    with r1c1:
        st.markdown('<div class="sec-hdr">Churn Rate by Geography</div>', unsafe_allow_html=True)
        gc = DF.groupby('Geography')['Exited'].agg(['mean','count']).reset_index()
        gc.columns = ['Geography','ChurnRate','Count']
        gc = gc.sort_values('ChurnRate', ascending=False)
        fig = go.Figure(go.Bar(
            x=gc['Geography'], y=gc['ChurnRate']*100,
            marker_color=[RED, AMBER, CYAN],
            text=[f"{v:.1f}%" for v in gc['ChurnRate']*100],
            textposition='outside', textfont=dict(color='white',size=12)
        ))
        fig.update_layout(**fig_layout(280, yaxis_title='Churn Rate (%)'))
        st.plotly_chart(fig, use_container_width=True)

    # Products vs churn
    with r1c2:
        st.markdown('<div class="sec-hdr">Churn Rate by Number of Products</div>', unsafe_allow_html=True)
        pc = DF.groupby('NumOfProducts')['Exited'].mean().reset_index()
        fig = go.Figure(go.Bar(
            x=pc['NumOfProducts'].astype(str), y=pc['Exited']*100,
            marker_color=[GRN, CYAN, RED, '#9B59B6'],
            text=[f"{v:.1f}%" for v in pc['Exited']*100],
            textposition='outside', textfont=dict(color='white',size=12)
        ))
        fig.update_layout(**fig_layout(280, xaxis_title='Number of Products',
                                       yaxis_title='Churn Rate (%)'))
        st.plotly_chart(fig, use_container_width=True)

    r2c1, r2c2 = st.columns(2)

    # Age group churn trend
    with r2c1:
        st.markdown('<div class="sec-hdr">Churn Rate by Age Group</div>', unsafe_allow_html=True)
        DF2 = DF.copy()
        DF2['AgeGroup'] = pd.cut(DF2['Age'], bins=[17,30,40,50,60,92],
                                  labels=['18–30','31–40','41–50','51–60','61+'])
        ag = DF2.groupby('AgeGroup', observed=True)['Exited'].mean().reset_index()
        fig = go.Figure(go.Scatter(
            x=ag['AgeGroup'].astype(str), y=ag['Exited']*100,
            mode='lines+markers',
            line=dict(color=CYAN, width=3),
            marker=dict(size=10, color=RED,
                        line=dict(width=2, color=CYAN)),
            fill='tozeroy', fillcolor='rgba(61,214,245,0.08)'
        ))
        fig.update_layout(**fig_layout(280, yaxis_title='Churn Rate (%)'))
        st.plotly_chart(fig, use_container_width=True)

    # Gender × Active churn heatmap
    with r2c2:
        st.markdown('<div class="sec-hdr">Churn Rate — Gender × Activity</div>', unsafe_allow_html=True)
        gxa = DF.groupby(['Gender','IsActiveMember'])['Exited'].mean().unstack()
        gxa.columns = ['Inactive','Active']
        fig = go.Figure(go.Heatmap(
            z=gxa.values*100,
            x=['Inactive','Active'],
            y=gxa.index.tolist(),
            colorscale=[[0,GRN],[0.5,AMBER],[1,RED]],
            text=[[f"{v:.1f}%" for v in row] for row in gxa.values*100],
            texttemplate="%{text}", textfont=dict(size=14,color='white'),
            showscale=True, zmin=0, zmax=40
        ))
        fig.update_layout(**fig_layout(280))
        st.plotly_chart(fig, use_container_width=True)

    # Balance distribution
    st.markdown('<div class="sec-hdr">Account Balance Distribution by Churn Status</div>',
                unsafe_allow_html=True)
    fig = go.Figure()
    for val,col,lbl in zip([0,1],[GRN,RED],['Retained','Churned']):
        sub = DF[(DF['Exited']==val) & (DF['Balance']>0)]['Balance']
        fig.add_trace(go.Histogram(x=sub, name=lbl, opacity=0.72,
                                   marker_color=col, nbinsx=55))
    fig.update_layout(**fig_layout(230,
                       barmode='overlay',
                       legend=dict(bgcolor=CARD),
                       xaxis_title='Account Balance (€)',
                       yaxis_title='Count'))
    st.plotly_chart(fig, use_container_width=True)

    # Summary stats table
    st.markdown('<div class="sec-hdr">Segment Summary Statistics</div>', unsafe_allow_html=True)
    seg = DF.groupby('Exited').agg(
        Count=('Exited','count'),
        Avg_Age=('Age','mean'),
        Avg_CreditScore=('CreditScore','mean'),
        Avg_Balance=('Balance','mean'),
        Avg_Salary=('EstimatedSalary','mean'),
        Avg_Products=('NumOfProducts','mean'),
        Active_Pct=('IsActiveMember','mean'),
    ).round(2)
    seg.index = ['Retained','Churned']
    st.dataframe(seg.style.set_properties(**{'background-color':'#1A2535',
                                              'color':'#E8EDF2',
                                              'border':'1px solid #2D3F55'}),
                 use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — RISK CALCULATOR
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮  Risk Calculator":
    st.markdown("# 🔮 Customer Churn Risk Calculator")
    st.markdown("*Instant churn probability assessment for any customer profile*")
    st.markdown("---")

    col_form, col_result = st.columns([1.3, 1])

    with col_form:
        st.markdown('<div class="sec-hdr">Enter Customer Profile</div>', unsafe_allow_html=True)
        c1,c2 = st.columns(2)
        with c1:
            geography  = st.selectbox("📍 Geography",  ['France','Germany','Spain'])
            gender     = st.selectbox("👤 Gender",     ['Male','Female'])
            age        = st.slider("🎂 Age",           18, 92, 38)
            tenure     = st.slider("📅 Tenure (Yrs)", 0, 10, 3)
        with c2:
            credit_score = st.slider("💳 Credit Score", 350, 850, 652)
            num_products = st.selectbox("📦 Products",  [1,2,3,4])
            has_cc       = st.selectbox("💳 Has Credit Card", [1,0],
                                         format_func=lambda x:"Yes" if x else "No")
            is_active    = st.selectbox("⚡ Active Member", [1,0],
                                         format_func=lambda x:"Yes" if x else "No")
        c3,c4 = st.columns(2)
        with c3:
            balance = st.number_input("💰 Balance (€)", 0, 250900, 76486, step=1000)
        with c4:
            salary  = st.number_input("💼 Salary (€)",  0, 199993, 100090, step=1000)

        calc = st.button("⚡  Calculate Churn Risk", use_container_width=True)

    with col_result:
        st.markdown('<div class="sec-hdr">Risk Assessment</div>', unsafe_allow_html=True)
        if calc:
            fv   = build_fv(credit_score, age, tenure, balance,
                             num_products, has_cc, is_active, salary, geography, gender)
            prob = predict(fv)
            lbl, icon, clr = risk_label(prob)

            # Gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob*100,
                number={'suffix':'%','font':{'size':38,'color':CYAN}},
                title={'text':"Churn Probability",'font':{'color':'#A8B4C0','size':13}},
                gauge={
                    'axis':{'range':[0,100],'tickcolor':'#A8B4C0'},
                    'bar':{'color': RED if prob>0.5 else CYAN},
                    'bgcolor':CARD, 'bordercolor':GRID,
                    'steps':[
                        {'range':[0,20],  'color':'#0D2210'},
                        {'range':[20,40], 'color':'#1E2A0A'},
                        {'range':[40,60], 'color':'#2A1F05'},
                        {'range':[60,100],'color':'#2A0A0A'},
                    ],
                    'threshold':{'line':{'color':'yellow','width':3},
                                 'value':THR*100}
                }
            ))
            fig.update_layout(paper_bgcolor=CARD, font=dict(color='#A8B4C0'),
                               height=260, margin=dict(l=20,r=20,t=30,b=10))
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(f"""
            <div style="text-align:center;padding:12px;background:#1A2535;
                        border-radius:10px;border:1px solid #2D3F55;margin-bottom:14px;">
              <div style="font-size:.85rem;color:#7A92A8">Risk Classification</div>
              <div class="risk-{lbl}">{icon} {lbl.upper()} RISK</div>
              <div style="font-size:.8rem;color:#7A92A8;margin-top:4px">
                Threshold: {THR:.0%}  |  Model: {META['best_model']}</div>
            </div>""", unsafe_allow_html=True)

            # Retention recommendations
            recs = []
            if is_active == 0:              recs.append("🎯 Launch targeted re-engagement campaign")
            if num_products == 1:           recs.append("📦 Cross-sell savings/investment products")
            if balance == 0:                recs.append("💰 Offer deposit incentive or interest bonus")
            if geography == 'Germany':      recs.append("🌍 Apply Germany-specific loyalty offer")
            if age > 45:                    recs.append("👴 Enrol in senior premium loyalty programme")
            if credit_score < 580:          recs.append("💳 Credit health advisory / score improvement")
            if num_products >= 3 and is_active == 0:
                                            recs.append("⚠️ Multi-product inactive — urgent outreach needed")
            if not recs:                    recs.append("✅ Low risk — continue periodic monitoring")

            st.markdown("**📋 Recommended Retention Actions**")
            for r in recs[:5]:
                st.markdown(f"- {r}")
        else:
            st.markdown("""
            <div style="text-align:center;padding:44px;color:#4A6080;
                        border:1px dashed #2D3F55;border-radius:10px;">
              <div style="font-size:3rem">🔮</div>
              <div>Fill the customer profile and<br>click <b>Calculate</b> to see risk score</div>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — WHAT-IF SIMULATOR
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔄  What-If Simulator":
    st.markdown("# 🔄 What-If Retention Simulator")
    st.markdown("*Model the impact of retention interventions before deploying them*")
    st.markdown("---")

    st.markdown('<div class="sec-hdr">Base Customer Profile</div>', unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    with c1:
        w_geo  = st.selectbox("Geography",['Germany','France','Spain'],key='wg')
        w_age  = st.slider("Age",18,92,45,key='wa')
        w_gen  = st.selectbox("Gender",['Female','Male'],key='wgn')
    with c2:
        w_cs   = st.slider("Credit Score",350,850,580,key='wcs')
        w_ten  = st.slider("Tenure",0,10,2,key='wt')
    with c3:
        w_bal  = st.number_input("Balance (€)",0,250900,0,step=5000,key='wb')
        w_sal  = st.number_input("Salary (€)", 0,199993,55000,step=5000,key='ws')
    with c4:
        w_prod = st.selectbox("Products",[1,2,3,4],key='wp')
        w_act  = st.selectbox("Active",[0,1],format_func=lambda x:"Yes" if x else "No",key='wact')
        w_cc   = st.selectbox("Has CC",[1,0],format_func=lambda x:"Yes" if x else "No",key='wcc')

    st.markdown('<div class="sec-hdr">Retention Interventions to Simulate</div>',
                unsafe_allow_html=True)
    ic1,ic2,ic3 = st.columns(3)
    with ic1:
        i_act  = st.checkbox("🎯 Re-engage (activate member)",    value=True)
        i_prod = st.checkbox("📦 Add 1 cross-sell product",       value=True)
    with ic2:
        i_bal  = st.checkbox("💰 Deposit incentive (+€20,000)",   value=False)
        i_cs   = st.checkbox("💳 Credit improvement (+50 pts)",   value=False)
    with ic3:
        i_ten  = st.checkbox("📅 Loyalty tenure credit (+2 yrs)", value=False)
        i_sal  = st.checkbox("💼 Salary adjustment (+€10,000)",   value=False)

    if st.button("▶  Run Scenario Comparison", use_container_width=True):
        fv_base  = build_fv(w_cs, w_age, w_ten, w_bal, w_prod,
                             w_cc, w_act, w_sal, w_geo, w_gen)
        pb = predict(fv_base)

        na = 1           if i_act  else w_act
        np2 = min(4, w_prod + (1 if i_prod else 0))
        nb  = w_bal  + (20000 if i_bal  else 0)
        nc  = min(850, w_cs + (50 if i_cs else 0))
        nt  = min(10,  w_ten + (2  if i_ten else 0))
        ns  = w_sal  + (10000 if i_sal  else 0)

        fv_new = build_fv(nc, w_age, nt, nb, np2, w_cc, na, ns, w_geo, w_gen)
        pn = predict(fv_new)
        delta = pb - pn

        ca,cb,cc = st.columns(3)
        lb_b,ib_b,cb_b = risk_label(pb)
        lb_n,ib_n,cb_n = risk_label(pn)

        ca.markdown(f"""<div class="metric-card">
            <div class="ml">BEFORE Intervention</div>
            <div class="mv" style="color:{RED}">{pb*100:.1f}%</div>
            <div class="risk-{lb_b}">{ib_b} {lb_b}</div>
        </div>""", unsafe_allow_html=True)
        cb.markdown(f"""<div class="metric-card">
            <div class="ml">AFTER Intervention</div>
            <div class="mv" style="color:{GRN}">{pn*100:.1f}%</div>
            <div class="risk-{lb_n}">{ib_n} {lb_n}</div>
        </div>""", unsafe_allow_html=True)
        cc.markdown(f"""<div class="metric-card">
            <div class="ml">Risk Reduction</div>
            <div class="mv" style="color:{'#2ECC71' if delta>=0 else RED}">
              {'+' if delta>=0 else ''}{delta*100:.1f}%</div>
            <div class="ml">Churn probability change</div>
        </div>""", unsafe_allow_html=True)

        # Waterfall chart showing each intervention impact
        labels = ['Base Risk']
        vals   = [pb]
        if i_act:  labels.append('Re-engage'); vals.append(predict(build_fv(nc,w_age,nt,nb,np2,w_cc,1,ns,w_geo,w_gen)))
        if i_prod: labels.append('+Product');  vals.append(predict(build_fv(nc,w_age,nt,nb,min(4,np2+1 if not i_prod else np2),w_cc,na,ns,w_geo,w_gen)))
        if i_bal:  labels.append('+Deposit');  vals.append(predict(build_fv(nc,w_age,nt,nb+20000,np2,w_cc,na,ns,w_geo,w_gen)))
        if i_cs:   labels.append('+CreditSc'); vals.append(predict(build_fv(min(850,nc+50),w_age,nt,nb,np2,w_cc,na,ns,w_geo,w_gen)))
        labels.append('Post All'); vals.append(pn)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=labels, y=[v*100 for v in vals],
            mode='lines+markers+text',
            line=dict(color=CYAN, width=3),
            marker=dict(size=12, color=[GRN if v<=pb else RED for v in vals],
                        line=dict(width=2,color=CYAN)),
            text=[f"{v*100:.1f}%" for v in vals],
            textposition='top center',
            textfont=dict(color='white',size=11)
        ))
        fig.add_hline(y=THR*100, line_dash='dash', line_color='yellow',
                      annotation_text=f"Decision threshold ({THR:.0%})",
                      annotation_font_color='yellow')
        fig.update_layout(**fig_layout(320,
            yaxis_title='Churn Probability (%)', yaxis_range=[0, max(vals)*100+15]))
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈  Model Performance":
    st.markdown("# 📈 Model Performance Analysis")
    st.markdown("*Comparative evaluation on European_Bank.csv test split (20%)*")
    st.markdown("---")

    all_m = META['all_metrics']
    res_df = pd.DataFrame(all_m).T

    # Leaderboard table
    st.markdown('<div class="sec-hdr">Model Leaderboard</div>', unsafe_allow_html=True)
    best_n = META['best_model']
    styled = (res_df.style
              .highlight_max(axis=0, color='#1E3A2F')
              .format("{:.4f}")
              .set_properties(**{'color':'#E8EDF2','background-color':'#1A2535',
                                 'border':'1px solid #2D3F55'}))
    st.dataframe(styled, use_container_width=True)
    st.markdown(f"🏆 **Best model: {best_n}** — selected by highest ROC-AUC on stratified test split")

    # Grouped bar chart
    st.markdown('<div class="sec-hdr">Metrics Comparison — All Models</div>', unsafe_allow_html=True)
    m_clrs = [CYAN, GRN, AMBER, RED, '#9B59B6']
    x = np.arange(len(res_df.columns))
    fig = go.Figure()
    for i,(mn,row) in enumerate(res_df.iterrows()):
        fig.add_trace(go.Bar(
            name=mn, x=list(res_df.columns), y=row.values.tolist(),
            marker_color=m_clrs[i], opacity=0.87,
            text=[f"{v:.3f}" for v in row.values],
            textposition='outside', textfont=dict(size=9,color='white')
        ))
    fig.update_layout(**fig_layout(370, barmode='group',
                       legend=dict(bgcolor=CARD),
                       yaxis_title='Score', yaxis_range=[0,1.15]))
    st.plotly_chart(fig, use_container_width=True)

    # Radar
    st.markdown('<div class="sec-hdr">Capability Radar</div>', unsafe_allow_html=True)
    metrics = list(res_df.columns)
    fig2 = go.Figure()
    for (mn,row),clr in zip(res_df.iterrows(), m_clrs):
        vals = list(row.values) + [row.values[0]]
        fig2.add_trace(go.Scatterpolar(
            r=vals, theta=metrics+[metrics[0]],
            fill='toself', name=mn,
            line=dict(color=clr,width=2), opacity=0.65
        ))
    fig2.update_layout(
        polar=dict(
            radialaxis=dict(visible=True,range=[0,1],gridcolor=GRID,color='#7A92A8'),
            angularaxis=dict(gridcolor=GRID,color='#A8B4C0'),
            bgcolor=CARD
        ),
        paper_bgcolor=CARD, font=dict(color='#A8B4C0'),
        legend=dict(bgcolor=CARD,bordercolor=GRID),
        height=420, margin=dict(l=40,r=40,t=30,b=30)
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Feature importance of best model
    st.markdown('<div class="sec-hdr">Feature Importance — Best Model</div>', unsafe_allow_html=True)
    fi = META['feature_importance']
    fi_df = (pd.DataFrame({'Feature':list(fi.keys()),'Importance':list(fi.values())})
              .sort_values('Importance',ascending=True).tail(15))
    clrs_fi = [f'rgba(61,214,245,{0.35+0.65*i/len(fi_df)})' for i in range(len(fi_df))]
    fig3 = go.Figure(go.Bar(
        x=fi_df['Importance'], y=fi_df['Feature'],
        orientation='h', marker_color=clrs_fi,
        text=[f"{v:.4f}" for v in fi_df['Importance']],
        textposition='outside', textfont=dict(color='white',size=10)
    ))
    fig3.update_layout(**fig_layout(450,
        xaxis_title='Importance Score',
        margin=dict(l=20,r=70,t=15,b=20)))
    st.plotly_chart(fig3, use_container_width=True)

    # Cross-validation note
    st.info(f"📌 All metrics evaluated on stratified 20% test split (2,000 customers). "
            f"Decision threshold set at **{THR:.0%}** for improved recall on the imbalanced "
            f"churn class ({DF['Exited'].mean():.1%} base rate).")

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 5 — SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍  SHAP Explainability":
    st.markdown("# 🔍 SHAP Model Explainability")
    st.markdown("*Why does the model predict churn? — Regulatory-grade transparency*")
    st.markdown("---")

    st.markdown("""
    > **SHAP (SHapley Additive exPlanations)** assigns each feature a contribution value
    > for every prediction, grounded in cooperative game theory.
    > It enables **regulatory compliance**, **auditor trust**, and
    > **targeted retention strategy design** across all customer segments.
    """)

    t1, t2 = st.tabs(["📊 Global Feature Importance", "📖 Insights & Recommendations"])

    with t1:
        st.markdown('<div class="sec-hdr">SHAP Bar — Mean Absolute Impact</div>',
                    unsafe_allow_html=True)
        st.image(p('outputs/shap_bar.png'), use_column_width=True)

        st.markdown('<div class="sec-hdr">SHAP Beeswarm — Direction of Effect</div>',
                    unsafe_allow_html=True)
        st.image(p('outputs/shap_beeswarm.png'), use_column_width=True)

        st.markdown("""
        **How to read the Beeswarm:**
        - Each dot = one customer in the test set
        - **Red dots** = high feature value &nbsp;|&nbsp; **Blue dots** = low feature value
        - Dots to the **right** push churn probability **up**
        - Dots to the **left** push churn probability **down**
        """)

    with t2:
        insights = [
            ("🎂 Age (Top Driver)",
             "Older customers — particularly aged 40–60 — show the highest churn propensity. "
             "SHAP confirms age is the dominant predictor in the European Bank dataset. "
             "The bank should design age-tiered loyalty programmes targeting this cohort."),
            ("📍 Geography: Germany",
             "German customers churn at ~32% vs 16% (France) and 17% (Spain). "
             "SHAP values for Geography_Germany are consistently positive, suggesting "
             "structural dissatisfaction or stronger local competition. A Germany-specific "
             "retention campaign is a high-priority action."),
            ("⚡ Active Membership (Highest Protective Factor)",
             "IsActiveMember is the strongest negative SHAP driver — inactive customers are "
             "2–3× more likely to churn. Re-engagement via personalised digital touchpoints "
             "or fee waivers is the single highest-ROI retention lever."),
            ("📦 Number of Products (Non-Linear Effect)",
             "Single-product holders have elevated churn risk. However, customers with 3+ "
             "products also churn at high rates — likely due to service complexity or "
             "dissatisfaction. The sweet spot is 2 products, as reflected in the lowest "
             "churn rate (7.6%) for that group."),
            ("💰 Balance & Wealth Score",
             "Zero-balance customers are 1.6× more likely to churn. The Balance-Salary Ratio "
             "derived feature captures financial vulnerability — customers using the bank "
             "minimally may seek better terms elsewhere. Deposit incentives can anchor them."),
            ("🔗 Engagement Score (Derived Feature)",
             "The engineered Engagement_Score (IsActiveMember × NumOfProducts) captures "
             "combined behavioural risk. Inactive multi-product customers represent the "
             "highest-value at-risk segment requiring urgent prioritisation."),
            ("💳 Credit Score",
             "Lower credit scores correlate modestly with churn, possibly reflecting financial "
             "stress or customers seeking credit elsewhere. Credit health advisory services "
             "could reduce churn while improving customer financial wellbeing."),
        ]
        for title, desc in insights:
            st.markdown(f"""
            <div class="insight-box">
              <strong style="color:{CYAN}">{title}</strong>
              <div style="color:#A8B4C0;margin-top:5px;font-size:.9rem">{desc}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div class="sec-hdr">Strategic Retention Priorities</div>',
                    unsafe_allow_html=True)
        priorities = {
            "🔴 Immediate (0–30 days)":
                "Re-engage inactive customers with personalised outreach; "
                "target Germany segment with country-specific offers.",
            "🟡 Short-term (1–3 months)":
                "Cross-sell second product to single-product holders aged 40–60; "
                "launch zero-balance deposit incentive campaign.",
            "🟢 Medium-term (3–12 months)":
                "Deploy age-tiered loyalty programme; introduce credit health "
                "advisory for sub-600 credit score customers.",
        }
        for tier, action in priorities.items():
            st.markdown(f"""
            <div class="insight-box" style="border-left-color:#F39C12">
              <strong style="color:#F39C12">{tier}</strong>
              <div style="color:#A8B4C0;margin-top:4px;font-size:.9rem">{action}</div>
            </div>""", unsafe_allow_html=True)
