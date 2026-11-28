"""
RetailPulse - Customer Analytics Dashboard (Streamlit)

Single-file setup with:
- Sidebar Navigation & CSV/Excel Uploader
- Overview Page (KPIs, Age/Spend/Category Distributions, Regional Analysis, Quick Insights)
- All other sections kept vacant until requested

Run:  streamlit run app.py
"""
import io
import os
from typing import Optional
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =====================================================================
# CONFIG  -  edit this block only
# =====================================================================
DEFAULT_DATA_PATH = "Data/Main_Clean.csv"
KMEANS_MODEL_PATH = "Models/kmeans_model.pkl"     # optional default dataset if no CSV is uploaded
SPENDING_MODEL_PATH = "Models/annual_spending_model.joblib"

# Map the dashboard fields to YOUR column names.
# Leave a value as None to auto-detect from the CSV column names.
COLUMNS = {
    "spend": None,        # annual spend / purchase amount   (REQUIRED)
    "id": None,           # customer id
    "purchases": None,    # PurchaseFrequency / number of purchases
    "category": None,     # product category
    "age": None,          # Age
    "discount": None,     # discount usage
    "region": None,       # region / zone / state column
    "income": None,       # AnnualIncome
    "recency": None,      # Recency (last purchase days ago)
    "tenure": None,       # CustomerTenure
    "return_rate": None,  # ReturnRate
}

VALUABLE_TOP_PCT = 7.5           # "valuable customer" = top X% by spend
CURRENCY = "₹"
# =====================================================================

st.set_page_config(page_title="RetailPulse | Customer Analytics", page_icon="📊", layout="wide")

PAGES = ["Overview", "Customer Segmentation", "Spending Prediction",
         "Data Analysis", "About"]
ICONS = {"Overview": "🏠", "Customer Segmentation": "👥", "Spending Prediction": "📈",
         "Data Analysis": "📊", "About": "ℹ️"}
PALETTE = ["#3b82f6", "#22c277", "#fb923c", "#8b5cf6", "#22b8cf", "#f43f5e", "#94a3b8"]
CAT_COLORS = ["#3b82f6", "#22c277", "#fb923c", "#8b5cf6", "#22b8cf", "#94a3b8"]

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
/* Hide only MainMenu and footer; leave Streamlit's native header and sidebar toggle untouched */
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {    
    background: transparent !important;
}
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"] {
    pointer-events: auto !important;
    color: #172033 !important;
}
[data-testid="stExpandSidebarButton"] *,
[data-testid="stSidebarCollapsedControl"] * {
    color: #172033 !important;
    fill: #172033 !important;
}

.block-container {padding-top: 2.2rem; max-width: 1260px;}
.stApp {background: #f8f9fc;}
section[data-testid="stSidebar"] {background: #131c3a;}
section[data-testid="stSidebar"] * {color: #cbd5e1;}
.brand {font-size: 1.6rem; font-weight: 800; color: #fff !important; margin: 0 0 1rem 0;}
section[data-testid="stSidebar"] div[role="radiogroup"] {gap: .25rem;}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: .55rem .8rem; border-radius: 8px; width: 100%; cursor: pointer;}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {display: none;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {background: #4f63e8;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {color: #fff !important; font-weight: 600;}
.side-foot {position: fixed; bottom: 24px; left: 28px; font-size: .7rem; color: #8b97b5;}

.welcome {font-size: 2rem; font-weight: 800; color: #111a3b; margin-bottom: 0;}
.tagline {color: #64748b; font-size: .85rem; margin-bottom: 1rem;}
.kpi {border-radius: 12px; padding: 16px 18px; display: flex; gap: 14px; align-items: center;
      border: 1px solid rgba(0,0,0,.04);}
.kpi .ic {width: 44px; height: 44px; border-radius: 50%; display: flex; align-items: center;
          justify-content: center; font-size: 1.3rem; background: rgba(255,255,255,.75);}
.kpi .lb {font-size: .72rem; color: #475569;}
.kpi .vl {font-size: 1.45rem; font-weight: 800; color: #111a3b; line-height: 1.2;}
.kpi .dl {font-size: .68rem; color: #64748b;}
.card {background: #fff; border: 1px solid #eef0f6; border-radius: 12px; padding: 14px 16px;}
.card h4 {font-size: .9rem; font-weight: 700; color: #172033; margin: 0 0 6px 0;}
.insight {display: flex; gap: 12px; align-items: flex-start; margin: 12px 0;}
.insight .ii {width: 32px; height: 32px; border-radius: 50%; display: flex; align-items: center;
              justify-content: center; flex-shrink: 0;}
.insight b {font-size: .8rem; color: #111a3b;}
.insight div div {font-size: .72rem; color: #64748b;}
.cta {background: linear-gradient(135deg, #eceafd, #e4e6fb); border-radius: 12px; padding: 24px;
      min-height: 200px;}
.cta h2 {font-size: 1.35rem; font-weight: 800; color: #111a3b; margin: 0 0 8px 0; line-height: 1.25;}
.cta p {font-size: .78rem; color: #475569; max-width: 280px;}
.vacant {background: #fff; border: 2px dashed #cbd5e1; border-radius: 14px; padding: 70px 20px;
         text-align: center; margin-top: 20px;}
.vacant h3 {color: #111a3b; margin: 8px 0 4px 0;}
.vacant p {color: #64748b; font-size: .85rem; margin: 0;}
.sec {font-size: 1.25rem; font-weight: 800; color: #111a3b;}
.ct {font-size: .9rem; font-weight: 700; color: #172033; margin-bottom: 4px;}
div[data-testid="stVerticalBlockBorderWrapper"] {background: #fff; border: 1px solid #eef0f6 !important; border-radius: 12px;}
div.stButton > button {background: #5856eb; color: #fff; border: 0; border-radius: 8px; font-weight: 600;}
div.stButton > button:hover {background: #4341d6; color: #fff;}
/* High-contrast Regional Analysis radio labels ("Average per customer" / "Total") */
section.main div[data-testid="stRadio"] label,
section.main div[data-testid="stRadio"] label p,
section.main div[data-testid="stRadio"] div[role="radiogroup"] label * {
    color: #111a3b !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}
/* High-contrast dark text for main-area expanders ("View Dataset Preview") & radios ("Average per customer" / "Total") */
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stExpander"] summary,
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stExpander"] summary:hover,
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stExpander"] details[open] > summary {
    background-color: #ffffff !important;
    color: #172033 !important;
    border-radius: 8px !important;
}
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stExpander"] summary *,
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stRadio"] label,
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stRadio"] label *,
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stMultiSelect"] label,
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stSelectbox"] label {
    color: #172033 !important;
    fill: #172033 !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}
/* High-contrast dark text for captions and horizontal tabs */
/* High-contrast Data Analysis horizontal tabs & checkboxes */
div[data-baseweb="tab-list"] {
    gap: 0.4rem !important;
    border-bottom: 1px solid #cbd5e1 !important;
    background-color: transparent !important;
}
div[data-baseweb="tab-list"] button,
div[data-baseweb="tab-list"] [role="tab"],
div[data-baseweb="tab-list"] [data-baseweb="tab"] {
    color: #111a3b !important;
    -webkit-text-fill-color: #111a3b !important;
    opacity: 1 !important;
    background-color: #eef2ff !important;
    border: 1px solid #c7d2fe !important;
    border-radius: 8px 8px 0 0 !important;
    padding: 0.45rem 0.9rem !important;
}
div[data-baseweb="tab-list"] button *,
div[data-baseweb="tab-list"] [role="tab"] *,
div[data-baseweb="tab-list"] [data-baseweb="tab"] * {
    color: #111a3b !important;
    -webkit-text-fill-color: #111a3b !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}
div[data-baseweb="tab-list"] button:hover,
div[data-baseweb="tab-list"] [role="tab"]:hover {
    background-color: #e0e7ff !important;
}
div[data-baseweb="tab-list"] button[aria-selected="true"],
div[data-baseweb="tab-list"] [role="tab"][aria-selected="true"] {
    background-color: #4f63e8 !important;
    border-color: #4f63e8 !important;
}
div[data-baseweb="tab-list"] button[aria-selected="true"] *,
div[data-baseweb="tab-list"] [role="tab"][aria-selected="true"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    font-weight: 700 !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: #4f63e8 !important;
    height: 3px !important;
}
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stCheckbox"] label,
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stCheckbox"] label * {
    color: #111a3b !important;
    -webkit-text-fill-color: #111a3b !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}
/* Force pure BLACK (#000000) text on all tabs, checkboxes, and hidden main-area words */
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-baseweb="tab-list"] button,
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-baseweb="tab-list"] button *,
[data-testid="stAppViewContainer"] [data-testid="stMain"] [role="tab"],
[data-testid="stAppViewContainer"] [data-testid="stMain"] [role="tab"] * {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}
[data-testid="stAppViewContainer"] [data-testid="stMain"] [role="tab"][aria-selected="true"],
[data-testid="stAppViewContainer"] [data-testid="stMain"] [role="tab"][aria-selected="true"] * {
    color: #4f63e8 !important;
    -webkit-text-fill-color: #4f63e8 !important;
    font-weight: 800 !important;
}
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stCheckbox"] label,
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stCheckbox"] label *,
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stCaptionContainer"] *,
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stAppViewContainer"] [data-testid="stMain"] [data-testid="stMarkdownContainer"] li {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    opacity: 1 !important;
}
}/* Sidebar Upload Dropzone Contrast */
section[data-testid="stSidebar"] div[data-testid="stFileUploader"] section {
    background: #1e294b; border: 1px dashed #475569; border-radius: 10px; padding: 8px 10px;
}
section[data-testid="stSidebar"] div[data-testid="stFileUploader"] button {
    background: #4f63e8; color: #fff; border: none;
}
/* Force dark readable text on all tabs, checkboxes, and labels */
.stApp [data-baseweb="tab-list"] button,
.stApp [data-baseweb="tab-list"] button p,
.stApp [data-baseweb="tab-list"] button span,
.stApp [data-baseweb="tab-list"] [role="tab"],
.stApp [data-baseweb="tab-list"] [role="tab"] * {
    color: #111a3b !important;
    -webkit-text-fill-color: #111a3b !important;
    opacity: 1 !important;
    font-weight: 700 !important;
    background-color: #eef2ff !important;
    border-radius: 6px 6px 0 0 !important;
}
.stApp [data-baseweb="tab-list"] button[aria-selected="true"],
.stApp [data-baseweb="tab-list"] button[aria-selected="true"] *,
.stApp [data-baseweb="tab-list"] [role="tab"][aria-selected="true"],
.stApp [data-baseweb="tab-list"] [role="tab"][aria-selected="true"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    background-color: #4f63e8 !important;
}
.stApp [data-testid="stCheckbox"] label,
.stApp [data-testid="stCheckbox"] label * {
    color: #111a3b !important;
    -webkit-text-fill-color: #111a3b !important;
    opacity: 1 !important;
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data loading & helpers
@st.cache_data
def load_file_from_path(path: str, mtime: float) -> pd.DataFrame:
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


def get_active_raw():
    if "uploaded_bytes" in st.session_state:
        name = st.session_state["uploaded_name"]
        buf = io.BytesIO(st.session_state["uploaded_bytes"])
        if name.lower().endswith((".xlsx", ".xls")):
            return pd.read_excel(buf), name
        return pd.read_csv(buf), name
    if os.path.exists(DEFAULT_DATA_PATH):
        return load_file_from_path(DEFAULT_DATA_PATH, os.path.getmtime(DEFAULT_DATA_PATH)), DEFAULT_DATA_PATH
    return None, None

@st.cache_resource
def load_kmeans_bundle(path: str = KMEANS_MODEL_PATH):
    """Loads and caches the pre-trained K-Means dictionary bundle once."""
    if not os.path.exists(path):
        return None, f"Model file not found at `{path}`."
    try:
        bundle = joblib.load(path)
        if not isinstance(bundle, dict) or not {"pipeline", "cluster_names", "features"}.issubset(bundle.keys()):
            return None, "Invalid K-Means bundle: expected keys 'pipeline', 'cluster_names', and 'features'."
        return bundle, None
    except Exception as exc:
        return None, f"Failed to load K-Means model: {exc}"


def render_customer_segmentation():
    """Renders the Customer Segmentation page using the active dataset and Models/kmeans_model.pkl."""
    st.markdown('<div class="welcome">Customer <span style="color:#4f63e8">Segmentation</span></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="tagline">Behavioral clustering powered by pre-trained K-Means &nbsp;•&nbsp; '
                'Segment telemetry &amp; profiling</div>', unsafe_allow_html=True)

    raw, source_name = get_active_raw()
    if raw is None or raw.empty:
        st.markdown("""<div class="vacant"><div style="font-size:2.5rem">📂</div>
            <h3>No dataset available</h3>
            <p>Ensure <b>Data/Main_Clean.csv</b> exists or upload a CSV/Excel file in the left sidebar.</p></div>""",
            unsafe_allow_html=True)
        return

    st.markdown(
        f'<div style="color:#334155;font-size:0.84rem;font-weight:600;margin:-4px 0 12px 0;">'
        f'📁 Active Dataset: <span style="color:#111a3b;">{source_name}</span> ({len(raw):,} total records)</div>',
        unsafe_allow_html=True,
    )

    bundle, model_err = load_kmeans_bundle()
    if model_err:
        st.error(f"❌ {model_err}")
        return

    pipeline = bundle["pipeline"]
    cluster_names = bundle["cluster_names"]
    required_features = list(bundle["features"])  # ['AnnualIncome', 'AnnualPurchaseAmount', 'PurchaseFrequency']

    # Validate that all 3 required K-Means features exist (never use CustomerSegment for predictions)
    missing_req = [col for col in required_features if col not in raw.columns]
    if missing_req:
        st.warning(
            f"⚠️ Cannot run K-Means segmentation because required feature(s) are missing: "
            f"**{', '.join(missing_req)}**. Expected features: `{required_features}`."
        )
        return

    # Preserve all rows; coerce numeric types and let the saved pipeline impute & scale nulls
    work_df = raw.copy()
    for feat in required_features:
        work_df[feat] = pd.to_numeric(work_df[feat], errors="coerce")

    if work_df[required_features].isna().all().all():
        st.warning("⚠️ None of the three required K-Means features contain valid numeric values.")
        return

    raw_clusters = pipeline.predict(work_df[required_features])
    work_df["PredictedSegment"] = pd.Series(raw_clusters, index=work_df.index).map(cluster_names).fillna("Unknown")

    # Apply Top Search Filter if typed
    q = st.session_state.get("search", "").strip().lower()
    if q:
        search_cols = [c for c in ["CustomerID", "Region", "Gender", "ProductCategory", "PredictedSegment"] if c in work_df.columns]
        if search_cols:
            work_df = work_df[work_df[search_cols].astype(str).apply(lambda s: s.str.lower().str.contains(q)).any(axis=1)]
            if work_df.empty:
                st.warning(f"No segmented customers match “{q}”.")
                return

    # ---------------- E. FILTERS (Region, Gender, ProductCategory) ----------------
    with st.container(border=True):
        st.markdown('<div class="ct">🎛️ Segment Filters</div>', unsafe_allow_html=True)
        f1, f2, f3 = st.columns(3)
        filtered_df = work_df.copy()

        with f1:
            if "Region" in filtered_df.columns:
                reg_opts = sorted(filtered_df["Region"].dropna().astype(str).unique().tolist())
                sel_reg = st.multiselect("Region", options=reg_opts, default=[], placeholder="All Regions", key="seg_reg")
                if sel_reg:
                    filtered_df = filtered_df[filtered_df["Region"].astype(str).isin(sel_reg)]
            else:
                st.selectbox("Region", options=["Column not in dataset"], disabled=True, key="seg_reg_na")

        with f2:
            if "Age" in filtered_df.columns:
                age_options = ["18–25 years", "26–35 years", "36–50 years", "50+ years"]
                sel_ages = st.multiselect(
                    "Age Group",
                    options=age_options,
                    default=[],
                    placeholder="All Age Groups",
                    key="seg_age_group",
                )
                if sel_ages:
                    age_num = pd.to_numeric(filtered_df["Age"], errors="coerce")
                    age_mask = pd.Series(False, index=filtered_df.index)
                    if "18–25 years" in sel_ages:
                        age_mask |= (age_num >= 18) & (age_num <= 25)
                    if "26–35 years" in sel_ages:
                        age_mask |= (age_num >= 26) & (age_num <= 35)
                    if "36–50 years" in sel_ages:
                        age_mask |= (age_num >= 36) & (age_num <= 50)
                    if "50+ years" in sel_ages:
                        age_mask |= (age_num > 50)
                    filtered_df = filtered_df[age_mask]
            else:
                st.selectbox("Age Group", options=["Column not in dataset"], disabled=True, key="seg_age_na")

        with f3:
            if "ProductCategory" in filtered_df.columns:
                cat_opts = sorted(filtered_df["ProductCategory"].dropna().astype(str).unique().tolist())
                sel_cat = st.multiselect("Product Category", options=cat_opts, default=[], placeholder="All Categories", key="seg_cat")
                if sel_cat:
                    filtered_df = filtered_df[filtered_df["ProductCategory"].astype(str).isin(sel_cat)]
            else:
                st.selectbox("Product Category", options=["Column not in dataset"], disabled=True, key="seg_cat_na")

    if filtered_df.empty:
        st.warning("⚠️ No customers match the selected filters. Clear one or more filters to view segments.")
        return

    st.write("")

    # ---------------- A. 4 KPI CARDS ----------------
    total_cust = len(filtered_df)
    seg_counts = filtered_df["PredictedSegment"].value_counts()
    num_segments = int(seg_counts.shape[0])
    spend_s = pd.to_numeric(filtered_df["AnnualPurchaseAmount"], errors="coerce")
    avg_spend = float(spend_s.mean()) if spend_s.notna().any() else 0.0
    top_seg = str(seg_counts.index[0])
    top_pct = (seg_counts.iloc[0] / total_cust) * 100

    c = st.columns(4)
    kpi(c[0], "👥", "Total Customers", f"{total_cust:,}", "Filtered active cohort", "#e8f1fd")
    kpi(c[1], "🧩", "Number of Segments", f"{num_segments}", "K-Means behavioral clusters", "#e3f6ec")
    kpi(c[2], CURRENCY, "Average Annual Spend", money(avg_spend), "Per customer annual mean", "#f0eafd")
    kpi(c[3], "🏆", "Top Segment", top_seg, f"{seg_counts.iloc[0]:,} customers ({top_pct:.1f}%)", "#fdf3df")
    st.write("")

    # ---------------- B. DONUT CHART & C. BAR CHART ----------------
    segment_order = ["Premium", "Regular", "Budget"]
    segment_colors = {
        "Budget": "#fb923c",   # Orange
        "Regular": "#22c277",  # Green
        "Premium": "#3b82f6",  # Blue
    }
    ordered_segs = [s for s in segment_order if s in seg_counts.index] + [
        s for s in seg_counts.index if s not in segment_order
    ]

    r_charts = st.columns([1, 1.2])

    with r_charts[0]:
        st.markdown('<div class="card"><h4>Segment Distribution</h4>', unsafe_allow_html=True)
        donut_vals = [int(seg_counts[s]) for s in ordered_segs]
        donut_colors = [segment_colors.get(s, "#94a3b8") for s in ordered_segs]

        legend_labels = [f"{s} ({seg_counts[s]:,})" for s in ordered_segs]
        fig_donut = go.Figure(go.Pie(
            labels=legend_labels,
            values=donut_vals,
            hole=0.56,
            sort=False,
            marker=dict(colors=donut_colors, line=dict(color="#ffffff", width=2)),
            textinfo="percent",
            textposition="inside",
            insidetextorientation="horizontal",
            textfont=dict(size=12, color="#ffffff"),
            customdata=ordered_segs,
            hovertemplate="<b>%{customdata}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
        ))
        fig_donut.add_annotation(
            text=f"<b>{total_cust:,}</b><br>Customers",
            showarrow=False,
            font=dict(size=13, color="#172033"),
        )
        fig_donut.update_layout(
            legend=dict(
                orientation="h",
                x=0.5,
                xanchor="center",
                y=-0.08,
                font=dict(size=11, color="#172033"),
            )
        )
        fig_donut = style_chart(fig_donut, h=320)
        fig_donut.update_layout(margin=dict(l=16, r=16, t=24, b=42))
        st.plotly_chart(fig_donut, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with r_charts[1]:
        st.markdown('<div class="card"><h4>Average Annual Purchase Amount by Segment</h4>', unsafe_allow_html=True)
        avg_by_seg = (
            filtered_df.groupby("PredictedSegment")["AnnualPurchaseAmount"]
            .mean()
            .reindex(ordered_segs)
            .fillna(0.0)
        )
        bar_colors = [segment_colors.get(s, "#94a3b8") for s in ordered_segs]

        fig_bar = go.Figure(go.Bar(
            x=ordered_segs,
            y=avg_by_seg.values,
            marker_color=bar_colors,
            text=[money(v) for v in avg_by_seg.values],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=12, color="#172033"),
            hovertemplate="<b>%{x}</b><br>Avg Annual Spend: %{text}<extra></extra>",
        ))
        max_val = float(avg_by_seg.max()) if len(avg_by_seg) > 0 and avg_by_seg.max() > 0 else 1000.0
        fig_bar.update_yaxes(
            range=[0, max_val * 1.28],
            gridcolor="#e2e8f0",
            tickprefix=CURRENCY,
            tickformat="~s",
        )
        st.plotly_chart(style_chart(fig_bar, h=300), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")

    # ---------------- D. SEGMENT CHARACTERISTICS TABLE ----------------
    with st.container(border=True):
        st.markdown('<div class="ct">📋 Segment Characteristics</div>', unsafe_allow_html=True)
        metric_cols = {
            "Age": "Average Age",
            "AnnualIncome": "Average Annual Income",
            "PurchaseFrequency": "Average Purchase Frequency",
            "AnnualPurchaseAmount": "Average Annual Purchase Amount",
            "ReturnRate": "Average Return Rate",
            "DiscountUsage": "Average Discount Usage",
        }
        rows = []
        for seg_name in ordered_segs:
            sub = filtered_df[filtered_df["PredictedSegment"] == seg_name]
            row = {"Segment": seg_name, "Customer Count": f"{len(sub):,}"}
            for raw_col, label in metric_cols.items():
                if raw_col in sub.columns:
                    s_num = pd.to_numeric(sub[raw_col], errors="coerce")
                    if s_num.notna().any():
                        val = float(s_num.mean())
                        if raw_col in ("AnnualIncome", "AnnualPurchaseAmount"):
                            row[label] = money(val)
                        elif raw_col == "Age":
                            row[label] = f"{val:.1f} yrs"
                        elif raw_col == "PurchaseFrequency":
                            row[label] = f"{val:.1f}"
                        else:
                            row[label] = f"{val:.2f}"
                    else:
                        row[label] = "N/A"
                else:
                    row[label] = "N/A"
            rows.append(row)

        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.write("")

    # ---------------- F. SEGMENT INSIGHTS CARDS (Premium, Regular, Budget) ----------------
    st.markdown('<div class="sec" style="margin-bottom:8px;">Segment Insights</div>', unsafe_allow_html=True)
    ins_cols = st.columns(3)
    meta = {
        "Premium": ("👑", "#e8f1fd", "#3b82f6", "High-spending loyal customers driving top-line revenue."),
        "Regular": ("⭐", "#e3f6ec", "#22c277", "Consistent mid-tier buyers with strong repeat potential."),
        "Budget": ("🏷️", "#fdf3df", "#fb923c", "Value-conscious shoppers responsive to targeted promotions."),
    }

    for idx, seg_name in enumerate(["Premium", "Regular", "Budget"]):
        icon, bg, accent, desc = meta[seg_name]
        sub = filtered_df[filtered_df["PredictedSegment"] == seg_name]
        cnt = len(sub)
        inc_s = pd.to_numeric(sub["AnnualIncome"], errors="coerce")
        spd_s = pd.to_numeric(sub["AnnualPurchaseAmount"], errors="coerce")
        frq_s = pd.to_numeric(sub["PurchaseFrequency"], errors="coerce")

        inc_txt = money(inc_s.mean()) if cnt > 0 and inc_s.notna().any() else f"{CURRENCY} 0"
        spd_txt = money(spd_s.mean()) if cnt > 0 and spd_s.notna().any() else f"{CURRENCY} 0"
        frq_txt = f"{frq_s.mean():.1f} / yr" if cnt > 0 and frq_s.notna().any() else "0.0 / yr"

        with ins_cols[idx]:
            st.markdown(f"""
            <div class="card" style="border-top: 4px solid {accent};">
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                    <div style="width:36px;height:36px;border-radius:50%;background:{bg};display:flex;align-items:center;justify-content:center;font-size:1.1rem;">{icon}</div>
                    <div>
                        <div style="font-size:1rem;font-weight:800;color:#111a3b;">{seg_name} Segment</div>
                        <div style="font-size:.72rem;color:#64748b;">{desc}</div>
                    </div>
                </div>
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px;padding-top:10px;border-top:1px solid #eef0f6;font-size:.78rem;">
                    <div><span style="color:#64748b;">Customers:</span><br><b style="color:#111a3b;">{cnt:,}</b></div>
                    <div><span style="color:#64748b;">Avg Income:</span><br><b style="color:#111a3b;">{inc_txt}</b></div>
                    <div><span style="color:#64748b;">Avg Spending:</span><br><b style="color:#111a3b;">{spd_txt}</b></div>
                    <div><span style="color:#64748b;">Purchase Freq:</span><br><b style="color:#111a3b;">{frq_txt}</b></div>
                </div>
            </div>
            """, unsafe_allow_html=True)
SPENDING_FEATURES = [
    "PurchaseFrequency",
    "AnnualIncome",
    "Recency",
    "CustomerTenure",
    "ReturnRate",
    "Age",
]


@st.cache_resource
def load_spending_model(path: str = SPENDING_MODEL_PATH):
    """Loads and caches the pre-trained Annual Spending regression pipeline."""
    if not os.path.exists(path):
        return None, f"Regression model file not found at `{path}`."
    try:
        reg_model = joblib.load(path)
        if not hasattr(reg_model, "predict"):
            return None, f"Loaded object at `{path}` does not expose a `.predict()` method."
        return reg_model, None
    except Exception as exc:
        return None, f"Failed to load spending prediction model: {exc}"


def _resolve_recency_column(work_df: pd.DataFrame) -> pd.DataFrame:
    """Uses existing Recency column if present; otherwise derives it from LastPurchaseDate using the dataset reference date (2025-12-31)."""
    if "Recency" not in work_df.columns and "LastPurchaseDate" in work_df.columns:
        parsed_dates = pd.to_datetime(work_df["LastPurchaseDate"], errors="coerce")
        work_df["Recency"] = (pd.Timestamp("2025-12-31") - parsed_dates).dt.days
    return work_df


def _assign_spending_potential_groups(pred_series: pd.Series) -> tuple[pd.Series, float, float]:
    """
    Derives mutually exclusive Spending Potential groups using 25th and 75th percentiles
    computed on the full active dataset BEFORE filtering:
      - High Spending Potential:   pred > p75
      - Medium Spending Potential: p25 <= pred <= p75
      - Low Spending Potential:    pred < p25
    """
    valid = pred_series.dropna()
    if valid.empty:
        return pd.Series("Unknown", index=pred_series.index), np.nan, np.nan

    p25 = float(np.percentile(valid, 25))
    p75 = float(np.percentile(valid, 75))

    groups = pd.Series("Medium Spending Potential", index=pred_series.index, dtype="object")
    groups[pred_series.isna()] = "Unknown"
    groups[pred_series > p75] = "High Spending Potential"
    groups[pred_series < p25] = "Low Spending Potential"
    return groups, p25, p75


def _apply_spending_filters(work_df: pd.DataFrame) -> pd.DataFrame:
    """Renders Region, Age Group, and Product Category multiselect filters matching Customer Segmentation."""
    with st.container(border=True):
        st.markdown('<div class="ct">🎛️ Cohort Filters</div>', unsafe_allow_html=True)
        f1, f2, f3 = st.columns(3)
        filtered = work_df.copy()

        with f1:
            if "Region" in filtered.columns:
                reg_opts = sorted(filtered["Region"].dropna().astype(str).unique().tolist())
                sel_reg = st.multiselect(
                    "Region",
                    options=reg_opts,
                    default=[],
                    placeholder="All Regions",
                    key="sp_filter_region",
                )
                if sel_reg:
                    filtered = filtered[filtered["Region"].astype(str).isin(sel_reg)]
            else:
                st.selectbox("Region", options=["Column not in dataset"], disabled=True, key="sp_reg_na")

        with f2:
            if "Age" in filtered.columns:
                age_options = ["18–25 years", "26–35 years", "36–50 years", "50+ years"]
                sel_ages = st.multiselect(
                    "Age Group",
                    options=age_options,
                    default=[],
                    placeholder="All Age Groups",
                    key="sp_filter_age_group",
                )
                if sel_ages:
                    age_num = pd.to_numeric(filtered["Age"], errors="coerce")
                    age_mask = pd.Series(False, index=filtered.index)
                    if "18–25 years" in sel_ages:
                        age_mask |= (age_num >= 18) & (age_num <= 25)
                    if "26–35 years" in sel_ages:
                        age_mask |= (age_num >= 26) & (age_num <= 35)
                    if "36–50 years" in sel_ages:
                        age_mask |= (age_num >= 36) & (age_num <= 50)
                    if "50+ years" in sel_ages:
                        age_mask |= (age_num > 50)
                    filtered = filtered[age_mask]
            else:
                st.selectbox("Age Group", options=["Column not in dataset"], disabled=True, key="sp_age_na")

        with f3:
            if "ProductCategory" in filtered.columns:
                cat_opts = sorted(filtered["ProductCategory"].dropna().astype(str).unique().tolist())
                sel_cat = st.multiselect(
                    "Product Category",
                    options=cat_opts,
                    default=[],
                    placeholder="All Categories",
                    key="sp_filter_cat",
                )
                if sel_cat:
                    filtered = filtered[filtered["ProductCategory"].astype(str).isin(sel_cat)]
            else:
                st.selectbox("Product Category", options=["Column not in dataset"], disabled=True, key="sp_cat_na")

    return filtered


def _build_grouped_potential_table(df_sub: pd.DataFrame, group_col: str, label_col: str) -> pd.DataFrame:
    """Aggregates customer counts, predicted spending stats, and high-potential share by group_col."""
    rows = []
    for grp_val, grp_df in df_sub.groupby(group_col, dropna=True):
        cnt = int(len(grp_df))
        pred_s = grp_df["PredictedAnnualPurchaseAmount"].dropna()
        avg_pred = float(pred_s.mean()) if not pred_s.empty else np.nan
        med_pred = float(pred_s.median()) if not pred_s.empty else np.nan
        tot_pred = float(pred_s.sum()) if not pred_s.empty else 0.0
        hp_cnt = int((grp_df["SpendingPotentialGroup"] == "High Spending Potential").sum())
        hp_pct = (hp_cnt / cnt * 100.0) if cnt > 0 else 0.0

        rows.append({
            label_col: str(grp_val),
            "Customer Count": cnt,
            "_avg_pred": avg_pred,
            "_med_pred": med_pred,
            "_tot_pred": tot_pred,
            "_hp_cnt": hp_cnt,
            "_hp_pct": hp_pct,
        })

    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .sort_values(by="_avg_pred", ascending=False, na_position="last")
        .reset_index(drop=True)
    )


def render_spending_prediction():
    """Business Intelligence dashboard analyzing predicted annual spending potential across cohorts, regions, and product categories."""
    # 1. Page Title & Short Description
    st.markdown(
        '<div class="welcome">Spending <span style="color:#4f63e8">Prediction</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="tagline">Analyze predicted annual spending potential &nbsp;•&nbsp; '
        'Identify high-potential cohorts &nbsp;•&nbsp; Guide targeted retention &amp; marketing strategy</div>',
        unsafe_allow_html=True,
    )

    # 2. Active Dataset Information & Saved Pipeline Loading
    raw, source_name = get_active_raw()
    if raw is None or raw.empty:
        st.markdown(
            """<div class="vacant"><div style="font-size:2.5rem">📂</div>
            <h3>No dataset available</h3>
            <p>Ensure <b>Data/Main_Clean.csv</b> exists or upload a CSV/Excel file in the left sidebar.</p></div>""",
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        f'<div style="color:#334155;font-size:0.84rem;font-weight:600;margin:-4px 0 12px 0;">'
        f'📁 Active Dataset: <span style="color:#111a3b;">{source_name}</span> ({len(raw):,} total records)</div>',
        unsafe_allow_html=True,
    )

    reg_model, model_err = load_spending_model()
    if model_err:
        st.error(f"❌ {model_err}")
        return

    expected_features = (
        list(reg_model.feature_names_in_)
        if hasattr(reg_model, "feature_names_in_")
        else list(SPENDING_FEATURES)
    )

    # Preserve original dataset columns & rows; compute Recency only if absent
    work_df = _resolve_recency_column(raw.copy())
    if "CustomerTenure" not in work_df.columns and "CustomerTenureMonths" in work_df.columns:
        work_df["CustomerTenure"] = pd.to_numeric(work_df["CustomerTenureMonths"], errors="coerce") / 12.0

    norm_col_map = {c.lower().replace(" ", "").replace("_", ""): c for c in work_df.columns}
    missing_cols = []
    feat_df = pd.DataFrame(index=work_df.index)

    for feat in expected_features:
        if feat in work_df.columns:
            feat_df[feat] = pd.to_numeric(work_df[feat], errors="coerce")
        else:
            matched = norm_col_map.get(feat.lower().replace(" ", "").replace("_", ""))
            if matched is not None:
                feat_df[feat] = pd.to_numeric(work_df[matched], errors="coerce")
            else:
                missing_cols.append(feat)
                feat_df[feat] = np.nan

    if len(missing_cols) == len(expected_features) or feat_df.isna().all().all():
        st.warning(
            f"⚠️ Cannot run Spending Prediction because none of the required model features "
            f"(`{expected_features}`) are available in **{source_name}**."
        )
        return

    if missing_cols:
        st.info(
            f"ℹ️ **{source_name}** is missing **{', '.join(missing_cols)}**. "
            f"Using the saved regression pipeline's built-in median imputer for those feature(s)."
        )

    if feat_df.isna().all().all():
        st.warning("⚠️ None of the required model features contain valid numeric values in the active dataset.")
        return

    # Run saved pipeline directly without retraining or manual scaling/imputation
    work_df["PredictedAnnualPurchaseAmount"] = np.clip(
        reg_model.predict(feat_df[expected_features]), 0.0, None
    )

    # Calculate 25th & 75th percentile thresholds on the COMPLETE active dataset BEFORE filtering
    work_df["SpendingPotentialGroup"], p25_full, p75_full = _assign_spending_potential_groups(
        work_df["PredictedAnnualPurchaseAmount"]
    )

    # Apply Top Search Bar filter if typed
    q = st.session_state.get("search", "").strip().lower()
    if q:
        search_cols = [
            c for c in ["CustomerID", "Region", "Gender", "ProductCategory", "SpendingPotentialGroup"]
            if c in work_df.columns
        ]
        if search_cols:
            mask = work_df[search_cols].astype(str).apply(lambda s: s.str.lower().str.contains(q)).any(axis=1)
            work_df = work_df.loc[mask].copy()
            if work_df.empty:
                st.warning(f"No customers match “{q}”.")
                return

    # 3. Filters (Region, Age Group, Product Category)
    filtered_df = _apply_spending_filters(work_df)
    if filtered_df.empty:
        st.warning("⚠️ No customers match the selected filters. Clear one or more filters to view spending potential.")
        return

    st.write("")

    # 4. Four KPI Cards
    total_cust = int(len(filtered_df))
    pred_s = filtered_df["PredictedAnnualPurchaseAmount"].dropna()
    avg_pred = float(pred_s.mean()) if not pred_s.empty else 0.0
    tot_pred = float(pred_s.sum()) if not pred_s.empty else 0.0
    high_cnt = int((filtered_df["SpendingPotentialGroup"] == "High Spending Potential").sum())
    high_pct = (high_cnt / total_cust * 100.0) if total_cust > 0 else 0.0

    c = st.columns(4)
    kpi(c[0], "👥", "Total Customers", f"{total_cust:,}", "Filtered customer cohort", "#e8f1fd")
    kpi(c[1], "📈", "Avg. Predicted Annual Spending", money(avg_pred), "Per-customer model estimate", "#e3f6ec")
    kpi(c[2], "💼", "Total Predicted Annual Spending", format_inr(tot_pred), "Estimated cohort spend (not actual revenue)", "#f0eafd")
    kpi(c[3], "🌟", "High-Potential Customers", f"{high_cnt:,}", f"{high_pct:.1f}% of filtered cohort (> {money(p75_full)})", "#fdf3df")

    st.write("")

    # 5. Customer Predicted Annual Spending Distribution
    st.markdown('<div class="sec" style="margin-bottom:8px;">Customer Predicted Annual Spending Distribution</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="ct">📊 Customer Predicted Annual Spending Distribution</div>', unsafe_allow_html=True)
        hist_vals = pred_s.sample(min(50_000, len(pred_s)), random_state=42) if len(pred_s) > 50_000 else pred_s
        fig_dist = px.histogram(
            hist_vals,
            x="PredictedAnnualPurchaseAmount",
            nbins=28,
            color_discrete_sequence=["#4f63e8"],
        )
        fig_dist.add_vline(
            x=avg_pred,
            line_dash="dash",
            line_color="#22c277",
            line_width=2,
            annotation_text=f"Cohort Mean: {money(avg_pred)}",
            annotation_position="top right",
            annotation_font=dict(size=11, color="#172033"),
        )
        fig_dist.update_traces(
            marker_line_width=1,
            marker_line_color="#3b82f6",
            hovertemplate=f"<b>Predicted Spend Range:</b> {CURRENCY}%{{x}}<br><b>Customers:</b> %{{y:,}}<extra></extra>",
        )
        fig_dist = style_chart(fig_dist, h=300)
        fig_dist.update_layout(margin=dict(l=12, r=16, t=28, b=16))
        fig_dist.update_xaxes(
            title_text=f"Predicted Annual Spending ({CURRENCY})",
            tickprefix=CURRENCY,
            tickformat="~s",
            gridcolor="#e2e8f0",
        )
        fig_dist.update_yaxes(title_text="Number of Customers", gridcolor="#e2e8f0")
        st.plotly_chart(fig_dist, use_container_width=True)

    st.write("")

    # 6. Customer Spending Potential Segmentation (Percentile-Based)
    st.markdown('<div class="sec" style="margin-bottom:4px;">Customer Spending Potential Segmentation</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div style="color:#475569;font-size:0.82rem;margin-bottom:10px;">'
        f'ℹ️ Derived model-based spending tiers using full-dataset percentile thresholds '
        f'(<b>Low:</b> &lt; {money(p25_full)} &nbsp;|&nbsp; '
        f'<b>Medium:</b> {money(p25_full)}–{money(p75_full)} &nbsp;|&nbsp; '
        f'<b>High:</b> &gt; {money(p75_full)}). These reflect predicted spending potential, not guaranteed revenue.</div>',
        unsafe_allow_html=True,
    )

    pot_order = ["High Spending Potential", "Medium Spending Potential", "Low Spending Potential"]
    pot_short = {
        "High Spending Potential": "High Potential",
        "Medium Spending Potential": "Medium Potential",
        "Low Spending Potential": "Low Potential",
    }
    pot_colors = {
        "High Spending Potential": "#3b82f6",    # Blue
        "Medium Spending Potential": "#22c277",  # Green
        "Low Spending Potential": "#fb923c",     # Orange
    }

    pot_counts = filtered_df["SpendingPotentialGroup"].value_counts()
    sp_c1, sp_c2 = st.columns([1, 1.2])

    with sp_c1:
        st.markdown('<div class="card"><h4>Customer Share by Spending Potential</h4>', unsafe_allow_html=True)
        d_vals = [int(pot_counts.get(g, 0)) for g in pot_order]
        d_labels = [f"{pot_short[g]} ({pot_counts.get(g, 0):,})" for g in pot_order]
        d_colors = [pot_colors[g] for g in pot_order]

        fig_pot_donut = go.Figure(go.Pie(
            labels=d_labels,
            values=d_vals,
            hole=0.56,
            sort=False,
            marker=dict(colors=d_colors, line=dict(color="#ffffff", width=2)),
            textinfo="percent",
            textposition="inside",
            insidetextorientation="horizontal",
            textfont=dict(size=12, color="#ffffff"),
            customdata=pot_order,
            hovertemplate="<b>%{customdata}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
        ))
        fig_pot_donut.add_annotation(
            text=f"<b>{total_cust:,}</b><br>Customers",
            showarrow=False,
            font=dict(size=13, color="#172033"),
        )
        fig_pot_donut = style_chart(fig_pot_donut, h=310)
        fig_pot_donut.update_layout(
            margin=dict(l=16, r=16, t=20, b=44),
            legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.08, font=dict(size=11, color="#172033")),
        )
        st.plotly_chart(fig_pot_donut, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with sp_c2:
        st.markdown('<div class="card"><h4>Average Predicted Annual Spending by Group</h4>', unsafe_allow_html=True)
        avg_pot = (
            filtered_df.groupby("SpendingPotentialGroup")["PredictedAnnualPurchaseAmount"]
            .mean()
            .reindex(pot_order)
            .fillna(0.0)
        )
        fig_pot_bar = go.Figure(go.Bar(
            x=[pot_short[g] for g in pot_order],
            y=avg_pot.values,
            marker_color=[pot_colors[g] for g in pot_order],
            text=[money(v) for v in avg_pot.values],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=12, color="#172033"),
            customdata=pot_order,
            hovertemplate="<b>%{customdata}</b><br>Avg Predicted Spend: %{text}<extra></extra>",
        ))
        max_pot_y = float(avg_pot.max()) if avg_pot.max() > 0 else 1000.0
        fig_pot_bar = style_chart(fig_pot_bar, h=310)
        fig_pot_bar.update_layout(margin=dict(l=12, r=16, t=24, b=16), showlegend=False)
        fig_pot_bar.update_yaxes(
            range=[0, max_pot_y * 1.28],
            gridcolor="#e2e8f0",
            tickprefix=CURRENCY,
            tickformat="~s",
            title_text=f"Avg Predicted Spend ({CURRENCY})",
        )
        st.plotly_chart(fig_pot_bar, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<div class="ct">📋 Spending Potential Summary</div>', unsafe_allow_html=True)
        pot_rows = []
        for g in pot_order:
            sub = filtered_df[filtered_df["SpendingPotentialGroup"] == g]
            cnt = int(len(sub))
            pct = (cnt / total_cust * 100.0) if total_cust > 0 else 0.0
            s_p = sub["PredictedAnnualPurchaseAmount"].dropna()
            pot_rows.append({
                "Spending Potential Group": g,
                "Customer Count": f"{cnt:,}",
                "Customer Percentage": f"{pct:.1f}%",
                "Average Predicted Annual Spending": money(float(s_p.mean())) if not s_p.empty else "N/A",
                "Median Predicted Annual Spending": money(float(s_p.median())) if not s_p.empty else "N/A",
                "Total Predicted Annual Spending": format_inr(float(s_p.sum())) if not s_p.empty else "N/A",
            })
        st.dataframe(pd.DataFrame(pot_rows), hide_index=True, use_container_width=True)

    st.write("")

    # 7. Regional Spending Potential
    reg_summary = pd.DataFrame()
    if "Region" in filtered_df.columns and filtered_df["Region"].notna().any():
        st.markdown('<div class="sec" style="margin-bottom:8px;">Regional Spending Potential</div>', unsafe_allow_html=True)
        reg_summary = _build_grouped_potential_table(filtered_df, "Region", "Region")

        if not reg_summary.empty:
            r_chart_col, r_tbl_col = st.columns([1.15, 1.25])
            with r_chart_col:
                st.markdown('<div class="card"><h4>Average Predicted Annual Spending by Region</h4>', unsafe_allow_html=True)
                fig_reg = go.Figure(go.Bar(
                    x=reg_summary["Region"],
                    y=reg_summary["_avg_pred"],
                    marker_color=PALETTE[: len(reg_summary)],
                    text=[money(v) if pd.notna(v) else "N/A" for v in reg_summary["_avg_pred"]],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=11, color="#172033"),
                    hovertemplate="<b>%{x}</b><br>Avg Predicted Spend: %{text}<extra></extra>",
                ))
                max_ry = float(reg_summary["_avg_pred"].max()) if pd.notna(reg_summary["_avg_pred"].max()) and reg_summary["_avg_pred"].max() > 0 else 1000.0
                fig_reg = style_chart(fig_reg, h=320)
                fig_reg.update_layout(margin=dict(l=12, r=16, t=28, b=16), showlegend=False)
                fig_reg.update_xaxes(title_text="Region")
                fig_reg.update_yaxes(
                    title_text=f"Avg Predicted Spend ({CURRENCY})",
                    tickprefix=CURRENCY,
                    tickformat="~s",
                    gridcolor="#e2e8f0",
                    range=[0, max_ry * 1.28],
                )
                st.plotly_chart(fig_reg, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with r_tbl_col:
                with st.container(border=True):
                    st.markdown('<div class="ct">📋 Regional Spending Potential Summary</div>', unsafe_allow_html=True)
                    reg_tbl = pd.DataFrame({
                        "Region": reg_summary["Region"],
                        "Customers": reg_summary["Customer Count"].map(lambda x: f"{x:,}"),
                        "Avg Predicted": reg_summary["_avg_pred"].map(lambda v: money(v) if pd.notna(v) else "N/A"),
                        "Median Predicted": reg_summary["_med_pred"].map(lambda v: money(v) if pd.notna(v) else "N/A"),
                        "Total Predicted": reg_summary["_tot_pred"].map(format_inr),
                        "High-Potential": reg_summary["_hp_cnt"].map(lambda x: f"{x:,}"),
                        "High-Potential %": reg_summary["_hp_pct"].map(lambda v: f"{v:.1f}%"),
                    })
                    st.dataframe(reg_tbl, hide_index=True, use_container_width=True)

        st.write("")

    # 8. Product Category Spending Potential
    cat_summary = pd.DataFrame()
    if "ProductCategory" in filtered_df.columns and filtered_df["ProductCategory"].notna().any():
        st.markdown('<div class="sec" style="margin-bottom:8px;">Product Category Spending Potential</div>', unsafe_allow_html=True)
        cat_summary = _build_grouped_potential_table(filtered_df, "ProductCategory", "Product Category")

        if not cat_summary.empty:
            c_chart_col, c_tbl_col = st.columns([1.15, 1.25])
            with c_chart_col:
                st.markdown('<div class="card"><h4>Average Predicted Annual Spending by Product Category</h4>', unsafe_allow_html=True)
                fig_cat = go.Figure(go.Bar(
                    x=cat_summary["Product Category"],
                    y=cat_summary["_avg_pred"],
                    marker_color=CAT_COLORS[: len(cat_summary)],
                    text=[money(v) if pd.notna(v) else "N/A" for v in cat_summary["_avg_pred"]],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=11, color="#172033"),
                    hovertemplate="<b>%{x}</b><br>Avg Predicted Spend: %{text}<extra></extra>",
                ))
                max_cy = float(cat_summary["_avg_pred"].max()) if pd.notna(cat_summary["_avg_pred"].max()) and cat_summary["_avg_pred"].max() > 0 else 1000.0
                fig_cat = style_chart(fig_cat, h=330)
                fig_cat.update_layout(margin=dict(l=12, r=16, t=28, b=26), showlegend=False)
                fig_cat.update_xaxes(
                    title_text="Product Category",
                    tickangle=-18 if len(cat_summary) > 5 else 0,
                )
                fig_cat.update_yaxes(
                    title_text=f"Avg Predicted Spend ({CURRENCY})",
                    tickprefix=CURRENCY,
                    tickformat="~s",
                    gridcolor="#e2e8f0",
                    range=[0, max_cy * 1.28],
                )
                st.plotly_chart(fig_cat, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with c_tbl_col:
                with st.container(border=True):
                    st.markdown('<div class="ct">📋 Product Category Spending Potential Summary</div>', unsafe_allow_html=True)
                    cat_tbl = pd.DataFrame({
                        "Product Category": cat_summary["Product Category"],
                        "Customers": cat_summary["Customer Count"].map(lambda x: f"{x:,}"),
                        "Avg Predicted": cat_summary["_avg_pred"].map(lambda v: money(v) if pd.notna(v) else "N/A"),
                        "Median Predicted": cat_summary["_med_pred"].map(lambda v: money(v) if pd.notna(v) else "N/A"),
                        "Total Predicted": cat_summary["_tot_pred"].map(format_inr),
                        "High-Potential": cat_summary["_hp_cnt"].map(lambda x: f"{x:,}"),
                        "High-Potential %": cat_summary["_hp_pct"].map(lambda v: f"{v:.1f}%"),
                    })
                    st.dataframe(cat_tbl, hide_index=True, use_container_width=True)

        st.write("")

    # 9. Customer Profile Analysis
    st.markdown('<div class="sec" style="margin-bottom:4px;">Customer Profile Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div style="color:#475569;font-size:0.82rem;margin-bottom:8px;">'
        'ℹ️ Descriptive demographic and behavioral associations observed across predicted spending-potential tiers.</div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown('<div class="ct">🧬 Profile Comparison by Spending Potential Group</div>', unsafe_allow_html=True)
        prof_rows = []
        for g in pot_order:
            sub = filtered_df[filtered_df["SpendingPotentialGroup"] == g]
            cnt = int(len(sub))

            def _mean_fmt(col_name: str, fmt_type: str) -> str:
                if cnt == 0 or col_name not in sub.columns:
                    return "N/A"
                s = pd.to_numeric(sub[col_name], errors="coerce").dropna()
                if s.empty:
                    return "N/A"
                val = float(s.mean())
                if fmt_type == "money":
                    return money(val)
                if fmt_type == "age":
                    return f"{val:.1f} yrs"
                if fmt_type == "tenure":
                    return f"{val:.2f} yrs"
                if fmt_type == "freq":
                    return f"{val:.1f}"
                if fmt_type == "pct":
                    return f"{val * 100:.1f}%"
                return f"{val:.2f}"

            prof_rows.append({
                "Spending Potential Group": g,
                "Customer Count": f"{cnt:,}",
                "Average Age": _mean_fmt("Age", "age"),
                "Average Annual Income": _mean_fmt("AnnualIncome", "money"),
                "Average Purchase Frequency": _mean_fmt("PurchaseFrequency", "freq"),
                "Average Customer Tenure": _mean_fmt("CustomerTenure", "tenure"),
                "Average Return Rate": _mean_fmt("ReturnRate", "pct"),
                "Average Predicted Annual Spending": _mean_fmt("PredictedAnnualPurchaseAmount", "money"),
            })
        st.dataframe(pd.DataFrame(prof_rows), hide_index=True, use_container_width=True)

    st.write("")

    # 10. Top Predicted Spending Customers
    st.markdown('<div class="sec" style="margin-bottom:8px;">Top Predicted Spending Customers</div>', unsafe_allow_html=True)
    with st.container(border=True):
        top_hdr1, top_hdr2 = st.columns([3, 1])
        top_hdr1.markdown('<div class="ct">🏆 Highest Predicted Spending Accounts (Prioritized Outreach)</div>', unsafe_allow_html=True)
        top_n = top_hdr2.radio(
            "Top N",
            options=[10, 20],
            horizontal=True,
            key="sp_top_n_customers",
            label_visibility="collapsed",
        )
        candidate_cols = [
            "CustomerID",
            "Region",
            "ProductCategory",
            "Age",
            "PurchaseFrequency",
            "AnnualIncome",
            "PredictedAnnualPurchaseAmount",
            "SpendingPotentialGroup",
        ]
        avail_top_cols = [col for col in candidate_cols if col in filtered_df.columns]
        top_cust_df = (
            filtered_df.sort_values(by="PredictedAnnualPurchaseAmount", ascending=False)
            .head(top_n)[avail_top_cols]
            .copy()
        )
        if "SpendingPotentialGroup" in top_cust_df.columns:
            top_cust_df = top_cust_df.rename(columns={"SpendingPotentialGroup": "Spending Potential Group"})

        top_col_cfg = {
            "AnnualIncome": st.column_config.NumberColumn(f"Annual Income ({CURRENCY})", format=f"{CURRENCY} %,.0f"),
            "PredictedAnnualPurchaseAmount": st.column_config.NumberColumn(
                f"Predicted Annual Spending ({CURRENCY})", format=f"{CURRENCY} %,.0f"
            ),
        }
        st.dataframe(top_cust_df, hide_index=True, use_container_width=True, column_config=top_col_cfg)

    st.write("")

    # 11. Dynamic Business Insights
    st.markdown('<div class="sec" style="margin-bottom:8px;">Business Insights</div>', unsafe_allow_html=True)
    insights = []

    # High-potential cohort size & share
    insights.append((
        "🌟", "#fdf3df", "#fb923c",
        f"{high_cnt:,} High-Potential Customers ({high_pct:.1f}%)",
        f"In the current selection, {high_cnt:,} customers exceed the {money(p75_full)} predicted spending threshold "
        f"and represent priority candidates for personalized VIP retention.",
    ))

    # Largest spending-potential group
    if not pot_counts.empty:
        dom_grp = str(pot_counts.index[0])
        dom_cnt = int(pot_counts.iloc[0])
        dom_pct = (dom_cnt / total_cust * 100.0) if total_cust > 0 else 0.0
        insights.append((
            "📊", "#e3f6ec", "#22c277",
            f"Largest Tier: {dom_grp}",
            f"{dom_grp} accounts for the largest share of the filtered cohort with {dom_cnt:,} customers ({dom_pct:.1f}%).",
        ))

    # Highest average predicted spending region
    if not reg_summary.empty and reg_summary["_avg_pred"].notna().any():
        top_reg = reg_summary.dropna(subset=["_avg_pred"]).iloc[0]
        insights.append((
            "🌍", "#e8f1fd", "#3b82f6",
            f"Highest Regional Potential: {top_reg['Region']}",
            f"{top_reg['Region']} records the highest average predicted annual spending at {money(top_reg['_avg_pred'])}. "
            f"Consider investigating this region for targeted retention and premium engagement campaigns.",
        ))

        top_hp_reg = reg_summary.sort_values(by=["_hp_pct", "_hp_cnt"], ascending=[False, False]).iloc[0]
        insights.append((
            "📍", "#f0eafd", "#8b5cf6",
            f"Highest High-Potential Concentration: {top_hp_reg['Region']}",
            f"{top_hp_reg['Region']} leads all regions in high-potential customer share at {top_hp_reg['_hp_pct']:.1f}% "
            f"({int(top_hp_reg['_hp_cnt']):,} of {int(top_hp_reg['Customer Count']):,} customers).",
        ))

    # Highest average predicted spending category & high-potential share
    if not cat_summary.empty and cat_summary["_avg_pred"].notna().any():
        top_cat = cat_summary.dropna(subset=["_avg_pred"]).iloc[0]
        insights.append((
            "🛍️", "#e0f2fe", "#0ea5e9",
            f"Top Category Potential: {top_cat['Product Category']}",
            f"Customers associated with {top_cat['Product Category']} show the highest average predicted annual spending at "
            f"{money(top_cat['_avg_pred'])} ({int(top_cat['Customer Count']):,} customers).",
        ))

        top_hp_cat = cat_summary.sort_values(by=["_hp_pct", "_hp_cnt"], ascending=[False, False]).iloc[0]
        insights.append((
            "🎯", "#fce7f3", "#f43f5e",
            f"Category with Highest High-Potential Share: {top_hp_cat['Product Category']}",
            f"{top_hp_cat['Product Category']} has the highest concentration of high-potential buyers at "
            f"{top_hp_cat['_hp_pct']:.1f}% ({int(top_hp_cat['_hp_cnt']):,} customers).",
        ))

    # Descriptive profile association for High vs Low Spending Potential
    hp_sub = filtered_df[filtered_df["SpendingPotentialGroup"] == "High Spending Potential"]
    lp_sub = filtered_df[filtered_df["SpendingPotentialGroup"] == "Low Spending Potential"]
    if (
        not hp_sub.empty
        and not lp_sub.empty
        and "AnnualIncome" in filtered_df.columns
        and "PurchaseFrequency" in filtered_df.columns
    ):
        hp_inc = pd.to_numeric(hp_sub["AnnualIncome"], errors="coerce").mean()
        lp_inc = pd.to_numeric(lp_sub["AnnualIncome"], errors="coerce").mean()
        hp_frq = pd.to_numeric(hp_sub["PurchaseFrequency"], errors="coerce").mean()
        lp_frq = pd.to_numeric(lp_sub["PurchaseFrequency"], errors="coerce").mean()
        if pd.notna(hp_inc) and pd.notna(lp_inc) and pd.notna(hp_frq) and pd.notna(lp_frq):
            insights.append((
                "🧬", "#eef2ff", "#4f63e8",
                "High-Potential Customer Profile Association",
                f"High Spending Potential customers average {money(hp_inc)} in annual income and {hp_frq:.1f} purchases/yr, "
                f"compared with {money(lp_inc)} and {lp_frq:.1f} purchases/yr in the Low Spending Potential tier.",
            ))

    if not insights:
        st.info("Insufficient data in the current filter selection to generate business insights.")
    else:
        for row_start in range(0, len(insights), 3):
            batch = insights[row_start : row_start + 3]
            cols = st.columns(len(batch))
            for idx, (icon, bg, accent, title, desc) in enumerate(batch):
                with cols[idx]:
                    st.markdown(
                        f"""
                        <div class="card" style="border-top:4px solid {accent};height:100%;">
                            <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                                <div style="width:36px;height:36px;border-radius:50%;background:{bg};
                                            display:flex;align-items:center;justify-content:center;font-size:1.1rem;flex-shrink:0;">{icon}</div>
                                <div style="font-size:0.9rem;font-weight:800;color:#111a3b;line-height:1.25;">{title}</div>
                            </div>
                            <div style="font-size:0.78rem;color:#475569;line-height:1.45;">{desc}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
@st.cache_data(show_spinner=False)
def _evaluate_reg_and_kmeans_on_default(data_path: str, mtime: float) -> dict:
    """
    Reproduces the exact held-out test evaluations from:
      - 3_Retail_Model_Reg.ipynb (test_size=0.2, random_state=42) + permutation importance
      - 5_Retail_Model_Kmeans.ipynb (train_test_split test_size=0.2, random_state=42, silhouette sample_size=10000)
    Uses only the saved regression and clustering models. Never retrains or loads classification models.
    """
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
    from sklearn.model_selection import train_test_split

    results = {"reg": None, "reg_imp": None, "km": None}
    if not os.path.exists(data_path):
        return results

    base_df = pd.read_csv(data_path)
    if "Recency" not in base_df.columns and "LastPurchaseDate" in base_df.columns:
        base_df["Recency"] = (
            pd.Timestamp("2025-12-31") - pd.to_datetime(base_df["LastPurchaseDate"], errors="coerce")
        ).dt.days

    # 1. Regression Evaluation & Held-Out Permutation Importance (3_Retail_Model_Reg.ipynb)
    reg_model, reg_err = load_spending_model()
    if reg_err is None and "AnnualPurchaseAmount" in base_df.columns:
        reg_feats = (
            list(reg_model.feature_names_in_)
            if hasattr(reg_model, "feature_names_in_")
            else list(SPENDING_FEATURES)
        )
        if all(f in base_df.columns for f in reg_feats):
            y_all = pd.to_numeric(base_df["AnnualPurchaseAmount"], errors="coerce")
            valid_mask = y_all.notna()
            X_reg = base_df.loc[valid_mask, reg_feats].apply(pd.to_numeric, errors="coerce")
            y_reg = y_all.loc[valid_mask]
            if len(y_reg) >= 10:
                _, X_test_r, _, y_test_r = train_test_split(
                    X_reg, y_reg, test_size=0.2, random_state=42
                )
                y_pred_r = reg_model.predict(X_test_r)
                results["reg"] = {
                    "r2": float(r2_score(y_test_r, y_pred_r)),
                    "rmse": float(np.sqrt(mean_squared_error(y_test_r, y_pred_r))),
                    "mae": float(mean_absolute_error(y_test_r, y_pred_r)),
                    "test_rows": int(len(y_test_r)),
                }
                sub_n = min(15_000, len(X_test_r))
                X_perm = X_test_r.sample(sub_n, random_state=42)
                y_perm = y_test_r.loc[X_perm.index]
                perm = permutation_importance(
                    reg_model,
                    X_perm,
                    y_perm,
                    n_repeats=5,
                    random_state=42,
                    scoring="r2",
                )
                results["reg_imp"] = pd.DataFrame({
                    "Feature": reg_feats,
                    "Importance": perm.importances_mean,
                    "Std": perm.importances_std,
                }).sort_values("Importance", ascending=True)

    # 2. K-Means Clustering Summary & Silhouette Score (5_Retail_Model_Kmeans.ipynb)
    km_bundle, km_err = load_kmeans_bundle()
    if km_err is None:
        km_feats = list(km_bundle["features"])
        if all(f in base_df.columns for f in km_feats):
            X_km = base_df[km_feats].apply(pd.to_numeric, errors="coerce")
            X_train_k, _ = train_test_split(X_km, test_size=0.2, random_state=42)
            km_pipe = km_bundle["pipeline"]
            c_names = km_bundle["cluster_names"]
            train_clusters = km_pipe.predict(X_train_k)
            X_scaled = km_pipe.named_steps["scaler"].transform(
                km_pipe.named_steps["imputer"].transform(X_train_k)
            )
            sil = float(
                silhouette_score(
                    X_scaled,
                    train_clusters,
                    sample_size=min(10_000, len(X_train_k)),
                    random_state=42,
                )
            )
            all_clusters = km_pipe.predict(X_km)
            seg_counts = pd.Series(all_clusters).map(c_names).value_counts().to_dict()
            results["km"] = {
                "n_clusters": int(len(c_names)),
                "cluster_names": [c_names[k] for k in sorted(c_names.keys())],
                "distribution": seg_counts,
                "silhouette": sil,
            }

    return results


def _detect_eda_columns(df: pd.DataFrame) -> dict:
    """Dynamically classifies columns into ID-like, date-like, numerical features, and categorical features."""
    id_cols, date_cols, num_cols, cat_cols = [], [], [], []
    for col in df.columns:
        low = str(col).lower().strip()
        if low in ("customerid", "customer_id", "id", "user_id", "userid") or low.endswith("_id") or low.endswith("id"):
            id_cols.append(col)
            continue
        if "date" in low or pd.api.types.is_datetime64_any_dtype(df[col]):
            date_cols.append(col)
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            num_cols.append(col)
        else:
            s_nonnull = df[col].dropna()
            if not s_nonnull.empty and pd.to_numeric(s_nonnull, errors="coerce").notna().mean() > 0.9:
                num_cols.append(col)
                continue
            cat_cols.append(col)
    return {"id": id_cols, "date": date_cols, "num": num_cols, "cat": cat_cols}


def _compute_data_quality_summary(df: pd.DataFrame, col_types: dict) -> tuple[pd.DataFrame, int, str, str]:
    """Builds a dynamic data quality summary table, duplicate count, and holistic quality status."""
    n_rows = max(len(df), 1)
    total_cells = max(df.shape[0] * df.shape[1], 1)
    total_missing = int(df.isna().sum().sum())
    miss_pct = (total_missing / total_cells) * 100.0

    issues = []
    null_series = df.isna().sum()
    for col, cnt in null_series[null_series > 0].sort_values(ascending=False).items():
        issues.append({
            "Issue": f"Missing {col}",
            "Count": int(cnt),
            "Percentage": f"{(cnt / n_rows) * 100:.2f}%",
        })

    for c_col in col_types["cat"]:
        s_low = df[c_col].dropna().astype(str).str.strip().str.lower()
        unk_cnt = int(s_low.isin(["unknown", "other", "na", "n/a", "none", ""]).sum())
        if unk_cnt > 0:
            issues.append({
                "Issue": f"Unknown / Other {c_col}",
                "Count": unk_cnt,
                "Percentage": f"{(unk_cnt / n_rows) * 100:.2f}%",
            })

    for non_neg in ["Age", "AnnualIncome", "PurchaseFrequency", "AnnualPurchaseAmount", "CustomerTenure", "ReturnRate"]:
        if non_neg in df.columns:
            s_num = pd.to_numeric(df[non_neg], errors="coerce")
            neg_cnt = int((s_num < 0).sum())
            if neg_cnt > 0:
                issues.append({
                    "Issue": f"Negative {non_neg}",
                    "Count": neg_cnt,
                    "Percentage": f"{(neg_cnt / n_rows) * 100:.2f}%",
                })

    dup_rows = int(df.duplicated().sum())
    issues.append({
        "Issue": "Duplicate Records",
        "Count": dup_rows,
        "Percentage": f"{(dup_rows / n_rows) * 100:.2f}%",
    })
    if col_types["id"]:
        primary_id = col_types["id"][0]
        dup_ids = int(df[primary_id].dropna().duplicated().sum())
        issues.append({
            "Issue": f"Duplicate {primary_id}s",
            "Count": dup_ids,
            "Percentage": f"{(dup_ids / n_rows) * 100:.2f}%",
        })

    unk_total = sum(
        r["Count"] for r in issues if r["Issue"].startswith("Unknown") or r["Issue"].startswith("Negative")
    )
    unk_pct = (unk_total / n_rows) * 100.0
    dup_pct = (dup_rows / n_rows) * 100.0

    if miss_pct < 1.5 and dup_pct == 0 and unk_pct < 2.0:
        status = "Good"
        reason = f"{miss_pct:.2f}% missing, {dup_rows:,} duplicates"
    elif miss_pct < 5.0 and dup_pct < 1.0 and unk_pct < 10.0:
        status = "Fair"
        reason = f"{miss_pct:.2f}% missing, {dup_rows:,} dup rows, {unk_total:,} unknown/invalid"
    else:
        status = "Needs Attention"
        reason = f"{miss_pct:.2f}% missing, {dup_rows:,} dup rows, {unk_total:,} unknown/invalid"

    return pd.DataFrame(issues), dup_rows, status, reason


def render_data_analysis():
    """Renders the 6-tab Exploratory Data Analysis (EDA) page for RetailPulse."""
    # Page Title & Description
    st.markdown(
        '<div class="welcome">Data Analysis <span style="color:#4f63e8">(EDA)</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="tagline">Explore customer data, discover patterns, understand relationships, '
        'and assess data quality.</div>',
        unsafe_allow_html=True,
    )

    raw, source_name = get_active_raw()
    if raw is None or raw.empty:
        st.markdown(
            """<div class="vacant"><div style="font-size:2.5rem">📂</div>
            <h3>No dataset available</h3>
            <p>Ensure <b>Data/Main_Clean.csv</b> exists or upload a CSV/Excel file in the left sidebar.</p></div>""",
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        f'<div style="color:#334155;font-size:0.84rem;font-weight:600;margin:-4px 0 10px 0;">'
        f'📁 Active Dataset: <span style="color:#111a3b;">{source_name}</span> ({len(raw):,} total records)</div>',
        unsafe_allow_html=True,
    )

    # Six Horizontal Tabs
    tabs = st.tabs([
        "Overview",
        "Correlation & Relationships",
        "Distributions",
        "Box Plots & Outliers",
        "Missing Values",
        "Scatter Plots",
    ])

    # Global Filters (Region, Gender, ProductCategory + Reset Filters)
    def _reset_eda_filters():
        st.session_state["eda_reg"] = []
        st.session_state["eda_gen"] = []
        st.session_state["eda_cat"] = []

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.2, 0.65])
        filtered_df = raw.copy()

        with f1:
            if "Region" in filtered_df.columns:
                reg_vals = filtered_df["Region"].fillna("Unknown").astype(str)
                reg_opts = sorted(reg_vals.unique().tolist())
                sel_reg = st.multiselect("Region", options=reg_opts, default=[], placeholder="All Regions", key="eda_reg")
                if sel_reg:
                    filtered_df = filtered_df[reg_vals.isin(sel_reg)]
            else:
                st.selectbox("Region", options=["All"], disabled=True, key="eda_reg_na")

        with f2:
            if "Gender" in filtered_df.columns:
                gen_vals = filtered_df["Gender"].fillna("Unknown").astype(str)
                gen_opts = sorted(gen_vals.unique().tolist())
                sel_gen = st.multiselect("Gender", options=gen_opts, default=[], placeholder="All Genders", key="eda_gen")
                if sel_gen:
                    filtered_df = filtered_df[gen_vals.isin(sel_gen)]
            else:
                st.selectbox("Gender", options=["All"], disabled=True, key="eda_gen_na")

        with f3:
            if "ProductCategory" in filtered_df.columns:
                cat_vals = filtered_df["ProductCategory"].fillna("Unknown").astype(str)
                cat_opts = sorted(cat_vals.unique().tolist())
                sel_cat = st.multiselect("ProductCategory", options=cat_opts, default=[], placeholder="All Categories", key="eda_cat")
                if sel_cat:
                    filtered_df = filtered_df[cat_vals.isin(sel_cat)]
            else:
                st.selectbox("ProductCategory", options=["All"], disabled=True, key="eda_cat_na")

        with f4:
            st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
            st.button("🔄 Reset Filters", on_click=_reset_eda_filters, use_container_width=True)

    # Apply Top Search Filter if typed
    q = st.session_state.get("search", "").strip().lower()
    if q:
        search_cols = [c for c in ["CustomerID", "Region", "Gender", "ProductCategory", "CustomerSegment"] if c in filtered_df.columns]
        if search_cols:
            filtered_df = filtered_df[
                filtered_df[search_cols].astype(str).apply(lambda s: s.str.lower().str.contains(q)).any(axis=1)
            ]

    if filtered_df.empty:
        st.warning("⚠️ No records match the active filter combination. Click **Reset Filters** to restore all records.")
        return

    col_types = _detect_eda_columns(filtered_df)
    num_features = col_types["num"]
    cat_features = col_types["cat"]
    analytical_features = [c for c in filtered_df.columns if c not in col_types["id"]]

    num_df = pd.DataFrame(index=filtered_df.index)
    for c in num_features:
        num_df[c] = pd.to_numeric(filtered_df[c], errors="coerce")

    dq_table, dup_count, dq_status, dq_reason = _compute_data_quality_summary(filtered_df, col_types)

    # Four Dynamic KPI Cards
    total_rows = int(len(filtered_df))
    pct_of_raw = (total_rows / max(len(raw), 1)) * 100.0
    total_cells = max(filtered_df.shape[0] * filtered_df.shape[1], 1)
    missing_cells = int(filtered_df.isna().sum().sum())
    missing_pct = (missing_cells / total_cells) * 100.0

    st.write("")
    k_cols = st.columns(4)
    kpi(k_cols[0], "👥", "Total Customers", f"{total_rows:,}", f"{pct_of_raw:.1f}% of active dataset", "#e8f1fd")
    kpi(k_cols[1], "🧩", "Total Features", f"{len(analytical_features)}", f"Excludes {len(col_types['id'])} ID column(s)", "#e3f6ec")
    kpi(k_cols[2], "🔍", "Missing Values", f"{missing_cells:,}", f"({missing_pct:.2f}% of total cells)", "#f0eafd")
    kpi(k_cols[3], "✅" if dq_status == "Good" else "⚠️", "Data Quality", dq_status, dq_reason, "#fdf3df")
    st.write("")

    corr_pearson = num_df.corr(method="pearson") if len(num_features) >= 2 else pd.DataFrame()
    is_default_ds = (source_name == DEFAULT_DATA_PATH and os.path.exists(DEFAULT_DATA_PATH))
    model_eval = (
        _evaluate_reg_and_kmeans_on_default(DEFAULT_DATA_PATH, os.path.getmtime(DEFAULT_DATA_PATH))
        if is_default_ds
        else {"reg": None, "reg_imp": None, "km": None}
    )

    # =========================================================================
    # TAB 1: OVERVIEW
    # =========================================================================
    with tabs[0]:
        # Row 1: Region Distribution | Gender Distribution | ProductCategory Donut
        ov_r1 = st.columns([1, 1, 1.05])

        with ov_r1[0]:
            with st.container(border=True):
                st.markdown('<div class="ct">🌍 Customer Distribution by Region</div>', unsafe_allow_html=True)
                if "Region" in filtered_df.columns:
                    reg_vc = filtered_df["Region"].fillna("Unknown").astype(str).value_counts()
                    fig_reg_d = go.Figure(
                        go.Bar(
                            x=reg_vc.index.tolist(),
                            y=reg_vc.values.tolist(),
                            marker_color=PALETTE[: len(reg_vc)],
                            text=[f"{v:,}" for v in reg_vc.values],
                            textposition="outside",
                            cliponaxis=False,
                            textfont=dict(size=10, color="#172033"),
                            hovertemplate="<b>%{x}</b><br>Customers: %{y:,}<extra></extra>",
                        )
                    )
                    fig_reg_d = style_chart(fig_reg_d, h=270)
                    fig_reg_d.update_layout(showlegend=False, margin=dict(l=8, r=8, t=18, b=20))
                    fig_reg_d.update_yaxes(range=[0, reg_vc.max() * 1.25], gridcolor="#e2e8f0", tickformat="~s")
                    st.plotly_chart(fig_reg_d, use_container_width=True)
                else:
                    st.info("`Region` column not present in active dataset.")

        with ov_r1[1]:
            with st.container(border=True):
                st.markdown('<div class="ct">🧑 Customer Distribution by Gender</div>', unsafe_allow_html=True)
                if "Gender" in filtered_df.columns:
                    gen_vc = filtered_df["Gender"].fillna("Unknown").astype(str).value_counts()
                    fig_gen_d = go.Figure(
                        go.Bar(
                            x=gen_vc.index.tolist(),
                            y=gen_vc.values.tolist(),
                            marker_color=["#3b82f6", "#22c277", "#fb923c", "#8b5cf6"][: len(gen_vc)],
                            text=[f"{v:,} ({v/total_rows:.1%})" for v in gen_vc.values],
                            textposition="outside",
                            cliponaxis=False,
                            textfont=dict(size=10, color="#172033"),
                            hovertemplate="<b>%{x}</b><br>Customers: %{y:,}<extra></extra>",
                        )
                    )
                    fig_gen_d = style_chart(fig_gen_d, h=270)
                    fig_gen_d.update_layout(showlegend=False, margin=dict(l=8, r=8, t=18, b=20))
                    fig_gen_d.update_yaxes(range=[0, gen_vc.max() * 1.25], gridcolor="#e2e8f0", tickformat="~s")
                    st.plotly_chart(fig_gen_d, use_container_width=True)
                else:
                    st.info("`Gender` column not present in active dataset.")

        with ov_r1[2]:
            with st.container(border=True):
                st.markdown('<div class="ct">🍩 ProductCategory Distribution</div>', unsafe_allow_html=True)
                if "ProductCategory" in filtered_df.columns:
                    cat_vc = filtered_df["ProductCategory"].fillna("Unknown").astype(str).value_counts()
                    if len(cat_vc) > 6:
                        cat_vc = pd.concat([cat_vc.head(5), pd.Series({"Others": cat_vc.iloc[5:].sum()})])
                    fig_cat_d = go.Figure(
                        go.Pie(
                            labels=cat_vc.index.tolist(),
                            values=cat_vc.values.tolist(),
                            hole=0.56,
                            sort=False,
                            marker=dict(colors=PALETTE[: len(cat_vc)], line=dict(color="#ffffff", width=2)),
                            textinfo="percent",
                            textposition="inside",
                            textfont=dict(size=11, color="#ffffff"),
                            hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Share: %{percent}<extra></extra>",
                        )
                    )
                    fig_cat_d.add_annotation(
                        text=f"<b>{total_rows:,}</b><br>Customers",
                        showarrow=False,
                        font=dict(size=12, color="#172033"),
                    )
                    fig_cat_d = style_chart(fig_cat_d, h=270)
                    fig_cat_d.update_layout(
                        margin=dict(l=8, r=8, t=10, b=46),
                        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.06, font=dict(size=10, color="#172033")),
                    )
                    st.plotly_chart(fig_cat_d, use_container_width=True)
                else:
                    st.info("`ProductCategory` column not present in active dataset.")

        st.write("")

        # Row 2: AnnualPurchaseAmount | AnnualIncome | PurchaseFrequency Distributions
        ov_r2 = st.columns(3)
        key_num_specs = [
            ("AnnualPurchaseAmount", f"💰 AnnualPurchaseAmount Distribution ({CURRENCY})", "#3b82f6"),
            ("AnnualIncome", f"💼 AnnualIncome Distribution ({CURRENCY})", "#22c277"),
            ("PurchaseFrequency", "🛒 PurchaseFrequency Distribution", "#8b5cf6"),
        ]
        for idx, (col_n, title_txt, bar_col) in enumerate(key_num_specs):
            with ov_r2[idx]:
                with st.container(border=True):
                    st.markdown(f'<div class="ct">{title_txt}</div>', unsafe_allow_html=True)
                    if col_n in num_df.columns and num_df[col_n].notna().any():
                        s_v = num_df[col_n].dropna()
                        fig_h = go.Figure(
                            go.Histogram(
                                x=s_v,
                                nbinsx=26,
                                marker_color=bar_col,
                                hovertemplate=f"<b>{col_n}</b>: %{{x}}<br>Count: %{{y:,}}<extra></extra>",
                            )
                        )
                        fig_h.add_vline(
                            x=float(s_v.mean()),
                            line_dash="dash",
                            line_color="#fb923c",
                            annotation_text=f"Mean: {s_v.mean():,.1f}",
                            annotation_position="top right",
                            annotation_font=dict(size=10, color="#172033"),
                        )
                        fig_h = style_chart(fig_h, h=245)
                        fig_h.update_layout(margin=dict(l=8, r=8, t=18, b=18), showlegend=False)
                        fig_h.update_yaxes(gridcolor="#e2e8f0", tickformat="~s", title_text="Customers")
                        st.plotly_chart(fig_h, use_container_width=True)
                    else:
                        st.info(f"`{col_n}` column not available.")

        st.write("")

        # Row 3: Correlation Heatmap | Missing-Value & Duplicate Summary | Dynamic Data-Quality Insights
        ov_r3 = st.columns([1.15, 1.0, 0.95])

        with ov_r3[0]:
            st.markdown('<div class="card"><h4>🔗 Correlation Heatmap (Numerical Features)</h4>', unsafe_allow_html=True)
            if corr_pearson.empty:
                st.info("At least two numerical features are required.")
            else:
                hm_cols = corr_pearson.columns[:8].tolist()
                hm_mat = corr_pearson.loc[hm_cols, hm_cols].round(2)
                fig_hm = go.Figure(
                    go.Heatmap(
                        z=hm_mat.values,
                        x=hm_cols,
                        y=hm_cols,
                        zmin=-1.0,
                        zmax=1.0,
                        colorscale="RdBu_r",
                        text=hm_mat.values,
                        texttemplate="%{text:.2f}",
                        textfont=dict(size=9),
                        hovertemplate="<b>%{y}</b> vs <b>%{x}</b><br>r = %{z:.3f}<extra></extra>",
                    )
                )
                fig_hm = style_chart(fig_hm, h=300)
                fig_hm.update_layout(margin=dict(l=8, r=8, t=12, b=12))
                fig_hm.update_yaxes(autorange="reversed", tickfont=dict(size=10, color="#172033"))
                fig_hm.update_xaxes(tickangle=-35, tickfont=dict(size=10, color="#172033"))
                st.plotly_chart(fig_hm, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with ov_r3[1]:
            st.markdown('<div class="card"><h4>🛡️ Missing-Value &amp; Duplicate Summary</h4>', unsafe_allow_html=True)
            st.markdown(
                f"<div style='font-size:0.78rem;color:#334155;margin-bottom:6px;'>"
                f"Duplicate Records: <b>{dup_count:,}</b> ({(dup_count/total_rows)*100:.2f}%) &nbsp;|&nbsp; "
                f"Missing Cells: <b>{missing_cells:,}</b> ({missing_pct:.2f}%)</div>",
                unsafe_allow_html=True,
            )
            st.dataframe(dq_table, hide_index=True, use_container_width=True, height=250)
            st.markdown("</div>", unsafe_allow_html=True)

        with ov_r3[2]:
            st.markdown('<div class="card"><h4>💡 Dynamic Data-Quality &amp; EDA Insights</h4>', unsafe_allow_html=True)
            insights_list = []
            if not corr_pearson.empty:
                c_pairs = corr_pearson.where(np.triu(np.ones(corr_pearson.shape), k=1).astype(bool)).stack()
                if not c_pairs.empty:
                    p_max = c_pairs.idxmax()
                    insights_list.append(
                        f"Strongest positive correlation: <b>{p_max[0]}</b> &amp; <b>{p_max[1]}</b> (r = <b>{c_pairs.max():.2f}</b>)."
                    )
                    p_min = c_pairs.idxmin()
                    if float(c_pairs.min()) < 0:
                        insights_list.append(
                            f"Strongest negative correlation: <b>{p_min[0]}</b> &amp; <b>{p_min[1]}</b> (r = <b>{c_pairs.min():.2f}</b>)."
                        )
            null_cols = filtered_df.isna().sum()
            null_cols = null_cols[null_cols > 0].sort_values(ascending=False)
            if not null_cols.empty:
                insights_list.append(
                    f"Highest missingness: <b>{null_cols.index[0]}</b> has <b>{int(null_cols.iloc[0]):,}</b> missing values ({null_cols.iloc[0]/total_rows:.2%})."
                )
            else:
                insights_list.append("All columns have <b>0 missing values</b> in the current selection.")

            insights_list.append(
                f"Duplicate check: <b>{dup_count:,}</b> exact duplicate row(s) detected ({dq_status} overall quality)."
            )

            for item in insights_list[:5]:
                st.markdown(f"<div style='font-size:0.78rem;color:#334155;margin-bottom:8px;'>• {item}</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.write("")

        # Row 4: Genuine Regression & Clustering Model Evaluation (NO classification)
        st.markdown('<div class="sec" style="margin-bottom:8px;">Saved ML Model Evaluation (Regression &amp; Clustering)</div>', unsafe_allow_html=True)
        m_c1, m_c2, m_c3 = st.columns([1.0, 1.15, 1.0])

        with m_c1:
            st.markdown('<div class="card"><h4>📈 Regression Model Evaluation</h4>', unsafe_allow_html=True)
            if model_eval["reg"] is not None:
                rm = model_eval["reg"]
                st.markdown(
                    f"""
                    <div style="font-size:0.76rem;color:#475569;margin-bottom:8px;">
                        Pipeline: <b>HistGradientBoostingRegressor</b><br>
                        Held-out test split: <b>{rm['test_rows']:,}</b> rows (20%, random_state=42)
                    </div>
                    <div style="display:grid;grid-template-columns:1fr;gap:8px;">
                        <div style="background:#f8f9fc;border-left:4px solid #3b82f6;border-radius:8px;padding:8px 12px;">
                            <div style="font-size:0.7rem;color:#64748b;font-weight:700;">R² SCORE</div>
                            <div style="font-size:1.25rem;font-weight:800;color:#111a3b;">{rm['r2']:.4f}</div>
                        </div>
                        <div style="background:#f8f9fc;border-left:4px solid #8b5cf6;border-radius:8px;padding:8px 12px;">
                            <div style="font-size:0.7rem;color:#64748b;font-weight:700;">RMSE (ROOT MEAN SQUARED ERROR)</div>
                            <div style="font-size:1.25rem;font-weight:800;color:#111a3b;">{money(rm['rmse'])}</div>
                        </div>
                        <div style="background:#f8f9fc;border-left:4px solid #22c277;border-radius:8px;padding:8px 12px;">
                            <div style="font-size:0.7rem;color:#64748b;font-weight:700;">MAE (MEAN ABSOLUTE ERROR)</div>
                            <div style="font-size:1.25rem;font-weight:800;color:#111a3b;">{money(rm['mae'])}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.info("Held-out regression metrics are displayed when evaluating `Data/Main_Clean.csv` with `Models/annual_spending_model.joblib`.")
            st.markdown("</div>", unsafe_allow_html=True)

        with m_c2:
            st.markdown('<div class="card"><h4>📌 Regression Feature Importance (Permutation)</h4>', unsafe_allow_html=True)
            if model_eval["reg_imp"] is not None:
                imp_df = model_eval["reg_imp"]
                fig_imp = go.Figure(
                    go.Bar(
                        x=imp_df["Importance"],
                        y=imp_df["Feature"],
                        orientation="h",
                        marker_color=PALETTE[: len(imp_df)],
                        text=[f"{v:.4f}" for v in imp_df["Importance"]],
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=10, color="#172033"),
                        hovertemplate="<b>%{y}</b><br>Mean R² Importance: %{x:.4f}<extra></extra>",
                    )
                )
                max_imp = float(imp_df["Importance"].max()) if imp_df["Importance"].max() > 0 else 0.5
                fig_imp = style_chart(fig_imp, h=250)
                fig_imp.update_layout(margin=dict(l=8, r=32, t=10, b=16), showlegend=False)
                fig_imp.update_xaxes(range=[0, max_imp * 1.3], title_text="Permutation Importance (Δ R²)")
                st.plotly_chart(fig_imp, use_container_width=True)
                st.markdown(
                    '<div style="color:#475569;font-size:0.76rem;margin-top:4px;">'
                    'Computed via permutation importance on held-out test data (predictive contribution, not causation).</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("Permutation importance requires `Data/Main_Clean.csv` and `Models/annual_spending_model.joblib`.")
            st.markdown("</div>", unsafe_allow_html=True)

        with m_c3:
            st.markdown('<div class="card"><h4>🧩 Clustering Model Summary (K-Means)</h4>', unsafe_allow_html=True)
            if model_eval["km"] is not None:
                km = model_eval["km"]
                dist_df = pd.DataFrame({
                    "Segment": list(km["distribution"].keys()),
                    "Customers": [f"{int(v):,}" for v in km["distribution"].values()],
                    "Share": [f"{(v / max(sum(km['distribution'].values()), 1)) * 100:.1f}%" for v in km["distribution"].values()],
                })
                st.markdown(
                    f"""
                    <div style="font-size:0.78rem;color:#334155;margin-bottom:8px;">
                        Number of Clusters: <b>{km['n_clusters']}</b><br>
                        Cluster Names: <b>{', '.join(km['cluster_names'])}</b><br>
                        Silhouette Score (5_Retail_Model_Kmeans): <b>{km['silhouette']:.4f}</b>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.dataframe(dist_df, hide_index=True, use_container_width=True)
            else:
                st.info("Clustering summary is displayed when evaluating `Data/Main_Clean.csv` with `Models/kmeans_model.pkl`.")
            st.markdown("</div>", unsafe_allow_html=True)

    # =========================================================================
    # TAB 2: CORRELATION & RELATIONSHIPS
    # =========================================================================
    with tabs[1]:
        st.markdown('<div class="sec" style="margin-bottom:6px;">Correlation &amp; Relationships</div>', unsafe_allow_html=True)
        if len(num_features) < 2:
            st.info("At least two numerical features (excluding ID columns) are required for correlation analysis.")
        else:
            cr_c1, cr_c2 = st.columns([1, 2.5])
            corr_method = cr_c1.radio(
                "Correlation Method",
                ["pearson", "spearman"],
                horizontal=True,
                format_func=str.title,
                key="eda_corr_method",
            )
            sel_corr_cols = cr_c2.multiselect(
                "Select Numerical Features (ID columns excluded)",
                options=num_features,
                default=num_features,
                key="eda_corr_cols",
            )

            if len(sel_corr_cols) < 2:
                st.warning("Select at least two numerical features to display the correlation matrix.")
            else:
                corr_mat = num_df[sel_corr_cols].corr(method=corr_method)
                c_left, c_right = st.columns([1.35, 1])

                with c_left:
                    st.markdown(f'<div class="card"><h4>{corr_method.title()} Correlation Heatmap</h4>', unsafe_allow_html=True)
                    fig_full_hm = go.Figure(
                        go.Heatmap(
                            z=corr_mat.round(3).values,
                            x=sel_corr_cols,
                            y=sel_corr_cols,
                            zmin=-1.0,
                            zmax=1.0,
                            colorscale="RdBu_r",
                            text=corr_mat.round(2).values,
                            texttemplate="%{text:.2f}",
                            textfont=dict(size=11),
                        )
                    )
                    fig_full_hm = style_chart(fig_full_hm, h=420)
                    fig_full_hm.update_yaxes(autorange="reversed")
                    fig_full_hm.update_xaxes(tickangle=-30)
                    st.plotly_chart(fig_full_hm, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)

                with c_right:
                    pairs = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool)).stack().reset_index()
                    pairs.columns = ["Feature 1", "Feature 2", "Correlation"]
                    pairs["AbsCorr"] = pairs["Correlation"].abs()
                    pairs = pairs.sort_values("AbsCorr", ascending=False)

                    def _strength_lbl(r_v: float) -> str:
                        a = abs(r_v)
                        if a >= 0.7:
                            return "Strong"
                        if a >= 0.4:
                            return "Moderate"
                        if a >= 0.2:
                            return "Weak"
                        return "Negligible"

                    pairs["Strength"] = pairs["Correlation"].map(_strength_lbl)

                    high_mc = pairs[pairs["AbsCorr"] >= 0.75]
                    if not high_mc.empty:
                        mc_list = ", ".join(
                            [f"{r['Feature 1']} & {r['Feature 2']} ({r['Correlation']:+.2f})" for _, r in high_mc.iterrows()]
                        )
                        st.warning(f"⚠️ **Multicollinearity Warning (|r| ≥ 0.75):** {mc_list}")
                    else:
                        st.success("✅ No severe multicollinearity detected among selected features (all |r| < 0.75).")

                    pos_pairs = pairs[pairs["Correlation"] > 0].sort_values("Correlation", ascending=False)
                    neg_pairs = pairs[pairs["Correlation"] < 0].sort_values("Correlation", ascending=True)
                    if not pos_pairs.empty:
                        top_p = pos_pairs.iloc[0]
                        st.markdown(
                            f"<div style='font-size:0.8rem;color:#334155;margin-bottom:4px;'>"
                            f"📈 <b>Strongest Positive:</b> {top_p['Feature 1']} &amp; {top_p['Feature 2']} "
                            f"(<b>{top_p['Correlation']:+.3f}</b>)</div>",
                            unsafe_allow_html=True,
                        )
                    if not neg_pairs.empty:
                        top_n = neg_pairs.iloc[0]
                        st.markdown(
                            f"<div style='font-size:0.8rem;color:#334155;margin-bottom:8px;'>"
                            f"📉 <b>Strongest Negative:</b> {top_n['Feature 1']} &amp; {top_n['Feature 2']} "
                            f"(<b>{top_n['Correlation']:+.3f}</b>)</div>",
                            unsafe_allow_html=True,
                        )

                    with st.container(border=True):
                        st.markdown('<div class="ct">📋 All Pairwise Feature Relationships</div>', unsafe_allow_html=True)
                        disp_pairs = pairs[["Feature 1", "Feature 2", "Correlation", "Strength"]].copy()
                        disp_pairs["Correlation"] = disp_pairs["Correlation"].map(lambda v: f"{v:+.4f}")
                        st.dataframe(disp_pairs, hide_index=True, use_container_width=True, height=275)
                    st.caption("ℹ️ Correlation quantifies linear/monotonic association and does not imply causation.")

    # =========================================================================
    # TAB 3: DISTRIBUTIONS
    # =========================================================================
    with tabs[2]:
        st.markdown('<div class="sec" style="margin-bottom:6px;">Numerical Feature Distributions</div>', unsafe_allow_html=True)
        if num_features:
            nd_c1, nd_c2 = st.columns([2, 1])
            sel_dist_feat = nd_c1.selectbox("Select Numerical Feature", options=num_features, key="eda_dist_feat")
            show_kde = nd_c2.checkbox("Overlay KDE Curve", value=True, key="eda_dist_kde")

            s_d = num_df[sel_dist_feat].dropna()
            if s_d.empty:
                st.warning(f"No valid numeric observations for `{sel_dist_feat}`.")
            else:
                d_left, d_right = st.columns([1.45, 1])
                with d_left:
                    st.markdown(f'<div class="card"><h4>Distribution of {sel_dist_feat}</h4>', unsafe_allow_html=True)
                    fig_d = go.Figure()
                    fig_d.add_trace(
                        go.Histogram(
                            x=s_d,
                            nbinsx=35,
                            histnorm="probability density" if show_kde else None,
                            name="Histogram",
                            marker_color="#3b82f6",
                            opacity=0.75,
                        )
                    )
                    if show_kde and len(s_d) >= 5 and float(s_d.std()) > 1e-9:
                        from scipy.stats import gaussian_kde
                        kde_sample = s_d.sample(min(20_000, len(s_d)), random_state=42) if len(s_d) > 20_000 else s_d
                        kde = gaussian_kde(kde_sample)
                        x_grid = np.linspace(float(s_d.min()), float(s_d.max()), 150)
                        fig_d.add_trace(
                            go.Scatter(
                                x=x_grid,
                                y=kde(x_grid),
                                mode="lines",
                                name="KDE Curve",
                                line=dict(color="#f43f5e", width=2.5),
                            )
                        )
                    fig_d.add_vline(x=float(s_d.mean()), line_dash="dash", line_color="#22c277", annotation_text="Mean")
                    fig_d.add_vline(x=float(s_d.median()), line_dash="dot", line_color="#fb923c", annotation_text="Median")
                    fig_d = style_chart(fig_d, h=340)
                    fig_d.update_xaxes(title_text=sel_dist_feat)
                    fig_d.update_yaxes(title_text="Density" if show_kde else "Count", gridcolor="#e2e8f0")
                    st.plotly_chart(fig_d, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)

                with d_right:
                    with st.container(border=True):
                        st.markdown(f'<div class="ct">📐 Summary Statistics ({sel_dist_feat})</div>', unsafe_allow_html=True)
                        skew_val = float(s_d.skew())
                        skew_desc = "Right-skewed" if skew_val > 0.5 else ("Left-skewed" if skew_val < -0.5 else "Approximately symmetric")
                        stats_tbl = pd.DataFrame({
                            "Statistic": ["Valid Count", "Mean", "Median", "Std. Deviation", "Minimum", "Maximum", "Skewness"],
                            "Value": [
                                f"{len(s_d):,}",
                                f"{s_d.mean():,.4f}",
                                f"{s_d.median():,.4f}",
                                f"{s_d.std():,.4f}",
                                f"{s_d.min():,.4f}",
                                f"{s_d.max():,.4f}",
                                f"{skew_val:,.4f} ({skew_desc})",
                            ],
                        })
                        st.dataframe(stats_tbl, hide_index=True, use_container_width=True)

        st.write("")
        st.markdown('<div class="sec" style="margin-bottom:6px;">Categorical Feature Distributions</div>', unsafe_allow_html=True)
        if not cat_features:
            st.info("No categorical columns available.")
        else:
            sel_cat_feat = st.selectbox("Select Categorical Feature", options=cat_features, key="eda_cat_dist_feat")
            vc = filtered_df[sel_cat_feat].fillna("Unknown").astype(str).value_counts()
            pct_v = (vc / total_rows) * 100.0

            c_left, c_right = st.columns([1.45, 1])
            with c_left:
                st.markdown(f'<div class="card"><h4>{sel_cat_feat} Counts &amp; Percentages</h4>', unsafe_allow_html=True)
                fig_cb = go.Figure(
                    go.Bar(
                        x=vc.index.tolist(),
                        y=vc.values.tolist(),
                        marker_color=PALETTE[: len(vc)],
                        text=[f"{v:,} ({p:.1f}%)" for v, p in zip(vc.values, pct_v.values)],
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=10, color="#172033"),
                    )
                )
                fig_cb = style_chart(fig_cb, h=310)
                fig_cb.update_layout(showlegend=False, margin=dict(l=8, r=8, t=20, b=24))
                fig_cb.update_yaxes(range=[0, vc.max() * 1.28], gridcolor="#e2e8f0", tickformat="~s", title_text="Customers")
                fig_cb.update_xaxes(title_text=sel_cat_feat, tickangle=-20 if len(vc) > 4 else 0)
                st.plotly_chart(fig_cb, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with c_right:
                with st.container(border=True):
                    st.markdown(f'<div class="ct">📋 {sel_cat_feat} Breakdown Table</div>', unsafe_allow_html=True)
                    cat_tbl = pd.DataFrame({
                        sel_cat_feat: vc.index.tolist(),
                        "Count": [f"{int(v):,}" for v in vc.values],
                        "Percentage": [f"{p:.2f}%" for p in pct_v.values],
                    })
                    st.dataframe(cat_tbl, hide_index=True, use_container_width=True)

    # =========================================================================
    # TAB 4: BOX PLOTS & OUTLIERS
    # =========================================================================
    with tabs[3]:
        st.markdown('<div class="sec" style="margin-bottom:4px;">Box Plots &amp; IQR Outlier Detection</div>', unsafe_allow_html=True)
        st.markdown(
            '<div style="color:#475569;font-size:0.82rem;margin-bottom:10px;">'
            'ℹ️ Outliers are flagged using the <b>1.5 × IQR rule</b> (values &lt; <code>Q1 − 1.5×IQR</code> or &gt; '
            '<code>Q3 + 1.5×IQR</code>). Outliers are only reported and are never deleted or modified.</div>',
            unsafe_allow_html=True,
        )
        if not num_features:
            st.info("No numerical columns available for outlier analysis.")
        else:
            sel_out_feat = st.selectbox("Select Numerical Feature", options=num_features, key="eda_out_feat")
            s_out = num_df[sel_out_feat].dropna()
            if s_out.empty:
                st.warning(f"No valid values for `{sel_out_feat}`.")
            else:
                q1, q3 = np.percentile(s_out, [25, 75])
                iqr = float(q3 - q1)
                low_bound = float(q1 - 1.5 * iqr)
                high_bound = float(q3 + 1.5 * iqr)
                out_mask = (s_out < low_bound) | (s_out > high_bound)
                out_cnt = int(out_mask.sum())
                out_pct = (out_cnt / len(s_out)) * 100.0

                o_left, o_right = st.columns([1.3, 1])
                with o_left:
                    st.markdown(f'<div class="card"><h4>Box Plot of {sel_out_feat}</h4>', unsafe_allow_html=True)
                    s_plot = s_out.sample(min(10_000, len(s_out)), random_state=42) if len(s_out) > 10_000 else s_out
                    fig_ob = go.Figure(
                        go.Box(
                            y=s_plot,
                            name=sel_out_feat,
                            marker_color="#4f63e8",
                            boxmean="sd",
                            boxpoints="outliers",
                        )
                    )
                    fig_ob = style_chart(fig_ob, h=330)
                    fig_ob.update_yaxes(title_text=sel_out_feat, gridcolor="#e2e8f0")
                    st.plotly_chart(fig_ob, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)

                with o_right:
                    with st.container(border=True):
                        st.markdown('<div class="ct">📏 IQR Boundaries &amp; Outlier Count</div>', unsafe_allow_html=True)
                        out_tbl = pd.DataFrame({
                            "Metric": [
                                "Valid Observations",
                                "25th Percentile (Q1)",
                                "Median (Q2)",
                                "75th Percentile (Q3)",
                                "Interquartile Range (IQR)",
                                "Lower IQR Boundary (Q1 − 1.5×IQR)",
                                "Upper IQR Boundary (Q3 + 1.5×IQR)",
                                "Outlier Count",
                                "Outlier Percentage",
                            ],
                            "Value": [
                                f"{len(s_out):,}",
                                f"{q1:,.4f}",
                                f"{s_out.median():,.4f}",
                                f"{q3:,.4f}",
                                f"{iqr:,.4f}",
                                f"{low_bound:,.4f}",
                                f"{high_bound:,.4f}",
                                f"{out_cnt:,}",
                                f"{out_pct:.2f}%",
                            ],
                        })
                        st.dataframe(out_tbl, hide_index=True, use_container_width=True)

    # =========================================================================
    # TAB 5: MISSING VALUES
    # =========================================================================
    with tabs[4]:
        st.markdown('<div class="sec" style="margin-bottom:4px;">Missing Values Analysis</div>', unsafe_allow_html=True)
        st.markdown(
            '<div style="color:#475569;font-size:0.82rem;margin-bottom:10px;">'
            'ℹ️ Reports missing values directly from the active dataset without deleting rows or imputing values.</div>',
            unsafe_allow_html=True,
        )

        feat_miss_cnt = filtered_df.isna().sum()
        feat_miss_pct = (feat_miss_cnt / total_rows) * 100.0
        miss_summary_df = (
            pd.DataFrame({
                "Column": feat_miss_cnt.index,
                "Data Type": [str(filtered_df[c].dtype) for c in feat_miss_cnt.index],
                "Missing Count": feat_miss_cnt.values,
                "Missing Percentage": feat_miss_pct.values,
            })
            .sort_values(by="Missing Count", ascending=False)
            .reset_index(drop=True)
        )

        mv_nonzero = miss_summary_df[miss_summary_df["Missing Count"] > 0]
        if mv_nonzero.empty:
            st.success("✅ No missing values found in any column of the active dataset.")
        else:
            top_m_cols = ", ".join(
                [f"**{r['Column']}** ({int(r['Missing Count']):,}, {r['Missing Percentage']:.2f}%)" for _, r in mv_nonzero.head(3).iterrows()]
            )
            st.info(f"🔎 **Columns with Highest Missing Values:** {top_m_cols}")

        mv_c1, mv_c2 = st.columns([1.25, 1])
        with mv_c1:
            st.markdown('<div class="card"><h4>Missing-Value Percentage by Column</h4>', unsafe_allow_html=True)
            mv_plot = mv_nonzero.sort_values("Missing Percentage", ascending=True)
            if mv_plot.empty:
                st.info("All columns have 0.00% missingness.")
            else:
                fig_mv_full = go.Figure(
                    go.Bar(
                        x=mv_plot["Missing Percentage"],
                        y=mv_plot["Column"],
                        orientation="h",
                        marker_color="#8b5cf6",
                        text=[f"{int(c):,} ({p:.2f}%)" for c, p in zip(mv_plot["Missing Count"], mv_plot["Missing Percentage"])],
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=10, color="#172033"),
                    )
                )
                fig_mv_full = style_chart(fig_mv_full, h=330)
                fig_mv_full.update_layout(margin=dict(l=10, r=48, t=12, b=16), showlegend=False)
                fig_mv_full.update_xaxes(range=[0, max(mv_plot["Missing Percentage"].max() * 1.4, 1.0)], title_text="Missing Percentage (%)")
                st.plotly_chart(fig_mv_full, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with mv_c2:
            with st.container(border=True):
                st.markdown('<div class="ct">📋 Missing-Value Count &amp; Percentage by Column</div>', unsafe_allow_html=True)
                disp_mv = miss_summary_df.copy()
                disp_mv["Missing Count"] = disp_mv["Missing Count"].map(lambda x: f"{int(x):,}")
                disp_mv["Missing Percentage"] = disp_mv["Missing Percentage"].map(lambda x: f"{x:.2f}%")
                st.dataframe(disp_mv, hide_index=True, use_container_width=True, height=330)

        if missing_cells > 0:
            with st.container(border=True):
                st.markdown('<div class="ct">🗺️ Missing-Value Matrix (Sampled Records)</div>', unsafe_allow_html=True)
                sample_m = filtered_df.sample(min(250, len(filtered_df)), random_state=42)
                null_mat = sample_m.isna().astype(int)
                fig_mmat = go.Figure(
                    go.Heatmap(
                        z=null_mat.T.values,
                        y=null_mat.columns.tolist(),
                        colorscale=[[0.0, "#e2e8f0"], [1.0, "#f43f5e"]],
                        showscale=False,
                        hovertemplate="Column: <b>%{y}</b><br>Sample Row: %{x}<br>Missing: %{z}<extra></extra>",
                    )
                )
                fig_mmat = style_chart(fig_mmat, h=260)
                fig_mmat.update_layout(margin=dict(l=12, r=12, t=8, b=12))
                fig_mmat.update_xaxes(title_text="Sampled Customer Records (Pink = Missing)")
                st.plotly_chart(fig_mmat, use_container_width=True)

    # =========================================================================
    # TAB 6: SCATTER PLOTS
    # =========================================================================
    with tabs[5]:
        st.markdown('<div class="sec" style="margin-bottom:6px;">Interactive Scatter Plot Explorer</div>', unsafe_allow_html=True)
        if len(num_features) < 2:
            st.info("At least two numerical features are required for scatter plot exploration.")
        else:
            sp_c1, sp_c2, sp_c3, sp_c4 = st.columns([1.1, 1.1, 1.1, 0.9])
            def_x = num_features.index("PurchaseFrequency") if "PurchaseFrequency" in num_features else 0
            def_y = num_features.index("AnnualPurchaseAmount") if "AnnualPurchaseAmount" in num_features else min(1, len(num_features) - 1)

            x_feat = sp_c1.selectbox("X-Axis Feature", options=num_features, index=def_x, key="eda_exp_x")
            y_feat = sp_c2.selectbox("Y-Axis Feature", options=num_features, index=def_y, key="eda_exp_y")
            color_opts = ["None"] + [c for c in ["Region", "Gender", "ProductCategory", "CustomerSegment"] if c in filtered_df.columns]
            color_choice = sp_c3.selectbox("Color / Group Feature", options=color_opts, index=1 if len(color_opts) > 1 else 0, key="eda_exp_col")
            show_trend = sp_c4.checkbox("Show Trendline", value=True, key="eda_exp_trend")

            if x_feat == y_feat:
                st.warning("Select two different numerical features for X-Axis and Y-Axis.")
            else:
                use_color = None if color_choice == "None" else color_choice
                req_cols = [x_feat, y_feat] + ([use_color] if use_color else [])
                exp_df = filtered_df[req_cols].copy()
                exp_df[x_feat] = pd.to_numeric(exp_df[x_feat], errors="coerce")
                exp_df[y_feat] = pd.to_numeric(exp_df[y_feat], errors="coerce")
                exp_df = exp_df.dropna(subset=[x_feat, y_feat])

                if len(exp_df) < 2:
                    st.warning("Insufficient valid paired observations for the selected features.")
                else:
                    if use_color:
                        exp_df[use_color] = exp_df[use_color].fillna("Unknown").astype(str)
                    r_full = float(exp_df[x_feat].corr(exp_df[y_feat]))
                    abs_r = abs(r_full)
                    rel_dir = "positive" if r_full >= 0 else "negative"
                    rel_str = "strong" if abs_r >= 0.7 else ("moderate" if abs_r >= 0.4 else ("weak" if abs_r >= 0.2 else "very weak"))
                    exp_sample = exp_df.sample(min(4000, len(exp_df)), random_state=42)

                    st.markdown(
                        f'<div class="card"><h4>{x_feat} vs. {y_feat} (Pearson r = {r_full:+.4f}, n = {len(exp_df):,})</h4>',
                        unsafe_allow_html=True,
                    )
                    fig_exp = px.scatter(
                        exp_sample,
                        x=x_feat,
                        y=y_feat,
                        color=use_color,
                        color_discrete_sequence=PALETTE,
                        opacity=0.6,
                    )
                    if show_trend and exp_df[x_feat].nunique() >= 2:
                        slope, intercept = np.polyfit(exp_df[x_feat], exp_df[y_feat], 1)
                        x_line = np.array([float(exp_df[x_feat].min()), float(exp_df[x_feat].max())])
                        fig_exp.add_trace(
                            go.Scatter(
                                x=x_line,
                                y=slope * x_line + intercept,
                                mode="lines",
                                name="OLS Trendline",
                                line=dict(color="#111a3b", width=2.5, dash="dash"),
                            )
                        )
                    fig_exp = style_chart(fig_exp, h=410)
                    fig_exp.update_xaxes(title_text=x_feat, gridcolor="#e2e8f0")
                    fig_exp.update_yaxes(title_text=y_feat, gridcolor="#e2e8f0")
                    st.plotly_chart(fig_exp, use_container_width=True)
                    st.caption(
                        f"📊 **Interpretation:** `{x_feat}` and `{y_feat}` exhibit a **{rel_str} {rel_dir}** linear relationship "
                        f"(r = **{r_full:+.4f}** across all {len(exp_df):,} valid filtered records; plotting {len(exp_sample):,} sampled points)."
                    )
                    st.markdown("</div>", unsafe_allow_html=True)
def guess(cols, keywords, exclude=()):
    for kw in keywords:
        for c in cols:
            if c not in exclude and kw in c.lower().replace(" ", "_"):
                return c
    return None


def resolve_columns(raw: pd.DataFrame) -> dict:
    cols, m = raw.columns.tolist(), dict(COLUMNS)
    m["spend"] = m["spend"] or guess(cols, ["annual_spend", "annualspend", "spend", "purchase_amount",
                                            "amount", "revenue", "sales", "total"])
    m["id"] = m["id"] or guess(cols, ["customer_id", "customerid", "cust", "id", "user"], [m["spend"]])
    m["purchases"] = m["purchases"] or guess(cols, ["purchasefrequency", "frequency", "num", "count",
                                                    "orders", "transactions", "purchases"],
                                             [m["spend"], m["id"]])
    m["category"] = m["category"] or guess(cols, ["categ", "product", "item"])
    m["age"] = m["age"] or guess(cols, ["age"])
    m["discount"] = m["discount"] or guess(cols, ["discount", "promo", "coupon"])
    m["region"] = m["region"] or guess(cols, ["region", "zone", "state", "city", "location"])
    m["income"] = m["income"] or guess(cols, ["annualincome", "income", "salary"])
    m["recency"] = m["recency"] or guess(cols, ["recency", "last_purchase", "days_ago"])
    m["tenure"] = m["tenure"] or guess(cols, ["customertenure", "tenure", "years"])
    m["return_rate"] = m["return_rate"] or guess(cols, ["returnrate", "return"])
    return m


def prepare(raw: pd.DataFrame, m: dict) -> pd.DataFrame:
    d = pd.DataFrame(index=raw.index)
    d["annual_spend"] = pd.to_numeric(raw[m["spend"]], errors="coerce")
    d["customer_id"] = raw[m["id"]] if m["id"] else np.arange(1, len(raw) + 1)
    for key, name in [
        ("purchases", "purchases"),
        ("age", "age"),
        ("discount", "discount_usage"),
        ("income", "annual_income"),
        ("recency", "recency"),
        ("tenure", "tenure"),
        ("return_rate", "return_rate"),
    ]:
        if m.get(key) and m[key] in raw:
            d[name] = pd.to_numeric(raw[m[key]], errors="coerce")
    if m["category"]:
        d["category"] = raw[m["category"]].astype(str)
    if m["region"]:
        d["region"] = raw[m["region"]].astype(str)
    d = d.dropna(subset=["annual_spend"]).reset_index(drop=True)
    return d


def money(x):
    return f"{CURRENCY} {x:,.0f}"

def format_inr(x):
    """Format numeric value in Indian numbering style (lakhs/crores) with ₹ symbol."""
    if pd.isna(x):
        return "–"
    neg = x < 0
    s = str(int(round(abs(x))))
    if len(s) <= 3:
        res = s
    else:
        last3, rest = s[-3:], s[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        res = ",".join(reversed(parts)) + "," + last3
    return f"{'-' if neg else ''}{CURRENCY} {res}"
def kpi(col, icon, label, value, sub, bg):
    col.markdown(f"""<div class="kpi" style="background:{bg}"><div class="ic">{icon}</div>
        <div><div class="lb">{label}</div><div class="vl">{value}</div>
        <div class="dl">{sub}</div></div></div>""", unsafe_allow_html=True)


def style_chart(fig, h=260):
    """Applies high-contrast dark text styling across all Plotly charts."""
    fig.update_layout(
        height=h,
        margin=dict(l=12, r=16, t=16, b=12),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(size=12, color="#172033"),
        legend=dict(
            font=dict(size=12, color="#172033"),
            title_font=dict(size=12, color="#172033"),
        ),
        hoverlabel=dict(
            bgcolor="#ffffff",
            bordercolor="#cbd5e1",
            font=dict(size=12, color="#172033"),
        ),
    )
    fig.update_xaxes(
        tickfont=dict(size=12, color="#334155"),
        title_font=dict(size=12, color="#172033"),
    )
    fig.update_yaxes(
        tickfont=dict(size=12, color="#334155"),
        title_font=dict(size=12, color="#172033"),
    )
    return fig


# ------------------------------------------------------------------ sidebar / nav
if "page" not in st.session_state:
    st.session_state.page = "Overview"

with st.sidebar:
    st.markdown('<div class="brand">📊 RetailPulse</div>', unsafe_allow_html=True)
    st.radio("Navigation", PAGES, key="page", label_visibility="collapsed",
             format_func=lambda p: f"{ICONS[p]}  {p}")
    st.markdown("---")
    sidebar_file = st.file_uploader("Upload Dataset (CSV / Excel)", type=["csv", "xlsx", "xls"], key="side_csv")
    st.markdown('<div class="side-foot">Smarter Insights • Better Decisions</div>',
                unsafe_allow_html=True)

if sidebar_file is not None:
    st.session_state["uploaded_bytes"] = sidebar_file.getvalue()
    st.session_state["uploaded_name"] = sidebar_file.name

page = st.session_state.page

# ------------------------------------------------------------------ top bar + search
top = st.columns([3, 1])
top[0].text_input("search", placeholder="🔍  Search customer, category, region...",
                  label_visibility="collapsed", key="search")
top[1].markdown("<div style='text-align:right;color:#111a3b;font-size:.8rem'>☀️ &nbsp; 👤 <b>RetailPulse</b>"
                "<br><span style='color:#64748b;font-size:.7rem'>Customer Analytics</span></div>",
                unsafe_allow_html=True)

# =====================================================================
# PAGE 6: ABOUT / MODEL INFORMATION
# =====================================================================
def render_about():
    """Renders the About / Model Information page with live dataset stats and verified ML metrics."""
    st.markdown("""
                
    <style>
    .ab-hdr {
        display: flex; align-items: center; gap: 14px;
        margin-bottom: 14px;
    }
    .ab-hdr-ic {
        width: 44px; height: 44px; border-radius: 50%;
        background: linear-gradient(135deg, #3b82f6, #2563eb);
        color: #ffffff; font-size: 1.35rem; font-weight: 800;
        display: flex; align-items: center; justify-content: center;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25); flex-shrink: 0;
    }
    .ab-hdr-title { font-size: 1.75rem; font-weight: 800; color: #111a3b; line-height: 1.15; }
    .ab-hdr-sub { font-size: 0.84rem; color: #64748b; margin-top: 2px; }

    .ab-card {
        background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px;
        padding: 16px 18px; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
        height: 100%;
    }
    .ab-card-hd {
        display: flex; align-items: center; gap: 9px;
        font-size: 0.96rem; font-weight: 800; color: #111a3b;
        margin-bottom: 10px; padding-bottom: 8px; border-bottom: 1px solid #f1f5f9;
    }
    .ab-hd-ic {
        width: 28px; height: 28px; border-radius: 8px;
        display: inline-flex; align-items: center; justify-content: center;
        font-size: 0.95rem; flex-shrink: 0;
    }
    .ab-body { font-size: 0.81rem; color: #334155; line-height: 1.5; }
    .ab-cap-list { list-style: none; padding: 0; margin: 10px 0; }
    .ab-cap-list li {
        display: flex; align-items: center; gap: 8px;
        font-size: 0.8rem; color: #1e293b; margin-bottom: 6px; font-weight: 500;
    }
    .ab-chk {
        width: 18px; height: 18px; border-radius: 50%;
        background: #e0e7ff; color: #4f63e8; font-size: 0.72rem; font-weight: 800;
        display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
    }

    /* Compact Dataset Table */
    .ab-tbl { width: 100%; border-collapse: collapse; font-size: 0.79rem; }
    .ab-tbl td { padding: 5.5px 6px; border-bottom: 1px solid #f1f5f9; }
    .ab-tbl tr:last-child td { border-bottom: none; }
    .ab-tbl td.k { color: #64748b; font-weight: 600; width: 46%; }
    .ab-tbl td.v { color: #111a3b; font-weight: 700; text-align: right; }

    /* Algorithm Mini Cards */
    .ab-algo {
        display: flex; align-items: center; justify-content: space-between; gap: 10px;
        padding: 10px 12px; border-radius: 10px; margin-bottom: 9px;
        border: 1px solid #e2e8f0;
    }
    .ab-algo:last-child { margin-bottom: 0; }
    .ab-algo-l { display: flex; align-items: center; gap: 10px; }
    .ab-algo-ic {
        width: 34px; height: 34px; border-radius: 9px;
        display: flex; align-items: center; justify-content: center;
        font-size: 1.05rem; flex-shrink: 0;
    }
    .ab-algo-nm { font-size: 0.83rem; font-weight: 800; color: #111a3b; }
    .ab-algo-ds { font-size: 0.73rem; color: #475569; margin-top: 1px; }
    .ab-badge {
        font-size: 0.69rem; font-weight: 700; padding: 3px 8px;
        border-radius: 999px; white-space: nowrap;
    }

    /* Evaluation Metric Boxes */
    .ab-eval-sub {
        font-size: 0.8rem; font-weight: 800; color: #1e293b;
        margin-bottom: 8px; display: flex; align-items: center; gap: 6px;
    }
    .ab-mbox {
        background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
        padding: 10px 12px; height: 100%;
    }
    .ab-mbox-title { font-size: 0.76rem; font-weight: 800; color: #4f63e8; margin-bottom: 6px; }
    .ab-mgrid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
    .ab-mitem { background: #ffffff; border: 1px solid #eef2f6; border-radius: 8px; padding: 7px 8px; }
    .ab-mlbl { font-size: 0.67rem; color: #64748b; font-weight: 700; text-transform: uppercase; }
    .ab-mval { font-size: 0.96rem; font-weight: 800; color: #111a3b; margin-top: 2px; }

    /* Horizontal ML Workflow */
    .ab-wf-row {
        display: flex; align-items: stretch; justify-content: space-between;
        gap: 6px; flex-wrap: wrap; margin-top: 4px;
    }
    .ab-wf-step {
        flex: 1 1 115px; border-radius: 11px; padding: 10px 9px;
        border: 1px solid #e2e8f0; text-align: center;
        display: flex; flex-direction: column; justify-content: flex-start;
    }
    .ab-wf-ic {
        width: 30px; height: 30px; border-radius: 50%; margin: 0 auto 6px auto;
        display: flex; align-items: center; justify-content: center;
        font-size: 0.95rem; background: rgba(255, 255, 255, 0.85);
    }
    .ab-wf-t { font-size: 0.77rem; font-weight: 800; color: #111a3b; margin-bottom: 4px; }
    .ab-wf-b { font-size: 0.69rem; color: #475569; line-height: 1.35; text-align: left; padding-left: 6px; }
    .ab-wf-arr {
        display: flex; align-items: center; justify-content: center;
        color: #64748b; font-weight: 800; font-size: 1.05rem; padding: 0 1px;
    }
    .ab-wf-branches {
        display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 10px;
    }
    .ab-branch {
        background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 10px;
        padding: 8px 12px; font-size: 0.76rem; color: #1e293b;
        display: flex; align-items: center; gap: 8px;
    }

    /* Tech Stack Cards */
    .ab-tech {
        background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
        padding: 10px 8px; text-align: center; height: 100%;
    }
    .ab-tech-ic { font-size: 1.25rem; margin-bottom: 3px; }
    .ab-tech-nm { font-size: 0.78rem; font-weight: 800; color: #111a3b; }
    .ab-tech-ds { font-size: 0.69rem; color: #64748b; margin-top: 2px; line-height: 1.25; }

    /* Bottom Takeaways & Brand Card */
    .ab-tk {
        background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px;
        padding: 10px 12px; height: 100%;
    }
    .ab-tk-hd { display: flex; align-items: center; gap: 7px; font-size: 0.8rem; font-weight: 800; color: #111a3b; margin-bottom: 4px; }
    .ab-tk-ds { font-size: 0.73rem; color: #475569; line-height: 1.35; }
    .ab-brand-box {
        background: linear-gradient(135deg, #ecfdf5, #eff6ff);
        border: 1px solid #bae6fd; border-radius: 12px;
        padding: 14px 16px; display: flex; align-items: center; gap: 12px; height: 100%;
    }
    .ab-brand-ic {
        width: 40px; height: 40px; border-radius: 11px;
        background: #10b981; color: #ffffff; font-size: 1.25rem;
        display: flex; align-items: center; justify-content: center; flex-shrink: 0;
    }
    </style>
    """, unsafe_allow_html=True)

    # ---------------- 2. TOP HEADER ----------------
    st.markdown("""
    <div class="ab-hdr">
        <div class="ab-hdr-ic">i</div>
        <div>
            <div class="ab-hdr-title">About / Model Information</div>
            <div class="ab-hdr-sub">Learn more about this project, the dataset, machine learning models, evaluation metrics and technology stack.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Active dataset stats (computed dynamically, never hardcoded)
    raw, source_name = get_active_raw()
    if raw is not None and not raw.empty:
        col_types = _detect_eda_columns(raw)
        ds_name = os.path.basename(source_name) if source_name else "Active Dataset"
        total_records = f"{len(raw):,}"
        total_features = f"{len(raw.columns)}"
        missing_vals = f"{int(raw.isna().sum().sum()):,}"
        dup_records = f"{int(raw.duplicated().sum()):,}"
        num_feat_cnt = f"{len(col_types['num'])}"
        cat_feat_cnt = f"{len(col_types['cat'])}"
        reg_target = "AnnualPurchaseAmount" if "AnnualPurchaseAmount" in raw.columns else "Not Available"
    else:
        ds_name = "No Dataset Loaded"
        total_records = total_features = missing_vals = dup_records = num_feat_cnt = cat_feat_cnt = "Not Available"
        reg_target = "AnnualPurchaseAmount"

    # ---------------- 3. FIRST ROW – THREE INFORMATION CARDS ----------------
    r1_c1, r1_c2, r1_c3 = st.columns([1.05, 1.0, 1.15])

    with r1_c1:
        st.markdown("""
        <div class="ab-card">
            <div class="ab-card-hd">
                <span class="ab-hd-ic" style="background:#e0e7ff;color:#4f63e8;">💡</span>
                <span>Project Overview</span>
            </div>
            <div class="ab-body">
                <b>RetailPulse</b> is a Machine Learning-based retail customer analytics dashboard built with Python and Streamlit to turn customer data into actionable insights.
                <ul class="ab-cap-list">
                    <li><span class="ab-chk">✓</span> Customer Segmentation (K-Means)</li>
                    <li><span class="ab-chk">✓</span> Spending Prediction (Historical Estimation)</li>
                    <li><span class="ab-chk">✓</span> Exploratory Data Analysis (EDA)</li>
                    <li><span class="ab-chk">✓</span> Interactive Visualizations (Plotly)</li>
                    <li><span class="ab-chk">✓</span> CSV / Excel Dataset Upload</li>
                </ul>
                The platform helps retail analysts understand purchasing behavior and evaluate spending potential across customer cohorts.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with r1_c2:
        st.markdown(f"""
        <div class="ab-card">
            <div class="ab-card-hd">
                <span class="ab-hd-ic" style="background:#e0f2fe;color:#0284c7;">🗄️</span>
                <span>Dataset Information</span>
            </div>
            <table class="ab-tbl">
                <tr><td class="k">Dataset Name</td><td class="v">{ds_name}</td></tr>
                <tr><td class="k">Total Records</td><td class="v">{total_records}</td></tr>
                <tr><td class="k">Total Features</td><td class="v">{total_features}</td></tr>
                <tr><td class="k">Missing Values</td><td class="v">{missing_vals}</td></tr>
                <tr><td class="k">Duplicate Records</td><td class="v">{dup_records}</td></tr>
                <tr><td class="k">Numerical Features</td><td class="v">{num_feat_cnt}</td></tr>
                <tr><td class="k">Categorical Features</td><td class="v">{cat_feat_cnt}</td></tr>
                <tr><td class="k">Regression Target</td><td class="v">{reg_target}</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

    with r1_c3:
        st.markdown("""
        <div class="ab-card">
            <div class="ab-card-hd">
                <span class="ab-hd-ic" style="background:#f3e8ff;color:#7c3aed;">⚙️</span>
                <span>Algorithms Used</span>
            </div>
            <div class="ab-algo" style="background:#f0fdf4;border-color:#bbf7d0;">
                <div class="ab-algo-l">
                    <div class="ab-algo-ic" style="background:#dcfce7;color:#16a34a;">🧩</div>
                    <div>
                        <div class="ab-algo-nm">K-Means Clustering</div>
                        <div class="ab-algo-ds">Groups customers into Budget, Regular &amp; Premium segments</div>
                    </div>
                </div>
                <span class="ab-badge" style="background:#dcfce7;color:#15803d;">Unsupervised • 3</span>
            </div>
            <div class="ab-algo" style="background:#eff6ff;border-color:#bfdbfe;">
                <div class="ab-algo-l">
                    <div class="ab-algo-ic" style="background:#dbeafe;color:#2563eb;">📐</div>
                    <div>
                        <div class="ab-algo-nm">Multiple Linear Regression</div>
                        <div class="ab-algo-ds">Baseline linear model estimating AnnualPurchaseAmount</div>
                    </div>
                </div>
                <span class="ab-badge" style="background:#dbeafe;color:#1d4ed8;">Baseline Reg.</span>
            </div>
            <div class="ab-algo" style="background:#f5f3ff;border-color:#ddd6fe;">
                <div class="ab-algo-l">
                    <div class="ab-algo-ic" style="background:#ede9fe;color:#7c3aed;">🚀</div>
                    <div>
                        <div class="ab-algo-nm">HistGradientBoostingRegressor</div>
                        <div class="ab-algo-ds">Histogram-based gradient boosting for annual spending</div>
                    </div>
                </div>
                <span class="ab-badge" style="background:#ede9fe;color:#6d28d9;">Advanced Reg.</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    
    # ---------------- 6. FOURTH ROW – TECHNOLOGY STACK ----------------
    tech_items = [
        ("🐍", "Python", "Core programming language"),
        ("🐼", "Pandas", "Data manipulation & cleaning"),
        ("🔢", "NumPy", "Numerical array computations"),
        ("🤖", "Scikit-learn", "ML pipelines & algorithms"),
        ("🎈", "Streamlit", "Interactive web dashboard"),
        ("📈", "Plotly", "Interactive charts & graphs"),
        ("📉", "Matplotlib", "Static plotting & diagnostics"),
        ("🎨", "Seaborn", "Statistical visualizations"),
        ("💾", "Joblib / Pickle", "Model artifact persistence"),
        ("🌿", "Git", "Distributed version control"),
        ("🐙", "GitHub", "Source repository hosting"),
    ]
    tech_cards_html = "".join(
        f'<div class="ab-tech"><div class="ab-tech-ic">{ic}</div>'
        f'<div class="ab-tech-nm">{nm}</div><div class="ab-tech-ds">{ds}</div></div>'
        for ic, nm, ds in tech_items
    )
    st.markdown(f"""
    <div class="ab-card">
        <div class="ab-card-hd">
            <span class="ab-hd-ic" style="background:#e0f2fe;color:#0284c7;">🛠️</span>
            <span>Technology Stack</span>
        </div>
        <div style="display:grid;grid-template-columns:repeat(6, 1fr);gap:10px;">
            {tech_cards_html}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    # ---------------- 7. BOTTOM ROW – KEY TAKEAWAYS & BRANDING ----------------
    st.markdown("""
    <div class="ab-card">
        <div class="ab-card-hd">
            <span class="ab-hd-ic" style="background:#fce7f3;color:#db2777;">🎯</span>
            <span>Key Takeaways</span>
        </div>
        <div style="display:grid;grid-template-columns:repeat(4, 1fr) 1.35fr;gap:10px;align-items:stretch;">
            <div class="ab-tk">
                <div class="ab-tk-hd"><span style="color:#4f63e8;">✓</span> Customer Understanding</div>
                <div class="ab-tk-ds">Segment customers into Budget, Regular, and Premium tiers based on purchasing behavior.</div>
            </div>
            <div class="ab-tk">
                <div class="ab-tk-hd"><span style="color:#0891b2;">✓</span> Spending Estimation</div>
                <div class="ab-tk-ds">Estimate historical AnnualPurchaseAmount using trained regression pipelines.</div>
            </div>
            <div class="ab-tk">
                <div class="ab-tk-hd"><span style="color:#16a34a;">✓</span> Data-Driven Decisions</div>
                <div class="ab-tk-ds">Identify high-potential cohorts, top categories, and regional spending patterns.</div>
            </div>
            <div class="ab-tk">
                <div class="ab-tk-hd"><span style="color:#7c3aed;">✓</span> Interactive Analytics</div>
                <div class="ab-tk-ds">Upload compatible CSV datasets and explore dynamic filters and visual insights.</div>
            </div>
            <div class="ab-brand-box">
                <div class="ab-brand-ic">🚀</div>
                <div>
                    <div style="font-size:1.05rem;font-weight:800;color:#111a3b;">RetailPulse</div>
                    <div style="font-size:0.78rem;color:#334155;font-weight:600;margin-top:2px;">
                        Turning customer data into meaningful retail insights.
                    </div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================================
# PAGE 1: OVERVIEW
# =====================================================================
if page == "Overview":
    def go_analysis():
        st.session_state.page = "Data Analysis"

    st.markdown('<div class="welcome">Welcome to <span style="color:#4f63e8">RetailPulse</span></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="tagline">Understand your customers &nbsp;•&nbsp; Explore purchase '
                'behavior &nbsp;•&nbsp; Predict future spending</div>', unsafe_allow_html=True)

    raw, _ = get_active_raw()

    if raw is None:
        st.markdown("""<div class="vacant"><div style="font-size:2.5rem">📂</div>
            <h3>No CSV file uploaded yet</h3>
            <p>Use the <b>Upload Dataset (CSV / Excel)</b> uploader in the left sidebar to load your data and view live KPIs, distributions, and insights.</p></div>""",
            unsafe_allow_html=True)
        st.stop()

    m = resolve_columns(raw)
    if not m["spend"]:
        st.error("Could not auto-detect the spend/purchase amount column in your CSV. "
                 f"Set `COLUMNS['spend']` at the top of `app.py`. Columns found: {', '.join(raw.columns.astype(str))}")
        st.stop()

    df = prepare(raw, m)

    # Apply Top Search Filter if typed
    q = st.session_state.get("search", "").strip().lower()
    if q:
        tcols = [c for c in ["customer_id", "category", "region"] if c in df]
        if tcols:
            df = df[df[tcols].astype(str).apply(lambda s: s.str.lower().str.contains(q)).any(axis=1)]
            st.caption(f"🔍 {len(df):,} customers match “{q}”")
            if df.empty:
                st.stop()

    thr = df.annual_spend.quantile(1 - VALUABLE_TOP_PCT / 100)
    df["valuable"] = df.annual_spend >= thr

    # ---------------- ROW 1: 4 KPI CARDS ----------------
    n = df.customer_id.nunique()
    c = st.columns(4)
    kpi(c[0], "👥", "Total Customers", f"{n:,}", f"{len(df):,} records", "#e8f1fd")
    if "purchases" in df and df.purchases.notna().any():
        kpi(c[1], "🛒", "Total Purchases", f"{df.purchases.sum():,.0f}",
            f"{df.purchases.mean():.1f} avg per customer", "#e3f6ec")
    else:
        kpi(c[1], "🛒", "Total Purchases", "–", "No frequency/purchases column", "#e3f6ec")
    kpi(c[2], CURRENCY, "Avg. Annual Spend", money(df.annual_spend.mean()),
        f"Median {money(df.annual_spend.median())}", "#f0eafd")
    rev_series = (
        pd.to_numeric(raw.loc[df.index, "AnnualPurchaseAmount"], errors="coerce")
        if "AnnualPurchaseAmount" in raw.columns
        else df["annual_spend"]
    )
    if rev_series.notna().any():
        kpi(c[3], "💰", "Total Annual Revenue", format_inr(rev_series.sum()),
            f"Across {int(rev_series.notna().sum()):,} valid orders", "#fdf3df")
    else:
        kpi(c[3], "💰", "Total Annual Revenue", "–",
            "No valid AnnualPurchaseAmount values", "#fdf3df")
    st.write("")
# ---------------- DATA OVERVIEW (BETWEEN KPI CARDS & CHARTS) ----------------
    st.markdown('<div class="sec" style="margin-bottom:6px;">Data Overview</div>', unsafe_allow_html=True)
    with st.expander("View Dataset Preview", expanded=False):
        st.dataframe(raw.head(5), hide_index=True, use_container_width=True)
    r1 = st.columns([1, 1.25, 1])

    # Chart 1 (Donut)
    with r1[0]:
        if "age" in df and df.age.notna().any():
            st.markdown('<div class="card"><h4>Customer Age Distribution</h4>', unsafe_allow_html=True)
            age_groups = pd.cut(
                df.age,
                bins=[0, 25, 35, 50, 150],
                labels=["18–25 yrs", "26–35 yrs", "36–50 yrs", "50+ yrs"]
            )
            counts = age_groups.value_counts().reindex(["18–25 yrs", "26–35 yrs", "36–50 yrs", "50+ yrs"]).dropna()
            fig = go.Figure(go.Pie(
                labels=counts.index, values=counts.values, hole=.6, sort=False,
                marker=dict(colors=PALETTE[:len(counts)]),
                textinfo="percent",
                textfont=dict(size=12, color="#ffffff"),
            ))
            fig.add_annotation(
                text=f"<b>{n:,}</b><br>Customers",
                showarrow=False,
                font=dict(size=13, color="#172033"),
            )
            fig.update_layout(legend=dict(orientation="v", x=1, y=.5, font=dict(size=12, color="#172033")))
            st.plotly_chart(style_chart(fig), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        elif "region" in df:
            st.markdown('<div class="card"><h4>Customers by Region</h4>', unsafe_allow_html=True)
            counts = df.region.value_counts().head(5)
            fig = go.Figure(go.Pie(
                labels=counts.index, values=counts.values, hole=.6, sort=False,
                marker=dict(colors=PALETTE[:len(counts)]),
                textinfo="percent",
                textfont=dict(size=12, color="#ffffff"),
            ))
            fig.add_annotation(
                text=f"<b>{n:,}</b><br>Customers",
                showarrow=False,
                font=dict(size=13, color="#172033"),
            )
            fig.update_layout(legend=dict(orientation="v", x=1, y=.5, font=dict(size=12, color="#172033")))
            st.plotly_chart(style_chart(fig), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.markdown('<div class="card"><h4>Customer Value Split</h4>', unsafe_allow_html=True)
            v_counts = pd.Series({
                f"Top {VALUABLE_TOP_PCT}%": int(df.valuable.sum()),
                "Standard": int((~df.valuable).sum())
            })
            fig = go.Figure(go.Pie(
                labels=v_counts.index, values=v_counts.values, hole=.6, sort=False,
                marker=dict(colors=["#fb923c", "#3b82f6"]),
                textinfo="percent",
                textfont=dict(size=12, color="#ffffff"),
            ))
            fig.add_annotation(
                text=f"<b>{n:,}</b><br>Customers",
                showarrow=False,
                font=dict(size=13, color="#172033"),
            )
            fig.update_layout(legend=dict(orientation="v", x=1, y=.5, font=dict(size=12, color="#172033")))
            st.plotly_chart(style_chart(fig), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

    # Chart 2 (Vertical Bar)
    with r1[1]:
        st.markdown('<div class="card"><h4>Annual Purchase Amount Distribution</h4>', unsafe_allow_html=True)
        q_bins = pd.qcut(df.annual_spend, q=4, duplicates="drop")
        bracket_labels = [f"{CURRENCY}{int(iv.left):,}–{int(iv.right):,}" for iv in q_bins.cat.categories]
        q_named = q_bins.cat.rename_categories(bracket_labels)
        avg_bracket = df.groupby(q_named, observed=False).annual_spend.mean().dropna()

        fig = go.Figure(go.Bar(
            x=avg_bracket.index.astype(str),
            y=avg_bracket.values,
            marker_color=PALETTE[:len(avg_bracket)],
            text=[money(v) for v in avg_bracket.values],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=11, color="#172033"),
        ))
        fig.update_yaxes(
            range=[0, avg_bracket.max() * 1.28],
            gridcolor="#e2e8f0",
            tickfont=dict(size=11, color="#334155"),
        )
        fig.update_xaxes(tickfont=dict(size=11, color="#172033"))
        st.plotly_chart(style_chart(fig), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Chart 3 (Horizontal Bar)
    with r1[2]:
        if "category" in df:
            st.markdown('<div class="card"><h4>Top Product Categories</h4>', unsafe_allow_html=True)
            share = df.category.value_counts(normalize=True) * 100
            if len(share) > 6:
                share = pd.concat([share.head(5), pd.Series({"Others": share.iloc[5:].sum()})])
            fig = go.Figure(go.Bar(
                y=share.index,
                x=share.values,
                orientation="h",
                text=[f"{p:.1f}%" for p in share.values],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=12, color="#172033"),
                marker_color=CAT_COLORS[:len(share)],
            ))
            fig.update_yaxes(autorange="reversed", tickfont=dict(size=12, color="#172033"))
            fig.update_xaxes(visible=False, range=[0, share.max() * 1.38])
            st.plotly_chart(style_chart(fig), use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.markdown('<div class="card"><h4>Key Behavioral Averages</h4>', unsafe_allow_html=True)
            metrics = {}
            if "purchases" in df and df.purchases.notna().any():
                metrics["Avg Frequency"] = df.purchases.mean()
            if "tenure" in df and df.tenure.notna().any():
                metrics["Avg Tenure (yrs)"] = df.tenure.mean()
            if "recency" in df and df.recency.notna().any():
                metrics["Avg Recency (d)"] = df.recency.mean()
            if "age" in df and df.age.notna().any():
                metrics["Avg Age (yrs)"] = df.age.mean()
            if metrics:
                s_met = pd.Series(metrics)
                fig = go.Figure(go.Bar(
                    y=s_met.index,
                    x=s_met.values,
                    orientation="h",
                    text=[f"{v:.1f}" for v in s_met.values],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=12, color="#172033"),
                    marker_color=CAT_COLORS[:len(s_met)],
                ))
                fig.update_yaxes(autorange="reversed", tickfont=dict(size=12, color="#172033"))
                fig.update_xaxes(visible=False, range=[0, s_met.max() * 1.38])
                st.plotly_chart(style_chart(fig), use_container_width=True)
            else:
                st.info("Upload a CSV with Category, Age, or Frequency columns for breakdown.")
            st.markdown("</div>", unsafe_allow_html=True)

    # ---------------- ROW 3: REGIONAL ANALYSIS ----------------
    if "region" in df:
        st.write("")
        h1, h2 = st.columns([3, 1.4])
        h1.markdown('<div class="sec">Regional Analysis</div>'
                    '<div class="tagline" style="margin-bottom:0">Annual purchase amount across regions</div>',
                    unsafe_allow_html=True)
        mode = h2.radio("Metric", ["Average per customer", "Total"], horizontal=True,
                        key="region_mode", label_visibility="collapsed")
        agg = "mean" if mode.startswith("Average") else "sum"
        st.write("")

        region_rank = df.groupby("region").annual_spend.sum().sort_values(ascending=False)
        keep = region_rank.head(8).index.tolist()
        dr = df[df.region.isin(keep)]

        def tidy(fig, h=320):
            fig = style_chart(fig, h)
            fig.update_layout(
                margin=dict(l=12, r=16, t=44, b=14),
                bargap=.25,
                legend=dict(
                    orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0, title_text="",
                    font=dict(size=12, color="#172033"),
                ),
            )
            fig.update_yaxes(
                tickprefix=CURRENCY, tickformat="~s",
                gridcolor="#e2e8f0", title=None,
                tickfont=dict(size=12, color="#334155"),
            )
            fig.update_xaxes(
                title=None,
                tickfont=dict(size=12, color="#172033"),
            )
            return fig

        g1, g2 = st.columns(2)
        with g1:
            with st.container(border=True):
                st.markdown('<div class="ct">Annual Purchase Amount by Region</div>', unsafe_allow_html=True)
                reg_spend = dr.groupby("region").annual_spend.agg(agg).reindex(keep).reset_index()
                fig = px.bar(reg_spend, x="region", y="annual_spend", color="region",
                             text=reg_spend.annual_spend.map(money), color_discrete_sequence=PALETTE)
                fig.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=11, color="#172033"),
                )
                fig.update_yaxes(range=[0, reg_spend.annual_spend.max() * 1.24])
                fig.update_layout(showlegend=False)
                st.plotly_chart(tidy(fig), use_container_width=True)

        with g2:
            with st.container(border=True):
                st.markdown('<div class="ct">Top Product Category by Purchase Amount in Each Region</div>', unsafe_allow_html=True)
                if "category" not in df:
                    st.info("No category column found in the uploaded CSV.")
                else:
                    reg_cat = dr.groupby(["region", "category"]).annual_spend.agg(agg).reset_index()
                    best = reg_cat.loc[reg_cat.groupby("region").annual_spend.idxmax()]
                    best = best.set_index("region").loc[keep].reset_index()
                    best["label"] = best.region + "<br>" + best.category
                    fig = px.bar(best, x="label", y="annual_spend", color="category",
                                 text=best.annual_spend.map(money),
                                 category_orders={"label": best.label.tolist()},
                                 color_discrete_sequence=CAT_COLORS)
                    fig.update_traces(
                        textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=11, color="#172033"),
                    )
                    fig.update_yaxes(range=[0, best.annual_spend.max() * 1.24])
                    st.plotly_chart(tidy(fig), use_container_width=True)

    st.write("")
    items = []
    top_q = df[df.valuable].annual_spend.mean()
    std_q = df[~df.valuable].annual_spend.mean()
    if std_q and std_q > 0:
        items.append(("📈", "#dcfce7", f"Top {VALUABLE_TOP_PCT}% customers drive outsized revenue",
                      f"Valuable customers spend {top_q / std_q:.1f}x more on average than standard customers."))
    if "category" in df:
        sh = df.category.value_counts(normalize=True)
        items.append(("👥", "#ede9fe", f"{sh.index[0]} is the top category",
                      f"It accounts for {sh.iloc[0]:.1%} of total records in your CSV."))
    if "age" in df and df.age.notna().any():
        ab = pd.cut(df.age, [0, 24, 40, 55, 200], labels=["under 25", "25–40", "41–55", "over 55"])
        items.append(("🕒", "#ffedd5", f"Most customers are {ab.value_counts().idxmax()} years old",
                      "This is the largest age group in your uploaded dataset."))
    if "discount_usage" in df and df.valuable.any() and (~df.valuable).any():
        v, o = df[df.valuable].discount_usage.mean(), df[~df.valuable].discount_usage.mean()
        if o and o > 0:
            items.append(("⭐", "#dbeafe",
                          f"Valuable customers show {'higher' if v >= o else 'lower'} discount usage",
                          f"They use discounts {v / o:.1f}x as much as other customers."))
    if "income" in df and df.annual_income.notna().any():
        items.append(("💰", "#e0f2fe", f"Average annual customer income is {money(df.annual_income.mean())}",
                      "Income and purchase frequency strongly correlate with annual spend."))

    r2 = st.columns([1.15, 1])
    with r2[0]:
        html = '<div class="card"><h4>💡 Quick Insights</h4>'
        for ic, bg, t, d in items[:4]:
            html += (f'<div class="insight"><div class="ii" style="background:{bg}">{ic}</div>'
                     f'<div><b>{t}</b><div>{d}</div></div></div>')
        st.markdown(html + "</div>", unsafe_allow_html=True)
    with r2[1]:
        st.markdown("""<div class="cta"><h2>Turn Data into<br>Business Growth</h2>
            <p>Explore customer behavior, train unsupervised segments and predict future spending
            with our ML-powered insights.</p></div>""", unsafe_allow_html=True)
        st.button("Go to Detailed Analysis →", on_click=go_analysis)

elif page == "Customer Segmentation":
    render_customer_segmentation()

elif page == "Spending Prediction":
    render_spending_prediction()

elif page == "Data Analysis":
    render_data_analysis()

elif page == "About":
    render_about()
else:
    st.markdown(f'<div class="welcome">{page}</div>', unsafe_allow_html=True)
    st.markdown("""<div class="vacant"><div style="font-size:2.5rem">🚧</div>
        <h3>This section is vacant</h3>
        <p>It will be built when requested.</p></div>""", unsafe_allow_html=True)