from __future__ import annotations

import base64
import bz2
from io import BytesIO
from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from src.waste_model import load_and_validate, train_best_model, predict_waste

st.set_page_config(page_title="Smart Canteen | Food Waste Intelligence", page_icon="🥗",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:linear-gradient(180deg,#f6faf8 0%,#f7f9fc 100%);}
.block-container {padding-top:1.6rem;padding-bottom:2rem;max-width:1500px;}
[data-testid="stSidebar"] {background:#102d27;}
[data-testid="stSidebar"] * {color:#f1f7f4 !important;}
[data-testid="stMetric"] {background:white;border:1px solid #e6eeea;padding:17px 18px;border-radius:16px;box-shadow:0 4px 16px #183b2b0a;}
[data-testid="stMetricLabel"] {color:#63756d !important;}
[data-testid="stMetricValue"] {color:#163d31 !important;font-weight:800;}
div[data-testid="stTabs"] button {font-weight:650;}
div.stButton > button, div.stDownloadButton > button {border-radius:10px;font-weight:650;}
.hero {background:linear-gradient(110deg,#123c31,#1d654d);padding:27px 30px;border-radius:20px;color:white;margin-bottom:20px;}
.hero h1 {color:white;font-size:2rem;margin:0 0 5px 0;}
.hero p {color:#d5e9df;margin:0;}
.kicker {font-size:.75rem;letter-spacing:.13em;text-transform:uppercase;color:#a9d5c0;font-weight:700;}
.section-title {font-size:1.18rem;font-weight:800;color:#173d31;margin:8px 0 12px;}
</style>
""", unsafe_allow_html=True)

DATA_PATH = REPO_ROOT / "data" / "Dataset Propely.csv"
DATA_B64_PATH = REPO_ROOT / "data" / "Dataset_Propely.csv.bz2.b64"


@st.cache_data(show_spinner=False)
def load_default_data(path: str, modified: float):
    return load_and_validate(path)


@st.cache_data(show_spinner=False)
def load_embedded_data(encoded: str):
    raw = bz2.decompress(base64.b64decode(encoded.encode("ascii")))
    return load_and_validate(pd.read_csv(BytesIO(raw)))


def get_data():
    st.sidebar.markdown("## 🥗 Smart Canteen")
    st.sidebar.caption("Food Waste Intelligence Platform")
    uploaded = st.sidebar.file_uploader("Upload updated canteen CSV", type=["csv"])
    if uploaded is not None:
        try:
            return load_and_validate(pd.read_csv(uploaded)), "Uploaded dataset"
        except Exception as exc:
            st.sidebar.error(str(exc))
    if DATA_PATH.exists():
        return load_default_data(str(DATA_PATH), DATA_PATH.stat().st_mtime), "Dataset Propely.csv"
    if DATA_B64_PATH.exists():
        try:
            return load_embedded_data(DATA_B64_PATH.read_text(encoding="ascii")), "Dataset Propely.csv (compressed repository copy)"
        except Exception as exc:
            st.sidebar.error(f"Bundled dataset could not be decoded: {exc}")
    st.error("No usable dataset found. Upload Dataset Propely.csv or another CSV with the required columns in the sidebar.")
    st.stop()


df, data_label = get_data()
st.sidebar.markdown("---")
st.sidebar.markdown("### Data controls")
min_date, max_date = df["Date"].min().date(), df["Date"].max().date()
date_range = st.sidebar.date_input("Historical date range", value=(min_date, max_date),
                                   min_value=min_date, max_value=max_date)
if isinstance(date_range, tuple) and len(date_range) == 2:
    hist = df[df["Date"].between(pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]))].copy()
else:
    hist = df.copy()


@st.cache_resource(show_spinner="Training and comparing ML models...")
def train_cached(records_json: str):
    return train_best_model(pd.read_json(records_json, orient="records"))


trained = None
try:
    trained = train_cached(df.to_json(orient="records", date_format="iso"))
except Exception as exc:
    st.warning(f"Model training could not complete: {exc}")

total_waste = float(hist["Waste_Weight_kg"].sum())
total_loss = float(hist["Cost_Loss"].sum())
avg_daily = float(hist.groupby("Date")["Waste_Weight_kg"].sum().mean()) if not hist.empty else 0

st.markdown("""
<div class="hero">
  <div class="kicker">Canteen operations · Analytics workspace</div>
  <h1>Waste less. Plan smarter.</h1>
  <p>Monitor historical food waste, understand menu patterns and forecast upcoming waste with machine learning.</p>
</div>
""", unsafe_allow_html=True)

tab_overview, tab_menu, tab_history, tab_predict, tab_download = st.tabs([
    "◈ Overview", "▤ Menu", "◷ Historical Data", "✦ Predictions", "⇩ Downloads"
])

with tab_overview:
    st.markdown('<div class="section-title">Canteen at a glance</div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("Total food waste", f"{total_waste:,.1f} kg")
    b.metric("Estimated cost loss", f"₹{total_loss:,.0f}")
    c.metric("Average daily waste", f"{avg_daily:,.1f} kg")
    d.metric("Records analysed", f"{len(hist):,}")
    left, right = st.columns([1.55, 1])
    with left:
        daily = hist.groupby("Date", as_index=False).agg(Waste_Weight_kg=("Waste_Weight_kg", "sum"))
        fig = px.area(daily, x="Date", y="Waste_Weight_kg", title="Daily food waste trend",
                      labels={"Waste_Weight_kg": "Waste (kg)"})
        fig.update_traces(line_color="#18835c", fillcolor="rgba(24,131,92,.12)")
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
                          margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        cat = hist.groupby("Food_Category", as_index=False)["Waste_Weight_kg"].sum().sort_values("Waste_Weight_kg", ascending=False)
        fig = px.pie(cat, values="Waste_Weight_kg", names="Food_Category", hole=.58, title="Waste by food category")
        fig.update_layout(margin=dict(l=5, r=5, t=55, b=5), legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    x, y = st.columns(2)
    with x:
        meal = hist.groupby("Meal", as_index=False)["Waste_Weight_kg"].sum().sort_values("Waste_Weight_kg", ascending=False)
        fig = px.bar(meal, x="Meal", y="Waste_Weight_kg", title="Waste by meal", color="Meal",
                     color_discrete_sequence=["#1d7957", "#69a98b", "#b4d8c7"])
        fig.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with y:
        section = hist.groupby("Canteen_Section", as_index=False)["Cost_Loss"].sum()
        fig = px.bar(section, x="Canteen_Section", y="Cost_Loss", title="Financial loss by canteen section",
                     labels={"Cost_Loss": "Cost loss (₹)"}, color_discrete_sequence=["#d18b43"])
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Source: {data_label} · {hist['Date'].min().date() if not hist.empty else '—'} to {hist['Date'].max().date() if not hist.empty else '—'}")

with tab_menu:
    st.markdown('<div class="section-title">Menu performance</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    meal_sel = f1.selectbox("Meal", ["All"] + sorted(df["Meal"].unique().tolist()), key="menu_meal")
    cat_sel = f2.selectbox("Food category", ["All"] + sorted(df["Food_Category"].unique().tolist()), key="menu_cat")
    sec_sel = f3.selectbox("Section", ["All"] + sorted(df["Canteen_Section"].unique().tolist()), key="menu_sec")
    menu = hist.copy()
    if meal_sel != "All":
        menu = menu[menu["Meal"] == meal_sel]
    if cat_sel != "All":
        menu = menu[menu["Food_Category"] == cat_sel]
    if sec_sel != "All":
        menu = menu[menu["Canteen_Section"] == sec_sel]
    menu_summary = menu.groupby(["Meal", "Food_Category", "Canteen_Section"], as_index=False).agg(
        Records=("Waste_Weight_kg", "size"), Avg_Waste_kg=("Waste_Weight_kg", "mean"),
        Total_Waste_kg=("Waste_Weight_kg", "sum"), Cost_Loss=("Cost_Loss", "sum"))
    st.dataframe(menu_summary.sort_values("Total_Waste_kg", ascending=False).round(2),
                 use_container_width=True, hide_index=True)
    fig = px.bar(menu_summary.sort_values("Total_Waste_kg", ascending=False), x="Food_Category",
                 y="Total_Waste_kg", color="Meal", barmode="group", title="Menu waste breakdown",
                 labels={"Total_Waste_kg": "Total waste (kg)"})
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    st.info("The source data has categories, not dish names. Use these meal/category/section combinations to spot recurring waste.")

with tab_history:
    st.markdown('<div class="section-title">Historical canteen records</div>', unsafe_allow_html=True)
    h1, h2, h3 = st.columns(3)
    h1.metric("Days covered", hist["Date"].nunique())
    h2.metric("Highest waste day", f"{hist.groupby('Date')['Waste_Weight_kg'].sum().max():.1f} kg" if not hist.empty else "—")
    h3.metric("Average record waste", f"{hist['Waste_Weight_kg'].mean():.2f} kg" if not hist.empty else "—")
    trend = hist.groupby(["Date", "Meal"], as_index=False)["Waste_Weight_kg"].sum()
    fig = px.line(trend, x="Date", y="Waste_Weight_kg", color="Meal", markers=True, title="Waste trend by meal")
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(hist.sort_values("Date", ascending=False), use_container_width=True, hide_index=True)
    st.download_button("Download filtered history (CSV)", hist.to_csv(index=False).encode("utf-8"),
                       file_name="canteen_historical_data.csv", mime="text/csv")

with tab_predict:
    st.markdown('<div class="section-title">Food waste prediction studio</div>', unsafe_allow_html=True)
    if trained is None:
        st.error("A model could not be trained. Check the dataset and required columns.")
    else:
        st.caption(f"Selected model: {trained.model_name} · chronological holdout starts {trained.cutoff.date()}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Validation MAE", f"{trained.metrics['MAE (kg)']:.3f} kg")
        m2.metric("Validation RMSE", f"{trained.metrics['RMSE (kg)']:.3f} kg")
        m3.metric("Validation R²", f"{trained.metrics['R²']:.3f}")
        with st.expander("Compare candidate models"):
            st.dataframe(trained.comparison.round(3), use_container_width=True, hide_index=True)
            st.caption("Latest 20% of distinct dates are held out. P10–P90 is an approximate empirical residual range from that holdout.")
        if trained.metrics["MAE (kg)"] >= trained.baseline_mae * 0.98 or trained.metrics["R²"] <= 0.05:
            st.warning(f"Weak predictive signal: ML MAE {trained.metrics['MAE (kg)']:.3f} kg vs category-median baseline {trained.baseline_mae:.3f} kg, and/or R² is low. Treat as experimental.")
        else:
            st.success(f"ML model improves on the category-median baseline: MAE {trained.metrics['MAE (kg)']:.3f} vs {trained.baseline_mae:.3f} kg.")
        latest = df["Date"].max().date()
        pred_date = st.date_input("Prediction date", value=latest + pd.Timedelta(days=1), key="prediction_date")
        p1, p2, p3 = st.columns(3)
        meal = p1.selectbox("Meal slot", sorted(df["Meal"].unique()), key="pred_meal")
        section = p2.selectbox("Canteen section", sorted(df["Canteen_Section"].unique()), key="pred_section")
        category = p3.selectbox("Food category", sorted(df["Food_Category"].unique()), key="pred_category")
        default_price = float(df[(df["Meal"] == meal) & (df["Food_Category"] == category)]["Unit_Price_per_kg"].median())
        price = st.number_input("Unit price per kg (₹)", min_value=0.0, value=default_price, step=0.5)
        if st.button("Predict food waste", type="primary"):
            row = pd.DataFrame([{"Date": pd.Timestamp(pred_date), "Meal": meal, "Canteen_Section": section,
                "Food_Category": category, "Unit_Price_per_kg": price, "Waste_Weight_kg": 0.0, "Cost_Loss": 0.0}])
            result = predict_waste(trained, row)
            st.session_state["last_prediction"] = result
        if "last_prediction" in st.session_state:
            result = st.session_state["last_prediction"]
            q1, q2 = st.columns(2)
            q1.metric("Predicted food waste", f"{result.iloc[0]['Predicted_Waste_kg']:.2f} kg",
                      help=f"Approx. P10–P90: {result.iloc[0]['Waste_P10_kg']:.2f}–{result.iloc[0]['Waste_P90_kg']:.2f} kg")
            q2.metric("Estimated financial loss", f"₹{result.iloc[0]['Predicted_Cost_Loss']:,.2f}",
                      help=f"Approx. cost range: ₹{result.iloc[0]['Cost_Loss_P10']:,.2f}–₹{result.iloc[0]['Cost_Loss_P90']:,.2f}")
            st.caption("This estimates waste weight, not customer demand or how much food should be prepared.")
            st.dataframe(result[["Date", "Meal", "Canteen_Section", "Food_Category", "Unit_Price_per_kg",
                "Predicted_Waste_kg", "Waste_P10_kg", "Waste_P90_kg", "Predicted_Cost_Loss",
                "Cost_Loss_P10", "Cost_Loss_P90"]].round(2), use_container_width=True, hide_index=True)
            st.download_button("Download prediction (CSV)", result.to_csv(index=False).encode("utf-8"),
                               file_name="food_waste_prediction.csv", mime="text/csv")
        st.warning("Bundled records cover 11 June–10 August 2025. Far-future predictions are extrapolations. There are no diner counts, prepared quantities, sales or stock-out indicators, so this page forecasts waste only.")

with tab_download:
    st.markdown('<div class="section-title">Export centre</div>', unsafe_allow_html=True)
    st.write("Download filtered records or a compact report for project documentation.")
    st.download_button("Download all source data (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="smart_canteen_dataset.csv", mime="text/csv", use_container_width=True)
    st.download_button("Download filtered data (CSV)", hist.to_csv(index=False).encode("utf-8"),
                       file_name="smart_canteen_filtered.csv", mime="text/csv", use_container_width=True)
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="All Records")
        hist.to_excel(writer, index=False, sheet_name="Filtered History")
        hist.groupby("Food_Category", as_index=False).agg(
            Total_Waste_kg=("Waste_Weight_kg", "sum"), Cost_Loss=("Cost_Loss", "sum")
        ).to_excel(writer, index=False, sheet_name="Category Summary")
    st.download_button("Download Excel workbook", output.getvalue(),
                       file_name="smart_canteen_report.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       use_container_width=True)
    report = ["# Smart Canteen Food Waste Report", f"- Source: {data_label}",
        f"- Date range: {hist['Date'].min().date()} to {hist['Date'].max().date()}",
        f"- Records: {len(hist)}", f"- Total waste: {hist['Waste_Weight_kg'].sum():.2f} kg",
        f"- Estimated cost loss: ₹{hist['Cost_Loss'].sum():.2f}", "",
        "## Waste by food category", hist.groupby("Food_Category")["Waste_Weight_kg"].sum().round(2).to_string()]
    st.download_button("Download summary report (TXT)", "\n".join(report).encode("utf-8"),
                       file_name="smart_canteen_summary.txt", mime="text/plain", use_container_width=True)

st.markdown("---")
st.caption("Smart Canteen Food Waste Planner · ML-assisted analytics · Validate forecasts with fresh local records.")
