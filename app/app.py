"""Unified Smart Canteen workspace. Run: streamlit run app/app.py"""
from __future__ import annotations

import copy
import json
import sys
import warnings
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.common import (OVERRIDE_LOG, load_config, load_log, load_manual_exclusions,
                        save_manual_exclusions)
from src.forecast import DemandModel
from src.policy import log_override, recommend
from src.waste_model import load_and_validate, train_best_model, predict_waste

st.set_page_config(page_title="Smart Canteen | Operations Hub", page_icon="🥗",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root { --ink:#18372e; --muted:#6e8279; --green:#167653; --mint:#eaf5ef; }
html,body,[class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background:#f5f8f6;}
.block-container {max-width:1550px;padding-top:1.25rem;padding-bottom:2.5rem;}
[data-testid="stSidebar"] {background:#102f27;}
[data-testid="stSidebar"] * {color:#f2f7f4;}
[data-testid="stMetric"] {background:white;border:1px solid #e3ece7;padding:16px 18px;border-radius:15px;box-shadow:0 3px 14px #173d2d0a;}
[data-testid="stMetricLabel"] {color:#6e8279 !important;}
[data-testid="stMetricValue"] {color:#18372e !important;font-weight:800;}
.stTabs [data-baseweb="tab-list"] {gap:8px;background:#eaf1ed;padding:7px;border-radius:13px;}
.stTabs [data-baseweb="tab"] {height:43px;border-radius:9px;padding:0 16px;font-weight:650;}
.stTabs [aria-selected="true"] {background:white;}
div.stButton>button,div.stDownloadButton>button {border-radius:10px;font-weight:650;min-height:40px;}
div[data-testid="stForm"] {background:white;border:1px solid #e5ece8;padding:16px;border-radius:14px;}
.hero {background:linear-gradient(112deg,#123c31,#1b7653);padding:26px 30px;border-radius:20px;color:white;margin-bottom:20px;}
.hero .eyebrow {font-size:11px;letter-spacing:2px;text-transform:uppercase;color:#b7dfca;font-weight:800;}
.hero h1 {color:white;font-size:30px;margin:7px 0 4px;font-weight:800;}
.hero p {color:#d9eee3;margin:0;font-size:14px;}
.section-head {font-size:19px;font-weight:800;color:var(--ink);margin:12px 0 4px;}
.subtle {color:var(--muted);font-size:13px;}
.panel {background:white;border:1px solid #e5ece8;border-radius:15px;padding:16px;}
div[data-testid="stDataFrame"] {border:1px solid #e5ece8;border-radius:12px;overflow:hidden;}
</style>
""", unsafe_allow_html=True)

cfg = load_config()
log = load_log()
DATA_PATH = ROOT / "data" / "Dataset Propely.csv"
MENU_PATH = ROOT / "data" / "menu_overrides.json"

def load_menu():
    items = copy.deepcopy(cfg["items"])
    if MENU_PATH.exists():
        try:
            saved = json.loads(MENU_PATH.read_text(encoding="utf-8"))
            items.update(saved)
        except Exception:
            pass
    return items

if "menu_items" not in st.session_state:
    st.session_state.menu_items = load_menu()
if "waste_upload" not in st.session_state:
    st.session_state.waste_upload = None

@st.cache_resource(show_spinner="Training demand model...")
def fit_demand(exclusions):
    return DemandModel(cfg, censor_aware=True).fit(log, list(exclusions))

@st.cache_resource(show_spinner="Training waste model...")
def fit_waste(records_json):
    frame = pd.read_json(records_json, orient="records")
    return train_best_model(frame)

def get_waste_data():
    uploaded = st.session_state.waste_upload
    if uploaded is not None:
        return load_and_validate(uploaded), "Uploaded CSV"
    if DATA_PATH.exists():
        return load_and_validate(DATA_PATH), "Dataset Propely.csv"
    return None, "No waste dataset loaded"

def money(v):
    return f"₹{v:,.0f}"

# Sidebar: one application control area, not a separate page.
with st.sidebar:
    st.markdown("## 🥗 Smart Canteen")
    st.caption("FOOD WASTE & OPERATIONS HUB")
    st.markdown("---")
    st.markdown("### Data source")
    uploaded = st.file_uploader("Import food-waste CSV", type=["csv"], key="main_csv_upload",
                                help="Expected columns: Date, Meal, Canteen_Section, Food_Category, Waste_Weight_kg, Unit_Price_per_kg, Cost_Loss")
    if uploaded is not None:
        try:
            st.session_state.waste_upload = load_and_validate(pd.read_csv(uploaded))
            st.success(f"Loaded {len(st.session_state.waste_upload):,} rows")
        except Exception as exc:
            st.error(f"CSV validation: {exc}")
    elif st.session_state.waste_upload is not None:
        st.caption("Using the imported dataset for this session.")
    st.markdown("---")
    st.markdown("### Demand planner controls")
    last = log["service_date"].max()
    default_next = last + pd.Timedelta(days=1)
    while default_next.dayofweek == 6:
        default_next += pd.Timedelta(days=1)
    service_date = st.date_input("Next service date", default_next.date())
    day_type = st.selectbox("Day type", ["normal", "exam", "pre_holiday"])
    event_flag = st.checkbox("Campus event")
    rain_flag = st.checkbox("Rain expected")
    promo_flag = st.checkbox("Promotion running")
    penalty_mult = st.slider("Shortage penalty multiplier", 0.0, 4.0, 1.0, 0.25)
    st.caption("Increasing this value makes stock-outs more costly in the preparation recommendation.")

waste_df, data_label = get_waste_data()
hist = waste_df.copy() if waste_df is not None else pd.DataFrame()
if not hist.empty:
    with st.sidebar:
        st.markdown("---")
        st.markdown("### Waste history filter")
        date_min, date_max = hist["Date"].min().date(), hist["Date"].max().date()
        selected_dates = st.date_input("Date range", (date_min, date_max),
                                       min_value=date_min, max_value=date_max)
    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        hist = hist[hist["Date"].between(pd.Timestamp(selected_dates[0]), pd.Timestamp(selected_dates[1]))].copy()

st.markdown("""
<div class="hero">
 <div class="eyebrow">Canteen intelligence · one unified workspace</div>
 <h1>Plan better. Waste less.</h1>
 <p>Manage your menu, forecast preparation, monitor food waste and turn historical records into practical decisions.</p>
</div>
""", unsafe_allow_html=True)

# Compute overview values safely even when the waste dataset has not been imported.
total_waste = float(hist["Waste_Weight_kg"].sum()) if not hist.empty else 0.0
total_loss = float(hist["Cost_Loss"].sum()) if not hist.empty else 0.0
avg_day = float(hist.groupby("Date")["Waste_Weight_kg"].sum().mean()) if not hist.empty else 0.0
exclusions = load_manual_exclusions()
demand_model = fit_demand(tuple(str(d) for d in exclusions))

tabs = st.tabs(["⌂ Dashboard", "▤ Menu Management", "✦ Demand & Prep", "◉ Waste Analytics",
                "◷ Historical Records", "⇩ Reports", "⚙ Data & Settings"])

# DASHBOARD
with tabs[0]:
    st.markdown('<div class="section-head">Operations overview</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtle">A live summary of the imported waste records and the demand-planning model.</div>', unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    a.metric("Food waste", f"{total_waste:,.1f} kg", help="Sum across the selected historical date range")
    b.metric("Estimated waste cost", money(total_loss))
    c.metric("Average waste / day", f"{avg_day:,.1f} kg")
    d.metric("Waste records", f"{len(hist):,}")
    e,f,g = st.columns(3)
    e.metric("Demand training services", f"{demand_model.n_train_:,}")
    f.metric("Sold-out observations", f"{demand_model.n_censored_:,}")
    g.metric("Menu items", f"{len(st.session_state.menu_items):,}")
    if not hist.empty:
        left,right = st.columns([1.55,1])
        daily = hist.groupby("Date",as_index=False)["Waste_Weight_kg"].sum()
        fig = px.area(daily,x="Date",y="Waste_Weight_kg",title="Daily food-waste trend",
                      labels={"Waste_Weight_kg":"Waste (kg)"})
        fig.update_traces(line_color="#16845c",fillcolor="rgba(22,132,92,.13)")
        fig.update_layout(plot_bgcolor="white",paper_bgcolor="white",margin=dict(l=10,r=10,t=55,b=10))
        left.plotly_chart(fig,use_container_width=True)
        cat = hist.groupby("Food_Category",as_index=False)["Waste_Weight_kg"].sum()
        fig2 = px.pie(cat,names="Food_Category",values="Waste_Weight_kg",hole=.62,title="Waste by category")
        fig2.update_layout(margin=dict(l=5,r=5,t=55,b=5),paper_bgcolor="white")
        right.plotly_chart(fig2,use_container_width=True)
        x,y = st.columns(2)
        meal = hist.groupby("Meal",as_index=False)["Waste_Weight_kg"].sum()
        x.plotly_chart(px.bar(meal,x="Meal",y="Waste_Weight_kg",color="Meal",title="Waste by meal",
                              color_discrete_sequence=["#176d4d","#68a88a","#b6d9c7"]),use_container_width=True)
        section = hist.groupby("Canteen_Section",as_index=False)["Cost_Loss"].sum()
        y.plotly_chart(px.bar(section,x="Canteen_Section",y="Cost_Loss",title="Cost loss by section",
                              labels={"Cost_Loss":"Cost loss (₹)"}),use_container_width=True)
    else:
        st.info("Import your food-waste CSV from the sidebar or Data & Settings to activate waste charts and KPIs. Demand planning is available using the bundled service log.")
    st.markdown("#### Next service snapshot")
    forecast_items = [i for i in st.session_state.menu_items if i in cfg["items"]]
    next_rows = pd.DataFrame({"service_date":pd.Timestamp(service_date),"item_id":forecast_items})
    next_rows["meal_slot"] = next_rows["item_id"].map(lambda i:st.session_state.menu_items[i]["meal_slot"])
    next_rows["price_band"] = "promo" if promo_flag else "regular"
    next_rows["event_flag"],next_rows["day_type"],next_rows["rain_flag"] = int(event_flag),day_type,int(rain_flag)
    penalties = {i:st.session_state.menu_items[i]["shortage_penalty"]*penalty_mult for i in next_rows["item_id"]}
    preview_cfg=copy.deepcopy(cfg)
    preview_cfg["items"]={i:st.session_state.menu_items[i] for i in forecast_items}
    preview = recommend(demand_model,next_rows,preview_cfg,penalty_override=penalties)
    st.dataframe(preview[["item_id","mean_demand","recommended_qty","shelf_life_cap","exp_total_cost"]].round(1),
                 use_container_width=True,hide_index=True)

# MENU MANAGEMENT
with tabs[1]:
    st.markdown('<div class="section-head">Menu management</div>',unsafe_allow_html=True)
    st.caption("Create and maintain the menu used by the preparation planner. Changes are saved locally in data/menu_overrides.json.")
    menu = st.session_state.menu_items
    menu_rows = [{"Item":k,"Meal slot":v["meal_slot"],"Price (₹)":v["price"],"Unit cost (₹)":v["unit_cost"],
                  "Salvage (₹)":v["salvage"],"Shortage penalty (₹)":v["shortage_penalty"],
                  "Shelf-life hours":v["shelf_life_hours"],"Max prep quantity":v["max_prep_qty"],
                  "Base demand":v.get("base_demand",0)} for k,v in menu.items()]
    edited = st.data_editor(pd.DataFrame(menu_rows),use_container_width=True,hide_index=True,
        num_rows="fixed",column_config={"Meal slot":st.column_config.SelectboxColumn(options=["breakfast","lunch","snack","dinner"])},
        key="menu_editor")
    if st.button("Save menu edits",type="primary"):
        updated={}
        for _,r in edited.iterrows():
            key=str(r["Item"]).strip()
            if not key: continue
            updated[key]={"meal_slot":str(r["Meal slot"]),"price":float(r["Price (₹)"]),
                "unit_cost":float(r["Unit cost (₹)"]),"salvage":float(r["Salvage (₹)"]),
                "shortage_penalty":float(r["Shortage penalty (₹)"]),
                "shelf_life_hours":float(r["Shelf-life hours"]),
                "max_prep_qty":int(r["Max prep quantity"]),"base_demand":float(r["Base demand"])}
        st.session_state.menu_items=updated
        MENU_PATH.parent.mkdir(parents=True,exist_ok=True)
        MENU_PATH.write_text(json.dumps(updated,indent=2),encoding="utf-8")
        st.success("Menu updated and saved locally. The planner will use the new menu on the next rerun.")
    st.markdown("#### Add a menu item")
    with st.form("add_menu_item"):
        c1,c2,c3,c4 = st.columns(4)
        new_id = c1.text_input("Item ID",placeholder="e.g. paneer_meal")
        new_meal = c2.selectbox("Meal slot",["breakfast","lunch","snack","dinner"])
        new_price = c3.number_input("Selling price (₹)",min_value=0.0,value=50.0)
        new_cost = c4.number_input("Unit cost (₹)",min_value=0.0,value=25.0)
        c5,c6,c7 = st.columns(3)
        new_penalty = c5.number_input("Shortage penalty (₹)",min_value=0.0,value=10.0)
        new_cap = c6.number_input("Shelf-life prep cap",min_value=1,value=100)
        new_base = c7.number_input("Base demand",min_value=0.0,value=40.0)
        add = st.form_submit_button("Add item")
    if add:
        key=new_id.strip().lower().replace(" ","_")
        if not key: st.error("Enter an item ID.")
        elif key in st.session_state.menu_items: st.error("That item ID already exists.")
        else:
            st.session_state.menu_items[key]={"meal_slot":new_meal,"price":new_price,"unit_cost":new_cost,
                "salvage":0.0,"shortage_penalty":new_penalty,"shelf_life_hours":4.0,
                "max_prep_qty":int(new_cap),"base_demand":new_base}
            MENU_PATH.parent.mkdir(parents=True,exist_ok=True)
            MENU_PATH.write_text(json.dumps(st.session_state.menu_items,indent=2),encoding="utf-8")
            st.success(f"Added {key}.")
            st.rerun()
    if menu:
        remove = st.selectbox("Remove menu item",["—"]+list(menu.keys()))
        if st.button("Remove selected item",disabled=remove=="—"):
            supported = [i for i in menu if i in cfg["items"]]
            if remove in cfg["items"] and len(supported)<=1:
                st.error("Keep at least one original model-supported menu item for demand forecasting.")
            elif len(menu)<=1: st.error("At least one menu item is required.")
            else:
                st.session_state.menu_items.pop(remove,None)
                MENU_PATH.write_text(json.dumps(st.session_state.menu_items,indent=2),encoding="utf-8")
                st.success(f"Removed {remove}.")
                st.rerun()
    st.download_button("Export current menu (JSON)",json.dumps(menu,indent=2),file_name="canteen_menu.json",
                       mime="application/json")

# DEMAND & PREPARATION
with tabs[2]:
    st.markdown('<div class="section-head">Demand forecasting & preparation planner</div>',unsafe_allow_html=True)
    st.caption(f"Censor-aware Negative Binomial GLM · trained on {demand_model.n_train_} item-services · {demand_model.n_censored_} sold-out observations treated as lower bounds.")
    forecast_items = [i for i in st.session_state.menu_items if i in cfg["items"]]
    rows = pd.DataFrame({"service_date":pd.Timestamp(service_date),"item_id":forecast_items})
    rows["meal_slot"]=rows["item_id"].map(lambda i:st.session_state.menu_items[i]["meal_slot"])
    rows["price_band"]="promo" if promo_flag else "regular"
    rows["event_flag"],rows["day_type"],rows["rain_flag"]=int(event_flag),day_type,int(rain_flag)
    penalties={i:st.session_state.menu_items[i]["shortage_penalty"]*penalty_mult for i in rows["item_id"]}
    active_cfg=copy.deepcopy(cfg)
    active_cfg["items"]={i:st.session_state.menu_items[i] for i in forecast_items}
    rec=recommend(demand_model,rows,active_cfg,penalty_override=penalties)
    display=rec[["item_id","mean_demand","p10","p90","critical_ratio","shelf_life_cap","recommended_qty",
                 "exp_waste_cost","exp_lost_sales_cost","exp_total_cost","cap_binding"]].copy()
    display.columns=["Menu item","Mean demand","P10","P90","Critical ratio","Shelf-life cap","Recommended prep",
                     "Expected waste cost","Expected shortage cost","Expected total cost","Cap applied"]
    st.dataframe(display.round(2),use_container_width=True,hide_index=True)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=rec["mean_demand"],y=rec["item_id"],mode="markers",
        name="Mean demand",marker=dict(size=10,color="#23865e")))
    for _,r in rec.iterrows():
        fig.add_shape(type="line",x0=r["p10"],x1=r["p90"],y0=r["item_id"],y1=r["item_id"],
                      line=dict(color="#8db9a3",width=8))
    fig.add_trace(go.Scatter(x=rec["recommended_qty"],y=rec["item_id"],mode="markers",
        name="Recommended prep",marker=dict(size=11,symbol="square",color="#d38b3f")))
    fig.update_layout(title="Demand uncertainty and recommended preparation",xaxis_title="Units",
        yaxis_title="",paper_bgcolor="white",plot_bgcolor="white",height=360)
    st.plotly_chart(fig,use_container_width=True)
    st.info("Recommendations are capped by each menu item's shelf-life preparation limit. Model demand uses the historical service log. Newly added menu items appear in Menu Management but need historical sales/service records before they can be forecast.")
    st.markdown("#### Manager override")
    reason=st.text_input("Reason for changing a recommended quantity",placeholder="e.g. college festival announced")
    cols=st.columns(min(3,len(rec)))
    overrides={}
    for idx,r in rec.iterrows():
        with cols[idx%len(cols)]:
            overrides[r["item_id"]]=st.number_input(r["item_id"],min_value=0,
                max_value=int(r["shelf_life_cap"]),value=int(r["recommended_qty"]),key=f"override_{r['item_id']}")
    if st.button("Save manager overrides"):
        changed=[i for i,r in rec.set_index("item_id").iterrows() if overrides[i]!=int(r["recommended_qty"])]
        if not reason.strip(): st.error("Enter a reason before saving.")
        elif not changed: st.info("No changes to save.")
        else:
            for item in changed:
                result=log_override(demand_model,rows[rows["item_id"]==item].iloc[0],overrides[item],
                                    reason,active_cfg,penalty_override=penalties)
                st.success(f"{item}: {result['model_qty']} → {result['override_qty']} · expected cost change ₹{result['expected_cost_delta']:+.2f}")
    if OVERRIDE_LOG.exists():
        with st.expander("Manager override history"):
            st.dataframe(pd.read_csv(OVERRIDE_LOG),use_container_width=True,hide_index=True)
    with st.expander("Model diagnostics and training exclusions"):
        st.dataframe(demand_model.coef_table().round(3),use_container_width=True)
        known_dates=sorted(log["service_date"].dt.date.unique())
        selected_exclusions=st.multiselect("Exclude unusual or closure dates",known_dates,
            default=[d.date() for d in exclusions if d.date() in known_dates])
        if st.button("Save exclusions and retrain"):
            save_manual_exclusions(selected_exclusions,"manager correction in unified app")
            st.cache_resource.clear()
            st.rerun()

# WASTE ANALYTICS
with tabs[3]:
    st.markdown('<div class="section-head">Food waste analytics & ML predictions</div>',unsafe_allow_html=True)
    if hist.empty:
        st.warning("No food-waste dataset is loaded yet. Use Import food-waste CSV in the sidebar or the Data & Settings tab.")
    else:
        k1,k2,k3,k4=st.columns(4)
        k1.metric("Total waste",f"{hist['Waste_Weight_kg'].sum():,.1f} kg")
        k2.metric("Financial loss",money(hist["Cost_Loss"].sum()))
        k3.metric("Highest waste category",str(hist.groupby("Food_Category")["Waste_Weight_kg"].sum().idxmax()))
        k4.metric("Average record",f"{hist['Waste_Weight_kg'].mean():.2f} kg")
        left,right=st.columns(2)
        cat=hist.groupby("Food_Category",as_index=False).agg(Waste_kg=("Waste_Weight_kg","sum"),Cost=("Cost_Loss","sum"))
        left.plotly_chart(px.bar(cat,x="Food_Category",y="Waste_kg",color="Food_Category",title="Waste by food category"),use_container_width=True)
        meal=hist.groupby("Meal",as_index=False)["Waste_Weight_kg"].sum()
        right.plotly_chart(px.pie(meal,names="Meal",values="Waste_Weight_kg",hole=.55,title="Waste by meal"),use_container_width=True)
        x,y=st.columns(2)
        section=hist.groupby("Canteen_Section",as_index=False)["Cost_Loss"].sum()
        x.plotly_chart(px.bar(section,x="Canteen_Section",y="Cost_Loss",title="Cost loss by canteen section"),use_container_width=True)
        trend=hist.groupby(["Date","Meal"],as_index=False)["Waste_Weight_kg"].sum()
        y.plotly_chart(px.line(trend,x="Date",y="Waste_Weight_kg",color="Meal",title="Waste trend by meal"),use_container_width=True)
        st.markdown("#### Train and evaluate waste prediction model")
        if st.button("Train / refresh waste model",type="primary"):
            st.session_state["waste_model_ready"]=True
        if st.session_state.get("waste_model_ready"):
            try:
                model=fit_waste(waste_df.to_json(orient="records",date_format="iso"))
                a,b,c=st.columns(3)
                a.metric("Model",model.model_name)
                b.metric("Validation MAE",f"{model.metrics['MAE (kg)']:.3f} kg")
                c.metric("Validation R²",f"{model.metrics['R²']:.3f}")
                st.dataframe(model.comparison.round(3),use_container_width=True,hide_index=True)
                if model.metrics["R²"]<0.05:
                    st.warning("The current dataset has weak predictive signal. Treat individual waste forecasts as experimental; collect diners, quantity prepared and quantity sold to improve accuracy.")
                p1,p2,p3=st.columns(3)
                pdate=p1.date_input("Prediction date",hist["Date"].max().date()+pd.Timedelta(days=1))
                pmeal=p2.selectbox("Meal",sorted(hist["Meal"].unique()))
                pcat=p3.selectbox("Food category",sorted(hist["Food_Category"].unique()))
                psection=st.selectbox("Canteen section",sorted(hist["Canteen_Section"].unique()))
                price=float(hist[(hist["Meal"]==pmeal)&(hist["Food_Category"]==pcat)]["Unit_Price_per_kg"].median())
                price=st.number_input("Unit price per kg (₹)",min_value=0.0,value=price)
                if st.button("Predict food waste"):
                    request=pd.DataFrame([{"Date":pd.Timestamp(pdate),"Meal":pmeal,"Canteen_Section":psection,
                        "Food_Category":pcat,"Unit_Price_per_kg":price,"Waste_Weight_kg":0.0,"Cost_Loss":0.0}])
                    st.session_state["waste_prediction"]=predict_waste(model,request)
                if "waste_prediction" in st.session_state:
                    result=st.session_state["waste_prediction"]
                    r1,r2=st.columns(2)
                    r1.metric("Predicted waste",f"{result.iloc[0]['Predicted_Waste_kg']:.2f} kg",
                              help=f"P10–P90: {result.iloc[0]['Waste_P10_kg']:.2f}–{result.iloc[0]['Waste_P90_kg']:.2f} kg")
                    r2.metric("Estimated cost loss",money(result.iloc[0]["Predicted_Cost_Loss"]))
                    st.dataframe(result.round(2),use_container_width=True,hide_index=True)
                    st.download_button("Download prediction CSV",result.to_csv(index=False),file_name="waste_prediction.csv")
            except Exception as exc:
                st.error(f"Model training/prediction failed: {exc}")
        st.caption("The waste model predicts kilograms of waste, not customer demand or food preparation quantities. The uploaded dataset does not contain diners, prepared quantities or sales.")

# HISTORY
with tabs[4]:
    st.markdown('<div class="section-head">Historical canteen records</div>',unsafe_allow_html=True)
    if hist.empty:
        st.info("Import the waste CSV to browse and filter historical records.")
    else:
        f1,f2,f3=st.columns(3)
        meal_filter=f1.multiselect("Meal",sorted(hist["Meal"].unique()),default=sorted(hist["Meal"].unique()))
        category_filter=f2.multiselect("Category",sorted(hist["Food_Category"].unique()),default=sorted(hist["Food_Category"].unique()))
        section_filter=f3.multiselect("Section",sorted(hist["Canteen_Section"].unique()),default=sorted(hist["Canteen_Section"].unique()))
        filtered=hist[hist["Meal"].isin(meal_filter)&hist["Food_Category"].isin(category_filter)&hist["Canteen_Section"].isin(section_filter)]
        st.caption(f"Showing {len(filtered):,} of {len(hist):,} records.")
        st.dataframe(filtered.sort_values("Date",ascending=False),use_container_width=True,hide_index=True)
        st.download_button("Download filtered records",filtered.to_csv(index=False),file_name="canteen_history_filtered.csv")
    st.markdown("#### Demand-service history")
    st.dataframe(log.sort_values("service_date",ascending=False),use_container_width=True,hide_index=True)

# REPORTS
with tabs[5]:
    st.markdown('<div class="section-head">Reports & downloads</div>',unsafe_allow_html=True)
    st.write("Export the current records, menu and summaries for review or project documentation.")
    if not hist.empty:
        output=BytesIO()
        with pd.ExcelWriter(output,engine="openpyxl") as writer:
            hist.to_excel(writer,index=False,sheet_name="Waste records")
            hist.groupby("Food_Category",as_index=False).agg(Total_Waste_kg=("Waste_Weight_kg","sum"),
                Cost_Loss=("Cost_Loss","sum")).to_excel(writer,index=False,sheet_name="Category summary")
            hist.groupby("Meal",as_index=False).agg(Total_Waste_kg=("Waste_Weight_kg","sum"),
                Cost_Loss=("Cost_Loss","sum")).to_excel(writer,index=False,sheet_name="Meal summary")
        st.download_button("Download Excel report",output.getvalue(),file_name="smart_canteen_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",type="primary")
        st.download_button("Download waste CSV",hist.to_csv(index=False),file_name="smart_canteen_data.csv")
        summary=f"""SMART CANTEEN FOOD WASTE REPORT
Date range: {hist['Date'].min().date()} to {hist['Date'].max().date()}
Records: {len(hist)}
Total waste: {hist['Waste_Weight_kg'].sum():.2f} kg
Estimated cost loss: ₹{hist['Cost_Loss'].sum():.2f}

Waste by category:
{hist.groupby('Food_Category')['Waste_Weight_kg'].sum().round(2).to_string()}
"""
        st.download_button("Download text summary",summary,file_name="smart_canteen_summary.txt")
    else:
        st.info("Load a waste CSV to enable historical report exports.")
    st.download_button("Download demand log CSV",log.to_csv(index=False),file_name="demand_service_log.csv")
    st.download_button("Download menu JSON",json.dumps(st.session_state.menu_items,indent=2),
                       file_name="canteen_menu.json",mime="application/json")
    if OVERRIDE_LOG.exists():
        st.download_button("Download manager override log",OVERRIDE_LOG.read_text(),file_name="manager_overrides.csv")

# DATA & SETTINGS
with tabs[6]:
    st.markdown('<div class="section-head">Data import & model information</div>',unsafe_allow_html=True)
    st.markdown("#### Food-waste dataset")
    st.write("Upload a CSV with the following fields:")
    st.code("Date, Meal, Canteen_Section, Food_Category, Waste_Weight_kg, Unit_Price_per_kg, Cost_Loss")
    if waste_df is not None:
        st.success(f"{data_label}: {len(waste_df):,} valid rows · {waste_df['Date'].min().date()} to {waste_df['Date'].max().date()}")
        st.dataframe(waste_df.head(12),use_container_width=True,hide_index=True)
    else:
        st.warning("No waste dataset found. Upload Dataset Propely.csv using the sidebar file importer.")
    st.markdown("#### Data quality")
    if waste_df is not None:
        quality=pd.DataFrame({"Check":["Rows","Missing values","Duplicate rows","Negative numeric values"],
            "Result":[len(waste_df),int(waste_df.isna().sum().sum()),int(waste_df.duplicated().sum()),
                      int((waste_df[["Waste_Weight_kg","Unit_Price_per_kg","Cost_Loss"]]<0).sum().sum())]})
        st.dataframe(quality,use_container_width=True,hide_index=True)
    st.markdown("#### About the models")
    st.write("Demand planning: censor-aware Negative Binomial GLM using service-level sales and stock-out observations.")
    st.write("Waste analytics: CatBoost / Random Forest regression compared against a category-median baseline using a chronological holdout.")
    st.warning("The waste dataset has 2,600 records from 11 June to 10 August 2025. It supports waste-weight estimation but does not include diners, prepared quantity, sold quantity, weather or stock-out indicators. The current validation shows weak predictive signal, so predictions should be treated as experimental.")
    st.caption("Menu edits are stored locally in data/menu_overrides.json. Uploaded data and session predictions remain in the current Streamlit session.")

st.markdown("---")
st.caption("Smart Canteen Operations Hub · One integrated interface · Validate model recommendations with fresh canteen records.")
