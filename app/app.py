"""Unified single-page Smart Canteen application. Run: streamlit run app/app.py"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
from io import BytesIO
import pandas as pd
import plotly.express as px
import streamlit as st
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); warnings.filterwarnings("ignore")
from src.common import OVERRIDE_LOG,load_config,load_log,load_manual_exclusions,save_manual_exclusions
from src.forecast import DemandModel
from src.policy import log_override,recommend
from src.waste_model import load_and_validate,train_best_model,predict_waste

st.set_page_config(page_title="Smart Canteen | Food Intelligence",page_icon="🥗",layout="wide",initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:#f5f8f6}.block-container{max-width:1550px;padding-top:1.2rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#103b30,#0d3028)}
[data-testid="stSidebar"] *{color:#f3faf5!important}
[data-testid="stMetric"]{background:white;border:1px solid #e2ebe5;padding:16px;border-radius:15px}
[data-testid="stMetricValue"]{color:#153f31!important;font-weight:800}
.hero{background:linear-gradient(110deg,#103b30,#217a58);padding:25px 30px;border-radius:18px;color:white;margin-bottom:20px}
.hero h1{color:white;margin:4px 0;font-size:2rem}.hero p{color:#d9eee3;margin:0}
.kicker{color:#b8e1cb;font-size:.75rem;letter-spacing:.14em;font-weight:800;text-transform:uppercase}
h2,h3{color:#153f31}.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:650}
</style>
""",unsafe_allow_html=True)

cfg=load_config(); demand_log=load_log()
DATA=ROOT/"data"/"Dataset Propely.csv"; MENU=ROOT/"data"/"menu_catalog.csv"
@st.cache_resource(show_spinner="Training demand model...")
def demand_model(exclusions): return DemandModel(cfg,censor_aware=True).fit(demand_log,list(exclusions))
@st.cache_resource(show_spinner="Training and comparing waste models...")
def waste_model(json_data): return train_best_model(pd.read_json(json_data,orient="records"))
@st.cache_data
def bundled_data(path,mtime): return load_and_validate(path)
def load_menu(df):
    if MENU.exists():
        try:
            x=pd.read_csv(MENU)
            if {"Item_Name","Meal","Food_Category","Unit_Price_per_kg","Active"}.issubset(x.columns): return x
        except Exception: pass
    if df is None: return pd.DataFrame(columns=["Item_Name","Meal","Food_Category","Unit_Price_per_kg","Active"])
    x=df.groupby(["Meal","Food_Category"],as_index=False).Unit_Price_per_kg.median()
    x["Item_Name"]=x.Food_Category+" - "+x.Meal; x["Active"]=True
    return x[["Item_Name","Meal","Food_Category","Unit_Price_per_kg","Active"]]
def save_menu(x): MENU.parent.mkdir(exist_ok=True); x.to_csv(MENU,index=False)
def rupees(x): return f"₹{float(x):,.2f}"

with st.sidebar:
    st.markdown("<div style='font-size:1.65rem;font-weight:800'>🥗 Smart Canteen</div><div style='color:#b8d4c7!important;margin-bottom:16px'>Food Intelligence Platform</div>",unsafe_allow_html=True)
    page=st.radio("WORKSPACE",["Dashboard","Demand Planner","Menu Management","Waste Analytics","Predictions","Historical Data","Reports & Downloads","Settings"],label_visibility="collapsed")
    st.divider()
    upload=st.file_uploader("Upload canteen CSV",type=["csv"])
try:
    if upload is not None: df=load_and_validate(pd.read_csv(upload)); source=f"Uploaded {upload.name}"
    elif DATA.exists(): df=bundled_data(str(DATA),DATA.stat().st_mtime); source="Dataset Propely.csv"
    else: df=None; source="Dataset not found"
    error=None
except Exception as e: df=None; source="Invalid dataset"; error=str(e)
if df is not None:
    lo,hi=df.Date.min().date(),df.Date.max().date()
    with st.sidebar: dates=st.date_input("Analysis period",value=(lo,hi),min_value=lo,max_value=hi)
    hist=df[df.Date.between(pd.Timestamp(dates[0]),pd.Timestamp(dates[1]))].copy() if isinstance(dates,tuple) and len(dates)==2 else df.copy()
else: hist=pd.DataFrame()
st.markdown("<div class='hero'><div class='kicker'>Canteen operations · Decision workspace</div><h1>Waste less. Plan smarter.</h1><p>Plan preparation, manage menus, analyse food waste and forecast outcomes — all in one workspace.</p></div>",unsafe_allow_html=True)
if error: st.error(error)
waste=float(hist.Waste_Weight_kg.sum()) if not hist.empty else 0
loss=float(hist.Cost_Loss.sum()) if not hist.empty else 0
avg=float(hist.groupby("Date").Waste_Weight_kg.sum().mean()) if not hist.empty else 0

if page=="Dashboard":
    st.subheader("Operational overview")
    a,b,c,d=st.columns(4); a.metric("Food waste",f"{waste:,.1f} kg"); b.metric("Estimated cost loss",rupees(loss)); c.metric("Average daily waste",f"{avg:.1f} kg"); d.metric("Records",f"{len(hist):,}")
    if df is None: st.warning("Dataset not found. Put Dataset Propely.csv inside the project's data folder, or upload it in the sidebar. Other workspaces remain available.")
    else:
        l,r=st.columns([1.5,1])
        daily=hist.groupby("Date",as_index=False).Waste_Weight_kg.sum()
        l.plotly_chart(px.area(daily,x="Date",y="Waste_Weight_kg",title="Daily waste trend",color_discrete_sequence=["#197653"]),use_container_width=True)
        r.plotly_chart(px.pie(hist.groupby("Food_Category",as_index=False).Waste_Weight_kg.sum(),names="Food_Category",values="Waste_Weight_kg",hole=.58,title="Waste by category"),use_container_width=True)
        x,y=st.columns(2)
        x.plotly_chart(px.bar(hist.groupby("Meal",as_index=False).Waste_Weight_kg.sum(),x="Meal",y="Waste_Weight_kg",title="Waste by meal",color="Meal"),use_container_width=True)
        y.plotly_chart(px.bar(hist.groupby("Canteen_Section",as_index=False).Cost_Loss.sum(),x="Canteen_Section",y="Cost_Loss",title="Cost loss by section"),use_container_width=True)
    st.caption(f"Data source: {source}")

elif page=="Demand Planner":
    st.subheader("Demand and preparation planner")
    ex=load_manual_exclusions(); model=demand_model(tuple(str(x) for x in ex))
    st.caption(f"Censor-aware negative-binomial model · {model.n_train_} item-services · {model.n_censored_} censored services · {model.n_excluded_} excluded rows")
    a,b,c=st.columns(3); last=demand_log.service_date.max()+pd.Timedelta(days=1)
    if last.dayofweek==6: last+=pd.Timedelta(days=1)
    date=a.date_input("Service date",last.date()); day=b.selectbox("Day type",["normal","exam","pre_holiday"]); penalty=c.slider("Shortage penalty multiplier",0.,4.,1.,.25)
    x,y,z=st.columns(3); event=x.checkbox("Campus event"); rain=y.checkbox("Rain expected"); promo=z.checkbox("Promotion")
    rows=pd.DataFrame({"service_date":pd.Timestamp(date),"item_id":list(cfg["items"])})
    rows["meal_slot"]=rows.item_id.map(lambda i:cfg["items"][i]["meal_slot"]); rows["price_band"]="promo" if promo else "regular"
    rows["event_flag"],rows["day_type"],rows["rain_flag"]=int(event),day,int(rain)
    penalties={i:cfg["items"][i]["shortage_penalty"]*penalty for i in cfg["items"]}
    rec=recommend(model,rows,cfg,penalty_override=penalties)
    show=rec[["item_id","mean_demand","p10","p90","critical_ratio","shelf_life_cap","recommended_qty","exp_waste_cost","exp_lost_sales_cost","exp_total_cost"]].copy()
    show["note"]=["Shelf-life cap applied" if q else "" for q in rec.cap_binding]
    st.dataframe(show.round(2),use_container_width=True,hide_index=True)
    # Separate plotting calls avoid Streamlit displaying matplotlib tick objects.
    chart=px.scatter(rec,x="mean_demand",y="item_id",color="item_id",title="Forecast demand by menu item")
    st.plotly_chart(chart,use_container_width=True)
    st.markdown("#### Manager overrides")
    reason=st.text_input("Reason for override")
    cols=st.columns(3); quantities={}
    for i,row in rec.iterrows():
        with cols[i%3]: quantities[row.item_id]=st.number_input(f"{row.item_id} · cap {int(row.shelf_life_cap)}",0,int(row.shelf_life_cap),int(row.recommended_qty),key=f"qty_{i}")
    if st.button("Save overrides"):
        changed=[i for i,r in rec.set_index("item_id").iterrows() if quantities[i]!=int(r.recommended_qty)]
        if not reason.strip(): st.error("Enter a reason.")
        elif not changed: st.info("No changes to save.")
        else:
            for item in changed:
                out=log_override(model,rows[rows.item_id==item].iloc[0],quantities[item],reason,cfg,penalty_override=penalties)
                st.success(f"{item}: {out['model_qty']} → {out['override_qty']} · expected cost delta {rupees(out['expected_cost_delta'])}")
    if OVERRIDE_LOG.exists():
        with st.expander("Override history"): st.dataframe(pd.read_csv(OVERRIDE_LOG),use_container_width=True,hide_index=True)
    st.markdown("#### Exclude closure / unusual days")
    known=sorted(demand_log.service_date.dt.date.unique())
    chosen=st.multiselect("Dates to exclude",known,default=[v.date() for v in ex if v.date() in known])
    if st.button("Save exclusions and retrain"): save_manual_exclusions(chosen,"manual update"); st.cache_resource.clear(); st.rerun()
    st.info("This original demand workflow uses the project's demonstration demand log. Use verified item-level sales and stock-out records before operational use.")

elif page=="Menu Management":
    st.subheader("Menu management")
    menu=load_menu(df)
    st.write("Add dishes, set meal/category and update reference prices. Changes save to data/menu_catalog.csv.")
    with st.form("new_menu",clear_on_submit=True):
        a,b,c,d=st.columns(4); name=a.text_input("Dish name"); meal=b.selectbox("Meal",["Breakfast","Lunch","Dinner","Snacks"]); category=c.selectbox("Category",["Rice","Meat","Vegetables","Soup","Beverages","Snacks","Other"]); price=d.number_input("Price per kg (₹)",min_value=0.,value=50.)
        add=st.form_submit_button("Add menu item",type="primary")
    if add:
        if not name.strip(): st.error("Enter a dish name.")
        elif menu.Item_Name.astype(str).str.casefold().eq(name.strip().casefold()).any(): st.warning("That item already exists.")
        else:
            menu=pd.concat([menu,pd.DataFrame([{"Item_Name":name.strip(),"Meal":meal,"Food_Category":category,"Unit_Price_per_kg":price,"Active":True}])],ignore_index=True); save_menu(menu); st.success("Menu item added."); st.rerun()
    edited=st.data_editor(menu,use_container_width=True,hide_index=True,num_rows="dynamic",key="menu_editor")
    if st.button("Save menu changes"):
        if edited.Item_Name.astype(str).str.strip().eq("").any() or edited.Item_Name.astype(str).str.casefold().duplicated().any(): st.error("Names must be non-empty and unique.")
        else: save_menu(edited); st.success("Menu saved.")
    if df is not None:
        st.markdown("#### Recorded waste by meal and category")
        st.dataframe(hist.groupby(["Meal","Food_Category"],as_index=False).agg(Waste_kg=("Waste_Weight_kg","sum"),Cost_Loss=("Cost_Loss","sum")).sort_values("Waste_kg",ascending=False),use_container_width=True,hide_index=True)
    st.info("Historical CSV contains food categories, not dish names. Menu items are not falsely matched to category-level records.")

elif page=="Waste Analytics":
    st.subheader("Food waste analytics")
    if df is None: st.warning("Upload your CSV in the sidebar or place it at data/Dataset Propely.csv.")
    else:
        a,b,c,d=st.columns(4); a.metric("Total waste",f"{waste:.1f} kg"); b.metric("Cost loss",rupees(loss)); c.metric("Average record",f"{hist.Waste_Weight_kg.mean():.2f} kg"); d.metric("Days",hist.Date.nunique())
        f1,f2,f3=st.columns(3); meals=f1.multiselect("Meal",sorted(hist.Meal.unique()),default=sorted(hist.Meal.unique())); cats=f2.multiselect("Category",sorted(hist.Food_Category.unique()),default=sorted(hist.Food_Category.unique())); sections=f3.multiselect("Section",sorted(hist.Canteen_Section.unique()),default=sorted(hist.Canteen_Section.unique()))
        data=hist[hist.Meal.isin(meals)&hist.Food_Category.isin(cats)&hist.Canteen_Section.isin(sections)]
        l,r=st.columns(2); l.plotly_chart(px.bar(data.groupby("Food_Category",as_index=False).Waste_Weight_kg.sum(),x="Food_Category",y="Waste_Weight_kg",title="Waste by category"),use_container_width=True); r.plotly_chart(px.bar(data.groupby("Canteen_Section",as_index=False).Cost_Loss.sum(),x="Canteen_Section",y="Cost_Loss",title="Loss by section"),use_container_width=True)
        st.plotly_chart(px.pie(data.groupby("Meal",as_index=False).Waste_Weight_kg.sum(),names="Meal",values="Waste_Weight_kg",hole=.55,title="Waste share by meal"),use_container_width=True)
        st.dataframe(data,use_container_width=True,hide_index=True)

elif page=="Predictions":
    st.subheader("Machine-learning prediction studio")
    if df is None: st.warning("Upload a valid waste dataset to train the model.")
    else:
        try:
            model=waste_model(df.to_json(orient="records",date_format="iso"))
            a,b,c=st.columns(3); a.metric("Model",model.model_name); b.metric("Validation MAE",f"{model.metrics['MAE (kg)']:.3f} kg"); c.metric("Validation R²",f"{model.metrics['R²']:.3f}")
            with st.expander("Compare models"): st.dataframe(model.comparison.round(3),use_container_width=True,hide_index=True); st.caption(f"Category median baseline MAE: {model.baseline_mae:.3f} kg")
            if model.metrics["MAE (kg)"]>=model.baseline_mae*.98 or model.metrics["R²"]<=.05: st.warning("Weak predictive signal: treat these results as experimental, not operational guidance.")
            with st.form("predict_form"):
                a,b,c=st.columns(3); date=a.date_input("Prediction date",df.Date.max().date()+pd.Timedelta(days=1)); meal=b.selectbox("Meal",sorted(df.Meal.unique())); section=c.selectbox("Section",sorted(df.Canteen_Section.unique()))
                d,e=st.columns(2); category=d.selectbox("Food category",sorted(df.Food_Category.unique())); default=float(df[(df.Meal==meal)&(df.Food_Category==category)].Unit_Price_per_kg.median()); price=e.number_input("Unit price/kg (₹)",min_value=0.,value=default)
                run=st.form_submit_button("Predict food waste",type="primary")
            if run:
                row=pd.DataFrame([{"Date":pd.Timestamp(date),"Meal":meal,"Canteen_Section":section,"Food_Category":category,"Unit_Price_per_kg":price,"Waste_Weight_kg":0.,"Cost_Loss":0.}]); st.session_state.prediction=predict_waste(model,row)
            if "prediction" in st.session_state:
                out=st.session_state.prediction; a,b,c=st.columns(3); a.metric("Predicted waste",f"{out.iloc[0].Predicted_Waste_kg:.2f} kg"); b.metric("Estimated loss",rupees(out.iloc[0].Predicted_Cost_Loss)); c.metric("P10–P90",f"{out.iloc[0].Waste_P10_kg:.2f}–{out.iloc[0].Waste_P90_kg:.2f} kg")
                st.dataframe(out,use_container_width=True,hide_index=True); st.download_button("Download prediction",out.to_csv(index=False).encode(),"waste_prediction.csv","text/csv")
            st.info("This model predicts waste weight only. The dataset has no diner counts, prepared/sold quantities or stock-out flags, so it cannot recommend preparation quantities.")
        except Exception as e: st.error(f"Training failed: {e}")

elif page=="Historical Data":
    st.subheader("Historical canteen data")
    if df is None: st.warning("Upload a valid CSV first.")
    else:
        a,b,c=st.columns(3); a.metric("Records",len(hist)); b.metric("Days",hist.Date.nunique()); c.metric("Peak daily waste",f"{hist.groupby('Date').Waste_Weight_kg.sum().max():.2f} kg")
        st.plotly_chart(px.line(hist.groupby(["Date","Meal"],as_index=False).Waste_Weight_kg.sum(),x="Date",y="Waste_Weight_kg",color="Meal",markers=True,title="Waste trend by meal"),use_container_width=True)
        search=st.text_input("Search meal, category or section"); view=hist.copy()
        if search: view=view[view[["Meal","Food_Category","Canteen_Section"]].astype(str).apply(lambda s:s.str.contains(search,case=False,na=False)).any(axis=1)]
        st.dataframe(view.sort_values("Date",ascending=False),use_container_width=True,hide_index=True); st.download_button("Download visible records",view.to_csv(index=False).encode(),"historical_data.csv","text/csv")

elif page=="Reports & Downloads":
    st.subheader("Reports and downloads")
    if df is None: st.warning("Upload a valid dataset first.")
    else:
        a,b=st.columns(2); a.download_button("All records CSV",df.to_csv(index=False).encode(),"canteen_all_data.csv","text/csv",use_container_width=True); b.download_button("Filtered records CSV",hist.to_csv(index=False).encode(),"canteen_filtered_data.csv","text/csv",use_container_width=True)
        output=BytesIO()
        with pd.ExcelWriter(output,engine="openpyxl") as writer:
            df.to_excel(writer,index=False,sheet_name="All Data"); hist.to_excel(writer,index=False,sheet_name="Filtered"); hist.groupby("Food_Category",as_index=False).agg(Waste_kg=("Waste_Weight_kg","sum"),Cost_Loss=("Cost_Loss","sum")).to_excel(writer,index=False,sheet_name="Category Summary")
        st.download_button("Excel management report",output.getvalue(),"smart_canteen_report.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",use_container_width=True)
        summary=f"SMART CANTEEN REPORT\nSource: {source}\nRecords: {len(hist)}\nWaste: {waste:.2f} kg\nCost loss: ₹{loss:.2f}\n\nWaste by category\n{hist.groupby('Food_Category').Waste_Weight_kg.sum().to_string()}"
        st.download_button("Text summary",summary.encode("utf-8"),"canteen_summary.txt","text/plain",use_container_width=True)

elif page=="Settings":
    st.subheader("Settings and data health")
    st.write("Active source:",source)
    if df is not None:
        a,b,c=st.columns(3); a.metric("Rows",len(df)); b.metric("Columns",len(df.columns)); c.metric("Distinct dates",df.Date.nunique())
        st.dataframe(pd.DataFrame({"Column":df.columns,"Type":[str(x) for x in df.dtypes],"Missing":df.isna().sum().values}),use_container_width=True,hide_index=True)
        st.dataframe(df.head(10),use_container_width=True,hide_index=True)
    st.info("Waste model target: Waste_Weight_kg. Chronological holdout is used. Cost loss is recalculated from waste × unit price. Better demand forecasting needs attendance, prepared quantity, sold quantity, menu item and stock-out data.")
st.divider()
st.caption("Smart Canteen Food Waste Planner · Unified single-page workspace · Validate forecasts with fresh canteen records.")
