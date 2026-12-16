from __future__ import annotations
from pathlib import Path
from io import BytesIO, StringIO
import json
import os
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet

from src.waste_model import load_and_validate, train_best_model, predict_waste

ROOT=Path(__file__).resolve().parents[1]
DATA_DIR=ROOT/"data"
DATA=Path(os.getenv("CANTEEN_DATASET", str(DATA_DIR/"food-waste-dataset-from-a-university-canteen.csv")))
def dataset_path():
    if DATA.exists(): return DATA
    candidates=[p for p in DATA_DIR.glob("*.csv") if p.name not in {"canteen_log.csv","_eval_only_true_demand.csv","spot_counts.csv"}]
    if len(candidates)==1: return candidates[0]
    return None
MENU=ROOT/"data"/"menu.json"
DIST=ROOT/"frontend"/"dist"
app=FastAPI(title="Smart Canteen API",version="2.0")
app.add_middleware(CORSMiddleware,allow_origins=["http://localhost:5173","http://127.0.0.1:5173"],allow_credentials=True,allow_methods=["*"],allow_headers=["*"])
_model=None

def records():
    path=dataset_path()
    if path is None:
        raise HTTPException(503,detail="The requested Kaggle dataset is not installed. Run the Kaggle download command in README.md and place its CSV in data/. No synthetic fallback is used.")
    try: return load_and_validate(path)
    except Exception as e: raise HTTPException(422,detail=f"Dataset validation failed: {e}")

def menu_read():
    if MENU.exists():
        try: return json.loads(MENU.read_text(encoding="utf-8"))
        except Exception: pass
    d=records()
    return {str(x).lower().replace(" ","_"):{"name":str(x),"category":str(x),
        "price_per_kg":float(d.loc[d.Food_Category==x,"Unit_Price_per_kg"].median())}
        for x in sorted(d.Food_Category.unique())}

def menu_write(items):
    MENU.parent.mkdir(parents=True,exist_ok=True)
    MENU.write_text(json.dumps(items,indent=2),encoding="utf-8")

class MenuItem(BaseModel):
    key: str | None = None
    name: str
    category: str
    price_per_kg: float

@app.get("/api/health")
def health():
    path=dataset_path()
    return {"status":"ok","dataset_exists":path is not None,"dataset_path":str(path.relative_to(ROOT)) if path else None,
            "dataset_source":"Kaggle: Food Waste Dataset from a University Canteen"}

@app.get("/api/overview")
def overview():
    d=records()
    daily=d.groupby("Date",as_index=False).agg(waste_kg=("Waste_Weight_kg","sum"),cost_loss=("Cost_Loss","sum"))
    category=d.groupby("Food_Category",as_index=False).agg(waste_kg=("Waste_Weight_kg","sum"),cost_loss=("Cost_Loss","sum"))
    meal=d.groupby("Meal",as_index=False).agg(waste_kg=("Waste_Weight_kg","sum"),cost_loss=("Cost_Loss","sum"))
    section=d.groupby("Canteen_Section",as_index=False).agg(waste_kg=("Waste_Weight_kg","sum"),cost_loss=("Cost_Loss","sum"))
    return {"kpis":{"total_waste_kg":round(float(d.Waste_Weight_kg.sum()),2),"total_cost_loss":round(float(d.Cost_Loss.sum()),2),
      "average_record_kg":round(float(d.Waste_Weight_kg.mean()),2),"records":len(d),"days":int(d.Date.nunique())},
      "daily":daily.assign(Date=daily.Date.dt.strftime("%Y-%m-%d")).to_dict("records"),
      "category":category.to_dict("records"),"meal":meal.to_dict("records"),"section":section.to_dict("records"),
      "categories":sorted(d.Food_Category.unique().tolist()),"meals":sorted(d.Meal.unique().tolist()),
      "sections":sorted(d.Canteen_Section.unique().tolist()),"date_min":str(d.Date.min().date()),"date_max":str(d.Date.max().date())}

@app.get("/api/records")
def historical(start:str|None=None,end:str|None=None,meal:str|None=None,category:str|None=None,section:str|None=None):
    d=records()
    if start: d=d[d.Date>=pd.Timestamp(start)]
    if end: d=d[d.Date<=pd.Timestamp(end)]
    if meal: d=d[d.Meal==meal]
    if category: d=d[d.Food_Category==category]
    if section: d=d[d.Canteen_Section==section]
    d=d.copy(); d["Date"]=d.Date.dt.strftime("%Y-%m-%d")
    return {"rows":d.to_dict("records"),"count":len(d)}

@app.get("/api/menu")
def get_menu(): return {"items":menu_read()}

@app.post("/api/menu")
def save_menu(item:MenuItem):
    items=menu_read()
    key=(item.key or item.name).strip().lower().replace(" ","_")
    if not key: raise HTTPException(400,"Menu item name is required")
    items[key]={"name":item.name.strip(),"category":item.category,"price_per_kg":item.price_per_kg}
    menu_write(items)
    return {"items":items}

@app.delete("/api/menu/{key}")
def delete_menu(key:str):
    items=menu_read()
    if key not in items: raise HTTPException(404,"Menu item not found")
    del items[key]; menu_write(items); return {"items":items}

@app.get("/api/export.csv")
def export_csv():
    d=records(); d["Date"]=d.Date.dt.strftime("%Y-%m-%d")
    stream=StringIO(); d.to_csv(stream,index=False)
    return StreamingResponse(iter([stream.getvalue()]),media_type="text/csv",
      headers={"Content-Disposition":"attachment; filename=smart_canteen_report.csv"})

@app.get("/api/export.pdf")
def export_pdf():
    d=records(); overview={"Total waste (kg)":f"{d.Waste_Weight_kg.sum():.2f}",
      "Estimated cost loss":f"INR {d.Cost_Loss.sum():,.2f}","Records":str(len(d)),
      "Date range":f"{d.Date.min().date()} to {d.Date.max().date()}"}
    b=BytesIO(); doc=SimpleDocTemplate(b,pagesize=landscape(A4),rightMargin=28,leftMargin=28,topMargin=28,bottomMargin=28)
    styles=getSampleStyleSheet(); story=[Paragraph("Smart Canteen - Food Waste Report",styles["Title"]),Spacer(1,12)]
    story.append(Table([["Metric","Value"],*overview.items()],style=TableStyle([
      ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#174d3b")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
      ("GRID",(0,0),(-1,-1),.4,colors.HexColor("#ccd8d1")),("PADDING",(0,0),(-1,-1),8)])))
    story += [Spacer(1,18),Paragraph("Waste by food category",styles["Heading2"])]
    agg=d.groupby("Food_Category",as_index=False).agg(Waste_kg=("Waste_Weight_kg","sum"),Cost_Loss=("Cost_Loss","sum"))
    data=[["Category","Waste (kg)","Cost loss (INR)"]]+[[r.Food_Category,f"{r.Waste_kg:.2f}",f"{r.Cost_Loss:.2f}"] for r in agg.itertuples()]
    story.append(Table(data,repeatRows=1,style=TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#174d3b")),
      ("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.4,colors.HexColor("#ccd8d1")),("PADDING",(0,0),(-1,-1),7)])))
    doc.build(story); b.seek(0)
    return StreamingResponse(b,media_type="application/pdf",headers={"Content-Disposition":"attachment; filename=smart_canteen_report.pdf"})

@app.post("/api/model/train")
def train_model():
    global _model
    d=records()
    try:
      _model=train_best_model(d)
      return {"model":_model.model_name,"metrics":_model.metrics,"comparison":_model.comparison.to_dict("records"),
        "warning":"This dataset has no meals-served, quantity-prepared or sales columns. This model estimates waste weight only; treat predictions as experimental."}
    except Exception as e: raise HTTPException(400,str(e))

@app.post("/api/model/predict")
def predict(payload:dict):
    global _model
    if _model is None: raise HTTPException(409,"Train the waste model first.")
    try:
      row=pd.DataFrame([{"Date":payload["Date"],"Meal":payload["Meal"],"Canteen_Section":payload["Canteen_Section"],
        "Food_Category":payload["Food_Category"],"Unit_Price_per_kg":float(payload["Unit_Price_per_kg"]),
        "Waste_Weight_kg":0,"Cost_Loss":0}])
      return predict_waste(_model,row).to_dict("records")[0]
    except Exception as e: raise HTTPException(400,str(e))

# Serve the production React build from the same origin for a single-window deployment.
if DIST.exists():
    app.mount("/assets",StaticFiles(directory=DIST/"assets"),name="assets")

@app.get("/{full_path:path}")
def frontend(full_path:str):
    index=DIST/"index.html"
    if index.exists(): return FileResponse(index)
    raise HTTPException(404,"Frontend is not built. Run npm install and npm run build inside frontend/.")
