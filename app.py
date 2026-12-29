"""Run: uvicorn app:app --reload"""
import os
from pathlib import Path
from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from model import Forecast, synthetic_data

ROOT = Path(__file__).resolve().parent
@asynccontextmanager
async def lifespan(app):
    path = os.getenv("CLIMATEHEALTH_DATA")
    app.state.demo = not bool(path)
    app.state.forecast = Forecast(pd.read_csv(path) if path else synthetic_data())
    yield

app = FastAPI(title="ClimateHealth AI",version="1.0.0",lifespan=lifespan)
@app.get("/")
def home():
    return FileResponse(ROOT/"index.html")
@app.get("/api/districts")
def districts():
    return {"districts":app.state.forecast.districts,"synthetic":app.state.demo}
@app.get("/api/forecast/{district}")
def forecast(district:str):
    try:
        result=app.state.forecast.forecast(district)
        result["synthetic"]=app.state.demo
        return result
    except ValueError as e:
        raise HTTPException(status_code=404,detail=str(e)) from e
