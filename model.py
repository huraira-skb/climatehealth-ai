"""Weekly population-level case forecasting. Synthetic examples are not clinical evidence."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

DISTRICTS = ("Dhaka", "Chattogram", "Sylhet")
REQUIRED = ("date", "district", "temperature_c", "rainfall_mm", "humidity_pct", "pm25", "cases")
FEATURES = ["temperature_c", "rainfall_mm", "humidity_pct", "pm25", "cases", "cases_roll4",
            "rain_roll4", "week_sin", "week_cos", "district_code"]

def synthetic_data(seed: int = 42) -> pd.DataFrame:
    """Ten years of fictional weekly observations with reproducible seasonal patterns."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-04", "2025-12-29", freq="W-MON")
    rows = []
    for i, district in enumerate(DISTRICTS):
        previous = 25.0
        for t, date in enumerate(dates):
            season = np.sin(2*np.pi*(date.dayofyear-125)/365.25)
            rainfall = max(0, 32 + 40*season + rng.normal(0, 12))
            humidity = np.clip(70+13*season+rng.normal(0, 4), 40, 98)
            temp = 26 + 5*np.sin(2*np.pi*(date.dayofyear-50)/365.25)+rng.normal(0,1.3)
            pm = max(8, 61-26*season+8*i+rng.normal(0,9))
            expected = max(2, 8+0.5*previous+0.30*rainfall+0.18*(humidity-55)+7*i+0.015*t)
            cases = int(rng.poisson(expected))
            rows.append((date,district,temp,rainfall,humidity,pm,cases))
            previous = cases
    return pd.DataFrame(rows, columns=REQUIRED)

def validate(data: pd.DataFrame) -> pd.DataFrame:
    absent = set(REQUIRED)-set(data.columns)
    if absent:
        raise ValueError(f"Missing columns: {sorted(absent)}")
    df = data[list(REQUIRED)].copy()
    df["date"] = pd.to_datetime(df.date, errors="raise")
    df["district"] = df.district.astype("string").str.strip()
    for field in REQUIRED[2:]:
        df[field] = pd.to_numeric(df[field], errors="raise")
    if df.isna().any().any() or not np.isfinite(df[list(REQUIRED[2:])].to_numpy()).all():
        raise ValueError("Missing or non-finite values are not supported.")
    if (df.district == "").any() or df.duplicated(["district", "date"]).any():
        raise ValueError("Districts must be nonempty and district/week rows must be unique.")
    if (df[["cases","rainfall_mm","pm25"]] < 0).any().any() or not df.humidity_pct.between(0,100).all():
        raise ValueError("Nonnegative cases/rainfall/PM2.5 and humidity from 0 to 100 required.")
    df = df.sort_values(["district","date"]).reset_index(drop=True)
    gaps = df.groupby("district")["date"].diff().dropna()
    if not (gaps == pd.Timedelta(days=7)).all():
        raise ValueError("Each district must have consecutive weekly records.")
    if df.groupby("district").size().min() < 52:
        raise ValueError("At least 52 consecutive weeks per district are required.")
    return df

def features(data: pd.DataFrame) -> pd.DataFrame:
    df = validate(data)
    group = df.groupby("district", sort=False)
    df["cases_roll4"] = group.cases.transform(lambda x:x.rolling(4,min_periods=4).mean())
    df["rain_roll4"] = group.rainfall_mm.transform(lambda x:x.rolling(4,min_periods=4).mean())
    week = df.date.dt.isocalendar().week.astype(float)
    df["week_sin"] = np.sin(2*np.pi*week/52.18)
    df["week_cos"] = np.cos(2*np.pi*week/52.18)
    df["district_code"] = pd.Categorical(df.district).codes
    df["target"] = group.cases.shift(-1)
    df["target_date"] = group.date.shift(-1)
    return df.dropna(subset=FEATURES).reset_index(drop=True)

class Forecast:
    def __init__(self, data: pd.DataFrame):
        self.data = validate(data)
        self.frame = features(self.data)
        eligible = self.frame.dropna(subset=["target","target_date"])
        dates = sorted(eligible.target_date.unique())
        cut1,cut2 = dates[int(len(dates)*0.70)],dates[int(len(dates)*0.85)]
        train = eligible[eligible.target_date<cut1]
        valid = eligible[(eligible.target_date>=cut1)&(eligible.target_date<cut2)]
        test = eligible[eligible.target_date>=cut2]
        self.model = HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,random_state=42)
        self.model.fit(train[FEATURES],train.target)
        val_predict = np.maximum(0,self.model.predict(valid[FEATURES]))
        residual = valid.target.to_numpy()-val_predict
        self.lo,self.hi = map(float,np.quantile(residual,[.1,.9]))
        pred = np.maximum(0,self.model.predict(test[FEATURES]))
        self.metrics = {
            "model_mae":round(float(mean_absolute_error(test.target,pred)),2),
            "persistence_mae":round(float(mean_absolute_error(test.target,test.cases)),2),
            "test_rows":len(test),"train_end":str(train.target_date.max().date()),
            "test_start":str(test.target_date.min().date()),
            "test_end":str(test.target_date.max().date()),
            "interval_coverage":round(float(np.mean((test.target>=np.maximum(0,pred+self.lo))&(test.target<=pred+self.hi))),3)
        }
    @property
    def districts(self):
        return sorted(self.data.district.unique().tolist())
    def forecast(self,district:str) -> dict:
        rows = self.frame[self.frame.district==district]
        if rows.empty:
            raise ValueError("Unknown district.")
        last = rows.iloc[[-1]]
        prediction = float(max(0,self.model.predict(last[FEATURES])[0]))
        row = last.iloc[0]
        hist = self.data[self.data.district==district].tail(16)
        return {"district":district,"as_of":str(row.date.date()),
                "week_of":str((row.date+pd.Timedelta(days=7)).date()),
                "estimate":round(prediction,1),"lower":round(max(0,prediction+self.lo),1),
                "upper":round(max(0,prediction+self.hi),1),
                "last_observed":int(row.cases),
                "weather":{"temperature_c":round(float(row.temperature_c),1),
                           "rainfall_mm":round(float(row.rainfall_mm),1),
                           "humidity_pct":round(float(row.humidity_pct),1),
                           "pm25":round(float(row.pm25),1)},
                "history":[{"date":str(r.date.date()),"cases":int(r.cases)} for r in hist.itertuples()],
                "metrics":self.metrics}
