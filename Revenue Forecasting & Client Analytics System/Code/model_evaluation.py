#!/usr/bin/env python3
"""
Model Evaluation Script
Performs comprehensive time-series forecasting model evaluation
using SARIMAX, AutoARIMA, ETS, Prophet, and XGBoost models.
"""

# =====================================================
# LIBRARY IMPORTS
# =====================================================
import numpy as np
import pandas as pd
import warnings
import logging
from pathlib import Path

# Time-series forecasting libraries
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Import pmdarima for AutoARIMA
try:
    from pmdarima import auto_arima
    PMDARIMA_AVAILABLE = True
except ImportError:
    print("⚠️ Warning: pmdarima not available. AutoARIMA model will be skipped.")
    PMDARIMA_AVAILABLE = False
    auto_arima = None

# Import Prophet for time-series forecasting
from prophet import Prophet

# Import XGBoost for gradient boosting regression
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    print("⚠️ Warning: xgboost not available. XGBoost model will be skipped.")
    XGBOOST_AVAILABLE = False
    XGBRegressor = None

# Suppress warnings
warnings.filterwarnings("ignore")

# Disable Prophet cmdstan noise
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

# Verify all libraries are available
print("🔍 Verifying all required libraries...")
print(f"   ✅ numpy - OK")
print(f"   ✅ pandas - OK")
print(f"   ✅ statsmodels - OK")
if PMDARIMA_AVAILABLE:
    print(f"   ✅ pmdarima (auto_arima) - OK")
else:
    print(f"   ⚠️ pmdarima (auto_arima) - NOT AVAILABLE")
print(f"   ✅ prophet - OK")
if XGBOOST_AVAILABLE:
    print(f"   ✅ xgboost (XGBRegressor) - OK")
else:
    print(f"   ⚠️ xgboost (XGBRegressor) - NOT AVAILABLE")

print("✅ Library verification complete!\n")

# =====================================================
# 1. CONFIG
# =====================================================
MAIN_CSV     = "FY19_ to_ FY25_ Final.csv"
CLUSTERS_CSV = "client_clusters_with_kmeans_R.csv"

CLIENT_COL   = "Client_Name"
VALUE_COL    = "Amount Billed"
DATE_COL     = "Worked Date"

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


# =====================================================
# 2. HELPER FUNCTIONS
# =====================================================
def mean_absolute_percentage_error(y_true, y_pred):
    """Stable MAPE calculation with division-zero handling."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def rolling_cv(ts, n_splits=5, test_size=3):
    """Efficient rolling CV for time-series."""
    n = len(ts)
    for i in range(n_splits):
        end_train = n - (n_splits - i) * test_size
        if end_train <= test_size:
            continue
        yield ts.iloc[:end_train], ts.iloc[end_train:end_train + test_size]


def evaluate_model_with_cv(ts, model_func):
    """Cross-validation wrapper with safe exception handling."""
    scores = []
    for train, test in rolling_cv(ts):
        try:
            y_true, y_pred = model_func(train, len(test))
            scores.append(mean_absolute_percentage_error(y_true, y_pred))
        except Exception as e:
            print(f"⚠️ CV failed for model: {e}")
    return np.nanmean(scores) if scores else np.nan


# =====================================================
# 3. LOAD DATA
# =====================================================
print("\n📂 Loading datasets...")

if not Path(MAIN_CSV).exists():
    raise FileNotFoundError(f"❌ Main CSV not found: {MAIN_CSV}")

if not Path(CLUSTERS_CSV).exists():
    raise FileNotFoundError(f"❌ Cluster CSV not found: {CLUSTERS_CSV}")

df = pd.read_csv(MAIN_CSV, encoding="latin1")
clusters_df = pd.read_csv(CLUSTERS_CSV)

print(f"✅ Main file: {df.shape}")
print(f"✅ Clusters: {clusters_df.shape}")

df_clustered = df.merge(clusters_df, on=CLIENT_COL, how="inner")
df_clustered = df_clustered.drop_duplicates()

print(f"✅ Merged dataset: {df_clustered.shape}")


# =====================================================
# 4. CLUSTER PROFILE
# =====================================================
cluster_profile = (
    df_clustered.groupby("cluster")
    .agg(
        avg_billed=(VALUE_COL, "mean"),
        total_billed=(VALUE_COL, "sum"),
        n_clients=(CLIENT_COL, "nunique")
    )
    .reset_index()
)

cluster_profile.to_csv(RESULTS_DIR / "cluster_profile_python.csv", index=False)
print("💾 Cluster profile saved → results/cluster_profile_python.csv")


# =====================================================
# 5. MONTHLY REVENUE PER CLUSTER
# =====================================================
df_clustered[DATE_COL] = pd.to_datetime(df_clustered[DATE_COL], errors="coerce")
df_clustered = df_clustered.dropna(subset=[DATE_COL])

cluster_monthly = (
    df_clustered
    .groupby(["cluster", pd.Grouper(key=DATE_COL, freq="MS")])[VALUE_COL]
    .sum()
    .reset_index()
    .rename(columns={VALUE_COL: "revenue", DATE_COL: "month"})
    .sort_values(["cluster", "month"])
)

print("📅 Monthly revenue computed.")


# =====================================================
# 6. BASIC MODELS
# =====================================================
def evaluate_sarimax_basic(cluster_df):
    try:
        ts = cluster_df.set_index("month")["revenue"].asfreq("MS").fillna(0)
        if len(ts) < 24:
            return {"model": "SARIMAX", "mape": np.nan, "train_points": 0, "test_points": 0}

        h = int(max(1, len(ts) * 0.2))
        train, test = ts[:-h], ts[-h:]

        model = SARIMAX(
            train,
            order=(1,1,1),
            seasonal_order=(1,1,1,12),
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        res = model.fit(method="lbfgs", disp=False)
        fc = res.forecast(h)

        return {
            "model": "SARIMAX",
            "train_points": len(train),
            "test_points": len(test),
            "mape": mean_absolute_percentage_error(test, fc)
        }
    except Exception as e:
        print(f"⚠️ SARIMAX failed: {e}")
        return {"model": "SARIMAX", "mape": np.nan, "train_points": 0, "test_points": 0}


def evaluate_prophet_basic(cluster_df):
    try:
        dfp = cluster_df.rename(columns={"month": "ds", "revenue": "y"})[["ds", "y"]]
        if len(dfp) < 24:
            return {"model": "Prophet", "mape": np.nan, "train_points": 0, "test_points": 0}

        h = int(max(1, len(dfp) * 0.2))
        train = dfp.iloc[:-h]
        test  = dfp.iloc[-h:]

        m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        m.fit(train)

        future = m.make_future_dataframe(periods=h, freq="MS")
        fc = m.predict(future).tail(h)

        return {
            "model": "Prophet",
            "train_points": len(train),
            "test_points": len(test),
            "mape": mean_absolute_percentage_error(test["y"], fc["yhat"])
        }

    except Exception as e:
        print(f"⚠️ Prophet failed: {e}")
        return {"model": "Prophet", "mape": np.nan, "train_points": 0, "test_points": 0}


# =====================================================
# 7. ADVANCED MODELS
# =====================================================
def sarimax_model(train, h):
    model = SARIMAX(train, order=(1,1,1), seasonal_order=(0,0,0,12))
    res = model.fit(method="lbfgs", disp=False)
    return train[-h:], res.forecast(h)


def auto_arima_model(train, h):
    if not PMDARIMA_AVAILABLE:
        raise ImportError("pmdarima is not available")
    model = auto_arima(train, seasonal=False, stepwise=True, suppress_warnings=True)
    return train[-h:], model.predict(h)


def ets_model(train, h):
    model = ExponentialSmoothing(train, trend="add").fit()
    return train[-h:], model.forecast(h)


def prophet_model(train, h):
    dfp = pd.DataFrame({"ds": train.index, "y": train.values})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False)
    m.fit(dfp)
    future = m.make_future_dataframe(periods=h, freq="MS")
    fc = m.predict(future)
    return train[-h:], fc["yhat"].tail(h).values


def xgb_model(train, h):
    if not XGBOOST_AVAILABLE:
        raise ImportError("xgboost is not available")
    df = pd.DataFrame({"y": train.values})
    df["lag1"] = df["y"].shift(1)
    df["lag2"] = df["y"].shift(2)
    df["lag3"] = df["y"].shift(3)
    df.dropna(inplace=True)

    X, y = df[["lag1", "lag2", "lag3"]], df["y"]

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4
    )
    model.fit(X, y)

    preds = []
    prev_lags = [train.values[-1], train.values[-2], train.values[-3]]

    for _ in range(h):
        x = np.array(prev_lags).reshape(1, -1)
        pred = model.predict(x)[0]
        preds.append(pred)
        prev_lags = [pred, prev_lags[0], prev_lags[1]]

    return train[-h:], preds


def ensemble_predictions(models):
    return np.nanmean(np.array(models), axis=0)


# =====================================================
# 8. RUN ALL MODELS
# =====================================================
all_basic_results = []
all_advanced_results = []
all_forecasts = []

for cluster_id, cdf in cluster_monthly.groupby("cluster"):
    print(f"\n🚀 Processing cluster {cluster_id}...")

    ts = cdf.set_index("month")["revenue"].asfreq("MS").fillna(0)

    # Basic
    basic_sarima   = evaluate_sarimax_basic(cdf)
    basic_prophet  = evaluate_prophet_basic(cdf)
    basic_sarima["cluster"] = cluster_id
    basic_prophet["cluster"] = cluster_id
    all_basic_results += [basic_sarima, basic_prophet]

    # Advanced CV
    print("   ⏳ Cross-validating models...")
    model_scores = {
        "SARIMAX_Adv":  evaluate_model_with_cv(ts, sarimax_model),
        "ETS":          evaluate_model_with_cv(ts, ets_model),
        "Prophet_Adv":  evaluate_model_with_cv(ts, prophet_model),
    }
    
    # Add AutoARIMA if available
    if PMDARIMA_AVAILABLE:
        model_scores["AutoARIMA"] = evaluate_model_with_cv(ts, auto_arima_model)
    
    # Add XGBoost if available
    if XGBOOST_AVAILABLE:
        model_scores["XGBoost"] = evaluate_model_with_cv(ts, xgb_model)

    ranking = pd.DataFrame(model_scores.items(), columns=["model", "mape"]).sort_values("mape")
    ranking["cluster"] = cluster_id
    all_advanced_results.append(ranking)

    best_model = ranking.iloc[0]["model"]
    print(f"   ✅ Best model → {best_model} (MAPE: {ranking.iloc[0]['mape']:.2f}%)")

    # Final forecast
    h = 12
    print("   📈 Generating 12-month forecast...")

    preds = {
        "SARIMAX_Adv": sarimax_model(ts, h)[1],
        "ETS":         ets_model(ts, h)[1],
        "Prophet_Adv": prophet_model(ts, h)[1],
    }
    
    # Add AutoARIMA if available
    if PMDARIMA_AVAILABLE:
        try:
            preds["AutoARIMA"] = auto_arima_model(ts, h)[1]
        except Exception as e:
            print(f"   ⚠️ AutoARIMA forecast failed: {e}")
    
    # Add XGBoost if available
    if XGBOOST_AVAILABLE:
        try:
            preds["XGBoost"] = xgb_model(ts, h)[1]
        except Exception as e:
            print(f"   ⚠️ XGBoost forecast failed: {e}")

    top3 = ranking["model"].head(3).tolist()
    ensemble = ensemble_predictions([preds[m] for m in top3])

    future_months = pd.date_range(ts.index[-1] + pd.offsets.MonthBegin(), periods=h, freq="MS")

    df_fc = pd.DataFrame({
        "cluster": cluster_id,
        "month": future_months,
        **preds,
        "Ensemble_Top3": ensemble
    })

    all_forecasts.append(df_fc)


# =====================================================
# 9. SAVE OUTPUTS
# =====================================================
print("\n💾 Saving results...")

pd.DataFrame(all_basic_results).to_csv(RESULTS_DIR / "cluster_basic_model_results.csv", index=False)
print("   ✔ basic models → cluster_basic_model_results.csv")

pd.concat(all_advanced_results).to_csv(RESULTS_DIR / "cluster_advanced_model_results.csv", index=False)
print("   ✔ advanced models → cluster_advanced_model_results.csv")

pd.concat(all_forecasts).to_csv(RESULTS_DIR / "cluster_12_month_forecasts.csv", index=False)
print("   ✔ forecasts → cluster_12_month_forecasts.csv")

print("\n==================================================")
print("🎉 ALL MODELS COMPLETE — Improved & Optimized")
print("==================================================")
