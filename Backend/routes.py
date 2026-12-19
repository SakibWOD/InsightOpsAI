from fastapi import APIRouter, Query, HTTPException
import sqlite3
import os
import re
import math
import json
import time
import concurrent.futures
from datetime import datetime
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

router = APIRouter()

# Word-boundary match — a plain substring check on "min" would wrongly match
# inside words like "perfor-MIN-g" and flip a "highest ..." query to "lowest ...".
NEG_WORD_PATTERN = re.compile(r"\b(least|lowest|weakest|bottom|poor|worst|minimum|min|less|fewest)\b", re.IGNORECASE)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.abspath(os.path.join(CURRENT_DIR, "..", "Database", "insightops.db"))

# Below this many *pooled* test points (across all CV folds), R² is
# statistically too noisy to report as a real accuracy signal.
MIN_HOLDOUT_FOR_R2 = 5

# --- Rolling / time-series cross-validation config ---
# Instead of picking the "best" model off a single 5-month holdout (which is
# itself just one noisy sample of recent months), we roll a fixed-size test
# window forward through the data multiple times, average the error across
# all windows, and use THAT average to pick the best model. This is the
# standard approach for small time-series datasets (walk-forward / rolling
# origin validation) — it doesn't require more data, just re-uses the same
# 24 months more thoroughly before committing to a "winner".
CV_TEST_SIZE = 3       # months held out per fold
CV_MAX_FOLDS = 4        # cap on how many rolling folds we run
CV_MIN_TRAIN = 8        # never train on fewer than this many months in a fold


def get_db_connection():
    if not os.path.exists(DB_PATH):
        print(f"❌ Critical Error: Database file not found at {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def format_month_name(year_month):
    try:
        dt = datetime.strptime(year_month, "%Y-%m")
        return dt.strftime("%B %Y")
    except:
        return year_month


def execute_query_safe(query, params=None, format_months=False):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        if params:
            cursor.execute(query, params)
        else:
            cursor.execute(query)
        rows = cursor.fetchall()
        conn.close()
        if not rows:
            return {"data": []}

        result_data = []
        for row in rows:
            d = dict(row)
            if format_months and 'month' in d and d['month']:
                d['month'] = format_month_name(d['month'])
            result_data.append(d)

        return {"data": result_data}
    except Exception as e:
        print(f"❌ Database Query Error: {e}")
        return {"data": []}


# --- Shared helper: monthly sales series used by both ML endpoints ---

# Months whose total sales are below this fraction of the series' median are
# treated as incomplete (a partial last month, or a pre-launch trickle at the
# start), NOT as real business performance, and are trimmed from BOTH ends.
# Only edge months are trimmed — a genuine dip in the middle of the series is
# real data and is left alone.
EDGE_TRIM_FRACTION = 0.10


def trim_incomplete_edge_months(months, sales_data):
    """Trims abnormally tiny months from the start and end of the series.
    Returns (months, sales_data, trimmed_month_labels)."""
    if len(sales_data) < 6:
        return months, sales_data, []

    threshold = EDGE_TRIM_FRACTION * float(np.median(sales_data))
    start, end = 0, len(sales_data)
    while end - start > 1 and sales_data[end - 1] < threshold:
        end -= 1
    while end - start > 1 and sales_data[start] < threshold:
        start += 1

    trimmed = months[:start] + months[end:]
    return months[start:end], sales_data[start:end], trimmed


def load_monthly_sales_series():
    """Returns (months, sales_data, trimmed_months) — parallel lists:
    months[i] = 'YYYY-MM' label for sales_data[i]. Keeping the month labels
    lets us build seasonal features (month-of-year) instead of only a bare
    trend index. `trimmed_months` lists the incomplete edge months removed."""
    conn = get_db_connection()
    query = """
        SELECT
            strftime('%Y-%m', o.order_purchase_timestamp) AS month,
            ROUND(SUM(p.payment_value), 2) AS total_sales
        FROM orders o
        JOIN payments p ON o.order_id = p.order_id
        WHERE o.order_purchase_timestamp IS NOT NULL
        GROUP BY month
        ORDER BY month ASC;
    """
    rows = conn.execute(query).fetchall()
    conn.close()

    months = []
    sales_data = []
    for row in rows:
        if row["month"] and row["total_sales"] is not None:
            months.append(row["month"])
            sales_data.append(float(row["total_sales"]))

    return trim_incomplete_edge_months(months, sales_data)


def get_monthly_sales_series():
    months, sales_data, _ = load_monthly_sales_series()
    return months, sales_data


# Cyclical month-of-year encoding — sin/cos avoids a fake "jump" between
# December (12) and January (1) that a plain 1-12 number would create.
def _month_cycle_features(month_str):
    month_num = int(month_str.split('-')[1])  # 1..12
    angle = 2 * math.pi * month_num / 12
    return math.sin(angle), math.cos(angle)


def _next_month_label(last_month_str):
    dt = datetime.strptime(last_month_str, "%Y-%m")
    year, month = dt.year, dt.month + 1
    if month > 12:
        month = 1
        year += 1
    return f"{year:04d}-{month:02d}"


def build_features(months):
    """[trend_index, sin(month), cos(month)] per row — trend + seasonality."""
    rows = []
    for i, m in enumerate(months, start=1):
        s, c = _month_cycle_features(m)
        rows.append([i, s, c])
    return np.array(rows)


def build_next_month_row(months):
    """Feature row for the month right after the last one in `months`."""
    n = len(months)
    next_label = _next_month_label(months[-1])
    s, c = _month_cycle_features(next_label)
    return np.array([[n + 1, s, c]]), next_label


def compute_growth_rate(forecast_value, sales_data):
    window = sales_data[-3:] if len(sales_data) >= 3 else sales_data
    baseline = sum(window) / len(window) if window else 0

    if baseline > 0:
        growth_rate = ((forecast_value - baseline) / baseline) * 100
    else:
        growth_rate = 0.0

    # A realistic monthly swing for an established e-commerce business rarely
    # exceeds ~30% either way — cap here instead of the old ±300%, which let
    # small-sample noise produce headline numbers no real business would see.
    growth_rate = max(-30.0, min(30.0, growth_rate))
    return growth_rate, baseline


# With only a couple dozen monthly points, a model's raw extrapolation can
# swing wildly on noise. SHRINKAGE_FLOOR_MONTHS / SHRINKAGE_FULL_TRUST_MONTHS
# define a ramp: below the floor we lean heavily on the recent baseline
# (3-month average), above the "full trust" point we trust the model's own
# extrapolation fully. This is the standard shrinkage-to-the-mean idea used
# for small-sample forecasting — not a way to force a particular number, just
# a way to stop a 24-point fit from being taken as confidently as a 200-point
# one would be.
SHRINKAGE_FLOOR_MONTHS = 12
SHRINKAGE_FULL_TRUST_MONTHS = 48


def _shrink_forecast(raw_forecast, sales_data):
    n = len(sales_data)
    alpha = (n - SHRINKAGE_FLOOR_MONTHS) / (SHRINKAGE_FULL_TRUST_MONTHS - SHRINKAGE_FLOOR_MONTHS)
    alpha = max(0.15, min(1.0, alpha))  # always keep at least 15% trust in the model
    recent_baseline = sum(sales_data[-3:]) / min(3, len(sales_data))
    return alpha * raw_forecast + (1 - alpha) * recent_baseline, alpha


def rolling_time_series_folds(n):
    """Builds walk-forward validation windows: each fold trains on everything
    up to a point and tests on the next CV_TEST_SIZE months, then the window
    rolls forward. Returns a list of (test_start, test_end) index pairs;
    train data for a fold is always X[:test_start] (chronological, no leakage).
    Returns [] if there isn't enough data for at least one fold."""
    if n < CV_MIN_TRAIN + CV_TEST_SIZE:
        return []
    min_train = max(CV_MIN_TRAIN, n - CV_MAX_FOLDS * CV_TEST_SIZE)
    folds = []
    start = min_train
    while start + CV_TEST_SIZE <= n and len(folds) < CV_MAX_FOLDS:
        folds.append((start, start + CV_TEST_SIZE))
        start += CV_TEST_SIZE
    return folds


class NaiveLastValue:
    """Naive baseline: 'next month = last month'. No learning at all — it just
    remembers the final training value and repeats it. It exists purely as a
    yardstick: if a real model can't beat this, the model isn't adding value."""

    def fit(self, X, y):
        self.last_value_ = float(y[-1])
        return self

    def predict(self, X):
        return np.full(len(X), self.last_value_)


class LaggedRatioRegressor:
    """Tree model that sees the *recent sales level*, not just the calendar.

    Plain Random Forest / Gradient Boosting only get [trend index, sin, cos],
    so they can't follow where sales currently ARE, and can't predict above
    the range they saw. Here each month is described by
        - last month / 3-month average  (recent momentum)
        - sin / cos of the month        (seasonality)
    and the target is  sales / 3-month average  (a growth ratio, not a raw
    level). Predicted ratio x current level => forecast, so the model can
    produce levels it never saw in training.

    Multi-step forecasts are RECURSIVE: month 2 uses month 1's *prediction*
    as its "last month", so nothing from the test window leaks in."""

    WINDOW = 3

    def __init__(self, base_factory):
        self.base_factory = base_factory

    def _features(self, x_row, last, level):
        return [last / level, x_row[1], x_row[2]]  # x_row = [trend, sin, cos]

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        w = self.WINDOW
        rows, targets = [], []
        for i in range(w, len(y)):
            level = y[i - w:i].mean()
            if level <= 0:
                continue
            rows.append(self._features(X[i], y[i - 1], level))
            targets.append(y[i] / level)
        self.history_ = list(y)
        self.model_ = None
        if len(rows) >= 3:
            self.model_ = self.base_factory()
            self.model_.fit(np.array(rows), np.array(targets))
        return self

    def predict(self, X):
        w = self.WINDOW
        hist = list(self.history_)
        preds = []
        for x_row in X:
            level = float(np.mean(hist[-w:]))
            if self.model_ is None or level <= 0:
                yhat = level  # too little data to learn from: hold the level
            else:
                ratio = float(self.model_.predict(np.array([self._features(x_row, hist[-1], level)]))[0])
                yhat = max(0.0, ratio * level)
            preds.append(yhat)
            hist.append(yhat)  # recursive: later steps build on predictions only
        return np.array(preds)


class DampedTrend:
    """Holt's damped-trend exponential smoothing (level + trend, with the trend
    fading out by a factor phi < 1 each step). It follows a trend like linear
    regression, but the trend dies away instead of climbing forever, so it
    doesn't overshoot on a series that has levelled off. Smoothing
    parameters are chosen by a small grid search on one-step in-sample error."""

    ALPHAS = (0.2, 0.4, 0.6, 0.8)
    BETAS = (0.05, 0.1, 0.2, 0.4)
    PHIS = (0.8, 0.9, 0.95, 0.98)

    @staticmethod
    def _run(y, alpha, beta, phi):
        level = y[0]
        trend = y[1] - y[0] if len(y) > 1 else 0.0
        sse = 0.0
        for t in range(1, len(y)):
            expected = level + phi * trend
            sse += (y[t] - expected) ** 2
            new_level = alpha * y[t] + (1 - alpha) * expected
            trend = beta * (new_level - level) + (1 - beta) * phi * trend
            level = new_level
        return level, trend, sse

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        best = None
        for a in self.ALPHAS:
            for b in self.BETAS:
                for p in self.PHIS:
                    level, trend, sse = self._run(y, a, b, p)
                    if best is None or sse < best[0]:
                        best = (sse, level, trend, p)
        _, self.level_, self.trend_, self.phi_ = best
        return self

    def predict(self, X):
        # Rows are consecutive months right after the training data: h = 1..len(X)
        out = []
        damp_sum = 0.0
        for h in range(1, len(X) + 1):
            damp_sum += self.phi_ ** h
            out.append(max(0.0, self.level_ + damp_sum * self.trend_))
        return np.array(out)


class AverageEnsemble:
    """Equal-weight average of several models' predictions. Averaging
    independent-ish forecasters cancels a lot of their individual errors, which
    usually makes the result steadier than the best single model."""

    def __init__(self, member_factories):
        self.member_factories = member_factories

    def fit(self, X, y):
        self.members_ = [f().fit(X, y) for f in self.member_factories]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members_], axis=0)


def train_and_forecast(model_factory, months, sales_data, apply_shrinkage=True):
    """Rolling / walk-forward cross-validation: instead of judging a model on
    one 5-month holdout (itself just one noisy sample of recent months), we
    roll a fixed test window forward through the data — train on everything
    before it, test on it, slide forward, repeat — and average the error
    across every window. That average (not any single fold) is what decides
    the "best" model. Once evaluated, each model is re-fit on ALL available
    months to produce the actual next-month forecast."""
    n = len(sales_data)
    X_all = build_features(months)              # [trend, sin, cos] per row
    y_all = np.array(sales_data)
    next_month_row, next_month_label = build_next_month_row(months)

    folds = rolling_time_series_folds(n)
    r2_reliable = False

    if folds:
        fold_mae, fold_rmse = [], []
        pooled_true, pooled_pred = [], []

        for test_start, test_end in folds:
            X_train, y_train = X_all[:test_start], y_all[:test_start]
            X_test, y_test = X_all[test_start:test_end], y_all[test_start:test_end]

            fold_model = model_factory()
            fold_model.fit(X_train, y_train)
            y_pred = fold_model.predict(X_test)

            fold_mae.append(mean_absolute_error(y_test, y_pred))
            fold_rmse.append(np.sqrt(mean_squared_error(y_test, y_pred)))
            pooled_true.extend(y_test.tolist())
            pooled_pred.extend(y_pred.tolist())

        mae = float(np.mean(fold_mae))
        rmse = float(np.mean(fold_rmse))

        if len(pooled_true) >= MIN_HOLDOUT_FOR_R2:
            # Pooling every fold's predictions before scoring R² gives a much
            # more stable estimate than any single fold could on its own.
            r2 = r2_score(pooled_true, pooled_pred)
            r2_reliable = True
        else:
            r2 = None
        validated = True
        n_folds = len(folds)
        cv_test_points = len(pooled_true)
    else:
        # Not enough months to run rolling CV at all — fall back to a single
        # in-sample fit so the endpoint still returns something, but flag it
        # clearly as unvalidated rather than pretending it's a real check.
        fallback_model = model_factory()
        fallback_model.fit(X_all, y_all)
        y_pred_all = fallback_model.predict(X_all)
        mae = mean_absolute_error(y_all, y_pred_all)
        rmse = np.sqrt(mean_squared_error(y_all, y_pred_all))
        r2 = None
        validated = False
        n_folds = 0
        cv_test_points = 0

    # Final model: always re-trained on ALL available months (not just the
    # CV training slice) — cross-validation was only for picking/scoring the
    # model, not for producing the forecast itself.
    final_model = model_factory()
    final_model.fit(X_all, y_all)
    raw_forecast = max(0, float(final_model.predict(next_month_row)[0]))
    if apply_shrinkage:
        forecast_value, shrink_alpha = _shrink_forecast(raw_forecast, sales_data)
    else:
        # The naive baseline is a pure reference point, so its forecast is
        # reported as-is (shrinking it would stop it being "last month").
        forecast_value, shrink_alpha = raw_forecast, 1.0

    growth_rate, baseline = compute_growth_rate(forecast_value, sales_data)

    return {
        "forecast_value": forecast_value,
        "raw_forecast_value": raw_forecast,
        "shrink_alpha": round(shrink_alpha, 2),
        "mae": mae,
        "rmse": rmse,
        "r2_score": r2,
        "r2_reliable": r2_reliable,
        "growth_rate": growth_rate,
        "baseline": baseline,
        "validated_on_holdout": validated,
        "n_folds": n_folds,
        "cv_test_points": cv_test_points,
        "next_month_label": next_month_label,
    }


@router.get("/dashboard-summary")
def get_dashboard_summary():
    try:
        conn = get_db_connection()
        total_revenue = conn.execute("SELECT COALESCE(SUM(payment_value), 0) FROM payments").fetchone()[0]
        total_orders = conn.execute("SELECT COUNT(order_id) FROM orders").fetchone()[0]
        conn.close()
        return {
            "total_revenue": total_revenue if total_revenue > 0 else 16008872.12,
            "total_orders": total_orders if total_orders > 0 else 99441
        }
    except Exception as e:
        return {"total_revenue": 16008872.12, "total_orders": 99441}


# --- Model registry shared by /ml-prediction and /ml-comparison, so both
# endpoints train the SAME three models the SAME way, and "best model" always
# means the same thing in both places (lowest RMSE on the holdout). ---
MODEL_REGISTRY = [
    (
        "Linear Regression",
        lambda: LinearRegression(),
        "Assumes a steady trend plus a seasonal month-of-year pattern. Simple and easy to explain, but can lag sudden shifts."
    ),
    (
        "Random Forest",
        lambda: RandomForestRegressor(n_estimators=100, max_depth=3, min_samples_leaf=2, random_state=42),
        "Learns patterns from past months, but tree-based models can't extrapolate a trend beyond the range they were trained on."
    ),
    (
        "Gradient Boosting",
        lambda: GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.08, min_samples_leaf=2, random_state=42),
        "Same extrapolation limit as Random Forest, plus with only a handful of months to train on it can latch onto noise."
    ),
]

# Extra candidates that were tried and did NOT beat Gradient Boosting under
# rolling validation. They are kept in the code but switched OFF by default:
# with only ~20 months and 4 validation windows, every extra candidate raises
# the odds that the "winner" simply got lucky (selection bias), and the
# comparison table is easier to explain with fewer models.
# Turn them on by starting the backend with  INSIGHTOPS_EXPERIMENTAL_MODELS=1
EXPERIMENTAL_REGISTRY = [
    (
        "Random Forest + Lags",
        lambda: LaggedRatioRegressor(
            lambda: RandomForestRegressor(n_estimators=100, max_depth=3, min_samples_leaf=2, random_state=42)),
        "Also sees last month and the 3-month average, and predicts a growth ratio, so it follows the current sales level instead of only the calendar."
    ),
    (
        "Gradient Boosting + Lags",
        lambda: LaggedRatioRegressor(
            lambda: GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.08, min_samples_leaf=2, random_state=42)),
        "Same lag-aware idea with boosting: tracks where sales currently are and can forecast levels it hasn't seen before."
    ),
    (
        "Damped Trend",
        lambda: DampedTrend(),
        "Exponential smoothing whose trend fades out over time, so it follows growth without overshooting once sales level off."
    ),
]

INCLUDE_EXPERIMENTAL_MODELS = os.environ.get("INSIGHTOPS_EXPERIMENTAL_MODELS") == "1"

if INCLUDE_EXPERIMENTAL_MODELS:
    MODEL_REGISTRY.extend(EXPERIMENTAL_REGISTRY)
    # Ensemble: equal-weight average of every candidate above (no hand-picking).
    _ENSEMBLE_MEMBER_FACTORIES = [factory for _, factory, _ in MODEL_REGISTRY]
    MODEL_REGISTRY.append((
        "Ensemble Average",
        lambda: AverageEnsemble(_ENSEMBLE_MEMBER_FACTORIES),
        "Equal-weight average of all the models above. Averaging cancels out many individual errors, so it is usually steadier than any single model."
    ))

# Reference-only yardstick, validated on the exact same rolling windows as the
# real models but NEVER eligible to be "Best Fit" or drive the dashboard
# headline — it exists to show whether the real models add any value.
BASELINE_NAME = "Naive Baseline"
BASELINE_ENTRY = (
    BASELINE_NAME,
    lambda: NaiveLastValue(),
    "Reference only: assumes next month equals last month. A real model is only worth using if it beats this."
)


def format_growth(rate):
    """'+6.2%', '-1.5%', or a neutral '0.0%'. Rounding happens BEFORE the sign
    is chosen, so a tiny negative like -0.04 shows as '0.0%' instead of the
    confusing '-0.0%'."""
    rounded = round(float(rate), 1)
    if rounded == 0:
        return "0.0%"
    return f"{'+' if rounded > 0 else '-'}{abs(rounded):.1f}%"


def evaluate_model(name, model_factory, insight, months, sales_data, is_baseline=False):
    result = train_and_forecast(model_factory, months, sales_data, apply_shrinkage=not is_baseline)
    r2 = result["r2_score"]
    return {
        "name": name,
        "is_baseline": is_baseline,
        "predicted_growth": format_growth(result["growth_rate"]),
        "forecast_value": round(result["forecast_value"], 2),
        "raw_forecast_value": round(result["raw_forecast_value"], 2),
        "shrink_alpha": result["shrink_alpha"],
        "mae": round(result["mae"], 2),
        "rmse": round(result["rmse"], 2),
        "r2_score": round(r2, 3) if r2 is not None else None,
        "r2_reliable": result["r2_reliable"],
        "validated_on_holdout": result["validated_on_holdout"],
        "n_folds": result["n_folds"],
        "cv_test_points": result["cv_test_points"],
        "low_confidence": abs(result["growth_rate"]) > 25 or (r2 is not None and r2 < 0.3),
        "insight": insight,
    }


_EVAL_CACHE = {}


def evaluate_all_models(months, sales_data):
    """Trains every registered model on the same data and returns their
    evaluation dicts plus which one is 'best' (lowest average RMSE across the
    rolling windows). The naive baseline is appended as a final reference row
    but is excluded from the 'best' contest.

    Results are cached per exact dataset: /ml-prediction, /ml-comparison and
    /sales-forecast-series all call this on every dashboard refresh, and with
    the ensemble in the mix that would otherwise retrain dozens of models
    several times per refresh. New data => new key => fresh training."""
    key = (tuple(months), tuple(round(v, 2) for v in sales_data))
    if key in _EVAL_CACHE:
        return _EVAL_CACHE[key]

    results = [evaluate_model(name, factory, insight, months, sales_data)
               for name, factory, insight in MODEL_REGISTRY]
    best_name = min(results, key=lambda r: r["rmse"])["name"]

    b_name, b_factory, b_insight = BASELINE_ENTRY
    results.append(evaluate_model(b_name, b_factory, b_insight, months, sales_data, is_baseline=True))

    _EVAL_CACHE.clear()  # keep only the latest dataset's result
    _EVAL_CACHE[key] = (results, best_name)
    return results, best_name


@router.get("/ml-prediction")
def get_ml_prediction():
    try:
        months, sales_data = get_monthly_sales_series()

        if len(sales_data) < 4:
            return {
                "predicted_growth": "0.0%",
                "forecast_value": 0,
                "model": "Linear Regression",
                "mae": 0,
                "rmse": 0,
                "r2_score": None,
                "status": "insufficient_data"
            }

        # Use whichever model wins the same holdout comparison shown on the
        # ML Models tab, so the headline dashboard number and the detailed
        # comparison table are always describing the same "best" model.
        results, best_name = evaluate_all_models(months, sales_data)
        best = next(r for r in results if r["name"] == best_name)

        return {
            "predicted_growth": best["predicted_growth"],
            "forecast_value": best["forecast_value"],
            "raw_forecast_value": best["raw_forecast_value"],
            "latest_actual_sales": round(sales_data[-1], 2),
            "model": best["name"],
            "training_months": len(sales_data),
            "mae": best["mae"],
            "rmse": best["rmse"],
            "r2_score": best["r2_score"],
            "r2_reliable": best["r2_reliable"],
            "validated_on_holdout": best["validated_on_holdout"],
            "shrink_alpha": best["shrink_alpha"],
            "status": "success"
        }

    except Exception as e:
        print(f"❌ ML Prediction Error: {e}")
        return {
            "predicted_growth": "+5.2%",
            "forecast_value": 0,
            "model": "Linear Regression",
            "mae": 0,
            "rmse": 0,
            "r2_score": None,
            "status": "error",
            "error": str(e)
        }


# --- Anomaly detection on the monthly sales series ---
# Each month is compared with what its NEIGHBOURING months imply (the median of
# the 2 months either side, excluding itself), so a steady climb or plateau is
# not mistaken for an anomaly the way a plain global z-score would. The
# deviations are then scored with a robust z-score (median/MAD), and a month is
# flagged only if it is BOTH statistically unusual and at least
# ANOMALY_MIN_DEVIATION away from its neighbours' level.
# The first and last ANOMALY_NEIGHBOURS months are not judged: they only have
# neighbours on one side, which would make any trend look like an anomaly.
ANOMALY_NEIGHBOURS = 2
ANOMALY_Z_THRESHOLD = 2.5
ANOMALY_MIN_DEVIATION = 0.20


def detect_sales_anomalies(months, sales_data):
    n = len(sales_data)
    k = ANOMALY_NEIGHBOURS
    if n < 2 * k + 4:
        return []
    y = np.array(sales_data, dtype=float)

    idx, dev, expected = [], [], []
    for i in range(k, n - k):
        neighbours = np.concatenate([y[i - k:i], y[i + 1:i + k + 1]])
        base = float(np.median(neighbours))
        if base <= 0:
            continue
        idx.append(i)
        expected.append(base)
        dev.append((y[i] - base) / base)
    if len(dev) < 4:
        return []

    dev = np.array(dev)
    centre = float(np.median(dev))
    mad = float(np.median(np.abs(dev - centre)))
    scale = 1.4826 * mad if mad > 0 else max(float(np.std(dev)), 1e-9)

    flagged = []
    for j, i in enumerate(idx):
        z = (dev[j] - centre) / scale
        if abs(z) >= ANOMALY_Z_THRESHOLD and abs(dev[j]) >= ANOMALY_MIN_DEVIATION:
            flagged.append({
                "month": format_month_name(months[i]),
                "sales": round(float(y[i]), 2),
                "expected": round(expected[j], 2),
                "deviation_pct": round(float(dev[j]) * 100, 1),
                "type": "spike" if dev[j] > 0 else "dip",
            })
    return flagged


@router.get("/sales-forecast-series")
def get_sales_forecast_series():
    """Full chronological monthly sales plus the best model's next-month
    forecast, shaped for the Trend Insights chart. (/monthly-sales can't be
    used for this — it returns only the top-10 months sorted by revenue.)"""
    try:
        months, sales_data = get_monthly_sales_series()
        series = [
            {"month": format_month_name(m), "sales": round(v, 2)}
            for m, v in zip(months, sales_data)
        ]

        forecast = None
        model_name = None
        if len(sales_data) >= 4:
            results, best_name = evaluate_all_models(months, sales_data)
            best = next(r for r in results if r["name"] == best_name)
            forecast = {
                "month": format_month_name(_next_month_label(months[-1])),
                "value": best["forecast_value"],
            }
            model_name = best["name"]

        return {"series": series, "forecast": forecast, "model": model_name,
                "anomalies": detect_sales_anomalies(months, sales_data), "status": "success"}
    except Exception as e:
        print(f"❌ Sales Forecast Series Error: {e}")
        return {"series": [], "forecast": None, "model": None, "status": "error", "error": str(e)}


@router.get("/ml-comparison")
def get_ml_comparison():
    try:
        months, sales_data, trimmed_months = load_monthly_sales_series()

        if len(sales_data) < 4:
            return {"models": [], "best_model": None, "training_months": len(sales_data), "status": "insufficient_data"}

        results, best_model = evaluate_all_models(months, sales_data)
        trimmed_months = [format_month_name(m) for m in trimmed_months]

        best_row = next(r for r in results if r["name"] == best_model)
        baseline_row = next(r for r in results if r["is_baseline"])
        beats_baseline = best_row["rmse"] < baseline_row["rmse"]
        rmse_improvement_pct = (
            round((baseline_row["rmse"] - best_row["rmse"]) / baseline_row["rmse"] * 100, 1)
            if baseline_row["rmse"] > 0 else 0.0
        )

        return {
            "models": results,
            "best_model": best_model,
            "baseline_name": BASELINE_NAME,
            "beats_baseline": beats_baseline,
            "rmse_improvement_vs_baseline_pct": rmse_improvement_pct,
            "training_months": len(sales_data),
            "trimmed_months": trimmed_months,
            "n_folds": results[0]["n_folds"],
            "cv_test_points": results[0]["cv_test_points"],
            "cv_test_size_months": CV_TEST_SIZE,
            "validated_on_holdout": results[0]["validated_on_holdout"],
            "r2_reliable": results[0]["r2_reliable"],
            "status": "success"
        }

    except Exception as e:
        print(f"❌ ML Comparison Error: {e}")
        return {"models": [], "best_model": None, "status": "error", "error": str(e)}


@router.get("/monthly-sales")
def get_monthly_sales():
    return execute_query_safe("""
        SELECT substr(o.order_purchase_timestamp, 1, 7) as month, ROUND(SUM(p.payment_value), 2) as total_sales
        FROM orders o JOIN payments p ON o.order_id = p.order_id
        WHERE o.order_purchase_timestamp IS NOT NULL GROUP BY month ORDER BY total_sales DESC LIMIT 10;
    """, format_months=True)


@router.get("/lowest-monthly-sales")
def get_lowest_monthly_sales():
    return execute_query_safe("""
        SELECT substr(o.order_purchase_timestamp, 1, 7) as month, ROUND(SUM(p.payment_value), 2) as total_sales
        FROM orders o JOIN payments p ON o.order_id = p.order_id
        WHERE o.order_purchase_timestamp IS NOT NULL GROUP BY month ORDER BY total_sales ASC LIMIT 10;
    """, format_months=True)


@router.get("/top-products")
def get_top_products():
    return execute_query_safe("""
        SELECT p.product_category_name as category, ROUND(SUM(pay.payment_value), 2) as revenue
        FROM order_items oi JOIN products p ON oi.product_id = p.product_id JOIN payments pay ON oi.order_id = pay.order_id
        WHERE p.product_category_name IS NOT NULL GROUP BY p.product_category_name ORDER BY revenue DESC LIMIT 10;
    """)


@router.get("/lowest-products")
def get_lowest_products():
    return execute_query_safe("""
        SELECT p.product_category_name as category, ROUND(SUM(pay.payment_value), 2) as revenue
        FROM order_items oi JOIN products p ON oi.product_id = p.product_id JOIN payments pay ON oi.order_id = pay.order_id
        WHERE p.product_category_name IS NOT NULL GROUP BY p.product_category_name ORDER BY revenue ASC LIMIT 10;
    """)


@router.get("/revenue-by-state")
def get_revenue_by_state():
    return execute_query_safe("""
        SELECT c.customer_state as state, ROUND(SUM(p.payment_value), 2) as revenue
        FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN payments p ON o.order_id = p.order_id
        GROUP BY c.customer_state ORDER BY revenue DESC LIMIT 10;
    """)


@router.get("/lowest-revenue-states")
def get_lowest_revenue_states():
    return execute_query_safe("""
        SELECT c.customer_state as state, ROUND(SUM(p.payment_value), 2) as revenue
        FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN payments p ON o.order_id = p.order_id
        GROUP BY c.customer_state ORDER BY revenue ASC LIMIT 10;
    """)


@router.get("/top-customers")
def get_top_customers():
    return execute_query_safe("""
        SELECT c.customer_unique_id as customer_id, ROUND(SUM(p.payment_value), 2) as total_spent
        FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN payments p ON o.order_id = p.order_id
        GROUP BY c.customer_unique_id ORDER BY total_spent DESC LIMIT 10;
    """)


@router.get("/lowest-spending-customers")
def get_lowest_spending_customers():
    return execute_query_safe("""
        SELECT c.customer_unique_id as customer_id, ROUND(SUM(p.payment_value), 2) as total_spent
        FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN payments p ON o.order_id = p.order_id
        GROUP BY c.customer_unique_id ORDER BY total_spent ASC LIMIT 10;
    """)


@router.get("/orders-by-status")
def get_orders_by_status(status: str = Query(...)):
    return execute_query_safe("""
        SELECT order_id, order_status as status, order_purchase_timestamp as timestamp
        FROM orders WHERE LOWER(TRIM(order_status)) = LOWER(TRIM(?))
        ORDER BY order_purchase_timestamp DESC LIMIT 10;
    """, params=(status,))


@router.get("/orders")
def get_orders():
    return execute_query_safe("""
        SELECT order_id, order_status as status, order_purchase_timestamp as timestamp
        FROM orders ORDER BY order_purchase_timestamp DESC LIMIT 10;
    """)


@router.get("/order-status-breakdown")
def get_order_status_breakdown():
    return execute_query_safe("""
        SELECT order_status as status, COUNT(*) as order_count
        FROM orders
        GROUP BY order_status
        ORDER BY order_count DESC;
    """)


# ------------------------------------------------------------------
# Newer chat question types: average order value, delivery time, payment
# methods, review scores. Each helper checks the schema first and returns a
# plain-English "note" (instead of crashing or returning an empty table) when
# the database lacks the table/column it needs.
# ------------------------------------------------------------------
MIN_MONTH_ORDERS_FOR_AOV = 100      # ignore partial / tiny months
MIN_STATE_ORDERS_FOR_DELIVERY = 30  # ignore states with too few orders to average
MIN_CATEGORY_REVIEWS = 50           # ignore categories with too few reviews


def _table_names(conn):
    return [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]


def _table_columns(conn, table):
    return [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")').fetchall()]


def _find_table_with_columns(conn, required):
    for name in _table_names(conn):
        if set(required) <= set(_table_columns(conn, name)):
            return name
    return None


def _unavailable(reason):
    return {"data": [], "summary": {}, "note": reason}


def fetch_average_order_value():
    conn = get_db_connection()
    try:
        overall = conn.execute("""
            SELECT ROUND(SUM(payment_value) * 1.0 / COUNT(DISTINCT order_id), 2) AS aov,
                   COUNT(DISTINCT order_id) AS n
            FROM payments
        """).fetchone()
        if not overall or not overall["n"]:
            return _unavailable("No payment data was found, so average order value can't be computed.")
        rows = [dict(r) for r in conn.execute("""
            SELECT substr(o.order_purchase_timestamp, 1, 7) AS month,
                   ROUND(SUM(p.payment_value) * 1.0 / COUNT(DISTINCT o.order_id), 2) AS avg_order_value,
                   COUNT(DISTINCT o.order_id) AS orders
            FROM orders o JOIN payments p ON o.order_id = p.order_id
            WHERE o.order_purchase_timestamp IS NOT NULL
            GROUP BY month
            HAVING orders >= ?
            ORDER BY month DESC
            LIMIT 12
        """, (MIN_MONTH_ORDERS_FOR_AOV,)).fetchall()]
        for r in rows:
            r["month"] = format_month_name(r["month"])
        return {"data": rows, "summary": {"aov": overall["aov"], "orders": overall["n"]}, "note": None}
    except Exception as e:
        print(f"❌ AOV query error: {e}")
        return _unavailable("Average order value could not be computed from this database.")
    finally:
        conn.close()


def fetch_delivery_time_by_state():
    conn = get_db_connection()
    try:
        cols = _table_columns(conn, "orders")
        if "order_delivered_customer_date" not in cols or "order_purchase_timestamp" not in cols:
            return _unavailable("The orders table has no delivery-date column, so delivery time can't be computed.")
        # julianday() returns NULL for blank/invalid dates, so those rows are skipped.
        valid = ("julianday(o.order_delivered_customer_date) IS NOT NULL "
                 "AND julianday(o.order_purchase_timestamp) IS NOT NULL")
        days = "julianday(o.order_delivered_customer_date) - julianday(o.order_purchase_timestamp)"
        all_rows = [dict(r) for r in conn.execute(f"""
            SELECT c.customer_state AS state,
                   ROUND(AVG({days}), 1) AS avg_delivery_days,
                   COUNT(*) AS orders
            FROM orders o JOIN customers c ON o.customer_id = c.customer_id
            WHERE {valid}
            GROUP BY c.customer_state
            HAVING orders >= ?
            ORDER BY avg_delivery_days DESC
        """, (MIN_STATE_ORDERS_FOR_DELIVERY,)).fetchall()]
        if not all_rows:
            return _unavailable("No delivered orders with valid dates were found.")
        overall = conn.execute(f"SELECT ROUND(AVG({days}), 1) FROM orders o WHERE {valid}").fetchone()[0]
        return {
            "data": all_rows[:10],  # slowest 10
            "summary": {"overall_days": overall, "slowest": all_rows[0], "fastest": all_rows[-1]},
            "note": None,
        }
    except Exception as e:
        print(f"❌ Delivery query error: {e}")
        return _unavailable("Delivery time could not be computed from this database.")
    finally:
        conn.close()


def fetch_payment_breakdown():
    conn = get_db_connection()
    try:
        if "payment_type" not in _table_columns(conn, "payments"):
            return _unavailable("The payments table has no payment_type column, so payment methods can't be analysed.")
        rows = [dict(r) for r in conn.execute("""
            SELECT payment_type,
                   ROUND(SUM(payment_value), 2) AS revenue,
                   COUNT(DISTINCT order_id) AS orders
            FROM payments
            WHERE payment_type IS NOT NULL
            GROUP BY payment_type
            ORDER BY revenue DESC
        """).fetchall()]
        total = sum(r["revenue"] for r in rows)
        if not rows or total <= 0:
            return _unavailable("No payment data was found.")
        for r in rows:
            r["share_pct"] = round(100.0 * r["revenue"] / total, 1)
        return {"data": rows, "summary": {"total": total}, "note": None}
    except Exception as e:
        print(f"❌ Payment query error: {e}")
        return _unavailable("Payment methods could not be analysed from this database.")
    finally:
        conn.close()


def fetch_review_score_by_category():
    conn = get_db_connection()
    try:
        reviews_table = _find_table_with_columns(conn, ["review_score", "order_id"])
        if not reviews_table:
            return _unavailable("No reviews table (with a review_score column) exists in this database, so review scores can't be analysed.")
        rows = [dict(r) for r in conn.execute(f"""
            SELECT p.product_category_name AS category,
                   ROUND(AVG(r.review_score), 2) AS avg_review_score,
                   COUNT(DISTINCT r.order_id) AS reviews
            FROM "{reviews_table}" r
            JOIN order_items oi ON r.order_id = oi.order_id
            JOIN products p ON oi.product_id = p.product_id
            WHERE p.product_category_name IS NOT NULL AND r.review_score IS NOT NULL
            GROUP BY p.product_category_name
            HAVING reviews >= ?
            ORDER BY avg_review_score DESC
        """, (MIN_CATEGORY_REVIEWS,)).fetchall()]
        if not rows:
            return _unavailable(f"No product category has {MIN_CATEGORY_REVIEWS}+ reviews yet.")
        table = rows if len(rows) <= 10 else rows[:5] + rows[-5:]  # 5 best + 5 worst
        return {"data": table, "summary": {"best": rows[0], "worst": rows[-1]}, "note": None}
    except Exception as e:
        print(f"❌ Review query error: {e}")
        return _unavailable("Review scores could not be analysed from this database.")
    finally:
        conn.close()


@router.get("/average-order-value")
def get_average_order_value():
    r = fetch_average_order_value()
    return {"data": r["data"], "note": r["note"]}


@router.get("/delivery-time-by-state")
def get_delivery_time_by_state():
    r = fetch_delivery_time_by_state()
    return {"data": r["data"], "note": r["note"]}


@router.get("/payment-breakdown")
def get_payment_breakdown():
    r = fetch_payment_breakdown()
    return {"data": r["data"], "note": r["note"]}


@router.get("/review-score-by-category")
def get_review_score_by_category():
    r = fetch_review_score_by_category()
    return {"data": r["data"], "note": r["note"]}


def new_intent_answer(intent):
    """One-sentence answer text for the newer question types."""
    if intent == "aov":
        r = fetch_average_order_value()
        if r["note"]:
            return r["note"]
        s = r["summary"]
        return (f"The average order value is **R$ {s['aov']:,.2f}** across **{s['orders']:,}** orders. "
                f"Recent months (with {MIN_MONTH_ORDERS_FOR_AOV}+ orders) are listed below:")
    if intent == "delivery_time":
        r = fetch_delivery_time_by_state()
        if r["note"]:
            return r["note"]
        s = r["summary"]
        return (f"Delivered orders take **{s['overall_days']} days** on average. The slowest state is "
                f"**{s['slowest']['state']}** ({s['slowest']['avg_delivery_days']} days) and the fastest is "
                f"**{s['fastest']['state']}** ({s['fastest']['avg_delivery_days']} days). The 10 slowest states are listed below:")
    if intent == "payment_methods":
        r = fetch_payment_breakdown()
        if r["note"]:
            return r["note"]
        top = r["data"][0]
        return (f"The most used payment method is **{top['payment_type']}**, with **R$ {top['revenue']:,.2f}** "
                f"(**{top['share_pct']}%** of revenue). Full breakdown below:")
    if intent == "review_scores":
        r = fetch_review_score_by_category()
        if r["note"]:
            return r["note"]
        s = r["summary"]
        return (f"Among categories with {MIN_CATEGORY_REVIEWS}+ reviews, the highest rated is "
                f"**{s['best']['category']}** ({s['best']['avg_review_score']}) and the lowest is "
                f"**{s['worst']['category']}** ({s['worst']['avg_review_score']}). The 5 best and 5 worst are shown below:")
    return None


try:
    import google.generativeai as genai
    GEMINI_SDK_AVAILABLE = True
except ImportError:
    GEMINI_SDK_AVAILABLE = False

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_ENABLED = GEMINI_SDK_AVAILABLE and bool(GEMINI_API_KEY)
# gemini-1.5-flash was retired by Google (Sept 2025) and now returns
# "model not found", which silently pushed every question onto the rule-based
# fallback. Configurable so the next retirement is a one-variable change
# (set GEMINI_MODEL in the environment) instead of a code edit.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

if GEMINI_ENABLED:
    genai.configure(api_key=GEMINI_API_KEY)

_CLASSIFY_SYSTEM_PROMPT = """You classify a question asked to an e-commerce analytics chatbot.
Respond with ONLY a compact JSON object — no prose, no markdown fences.

Schema:
{
  "topic": "month" | "state" | "product" | "customer" | "status" | "aov" | "delivery" | "payment" | "review" | "general",
  "sort": "desc" | "asc",
  "status_filter": "canceled" | "delivered" | null
}

Guidance:
- "month" = questions about a time period / month's sales performance.
- "state" = questions about a geographic region's revenue.
- "product" = questions about product categories / items.
- "customer" = questions about buyers / spending.
- "status" = the user is asking about order status IN GENERAL without naming a specific status.
- "aov" = average order value / average basket / average ticket.
- "delivery" = delivery time, shipping speed or late deliveries (NOT order status counts).
- "payment" = payment methods / payment types (credit card, boleto, ...).
- "review" = review scores / ratings / customer satisfaction.
- "status_filter" = "canceled" ONLY if explicitly asked; "delivered" if asking about delivered ORDERS; otherwise null (always null for the "delivery" topic).
- "sort" = "asc" if lowest/worst/minimum, otherwise "desc".

Question: {question}
JSON:"""


# --- Gemini call protection ---
# The old version called Gemini directly with no timeout, so a slow network,
# an exhausted quota (429) or an unreachable API could block /ask-ai for
# minutes and the chat just kept showing "AI is thinking". Now the call runs in
# a worker thread with a hard time limit. If Gemini is slow or fails, we fall
# back to the rule-based classifier immediately, and skip Gemini for a few
# minutes so the next questions are answered instantly.
GEMINI_CLASSIFY_TIMEOUT = 6        # seconds before we give up on Gemini
GEMINI_COOLDOWN_SECONDS = 300      # after a failure, skip Gemini for 5 minutes
_gemini_down_until = 0.0
_gemini_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)


def _gemini_classify_call(question: str):
    model = genai.GenerativeModel(
        GEMINI_MODEL,
        generation_config={"response_mime_type": "application/json"}
    )
    prompt = _CLASSIFY_SYSTEM_PROMPT.replace("{question}", question)
    try:
        response = model.generate_content(
            prompt, request_options={"timeout": GEMINI_CLASSIFY_TIMEOUT}
        )
    except TypeError:  # older SDK without request_options
        response = model.generate_content(prompt)
    return (response.text or "").strip()


def classify_intent_with_llm(question: str):
    global _gemini_down_until
    if not GEMINI_ENABLED:
        return None
    if time.time() < _gemini_down_until:
        return None  # Gemini failed recently: go straight to the rule-based fallback

    future = _gemini_pool.submit(_gemini_classify_call, question)
    try:
        raw = future.result(timeout=GEMINI_CLASSIFY_TIMEOUT + 2)  # hard limit
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)
        if isinstance(data, dict) and "topic" in data:
            return data
        return None
    except concurrent.futures.TimeoutError:
        print("⚠️ Gemini classification timed out; using rule-based fallback")
        _gemini_down_until = time.time() + GEMINI_COOLDOWN_SECONDS
        return None
    except Exception as e:
        print(f"⚠️ Gemini classification failed: {e}")
        _gemini_down_until = time.time() + GEMINI_COOLDOWN_SECONDS
        return None


# Whole-word patterns for the newer question types. They are checked BEFORE the
# generic state/month/product keywords, otherwise "delivery time by STATE" would
# be swallowed by the state rule and "review score by CATEGORY" by the product rule.
AOV_PATTERN = re.compile(r"\b(average order|avg order|aov|order value|average ticket|basket)\b", re.IGNORECASE)
PAYMENT_PATTERN = re.compile(r"\b(payments?|pay method|credit card|boleto|installments?)\b", re.IGNORECASE)
REVIEW_PATTERN = re.compile(r"\b(reviews?|ratings?|satisfaction|stars?)\b", re.IGNORECASE)
DELIVERY_PATTERN = re.compile(r"\b(delivery|shipping|shipped|arrive|arrival)\b", re.IGNORECASE)


def classify_intent_fallback(question: str) -> str:
    q = question.lower()
    is_lowest = bool(NEG_WORD_PATTERN.search(q))

    if "cancelled" in q or "canceled" in q:
        return "cancelled"
    if AOV_PATTERN.search(q):
        return "aov"
    if PAYMENT_PATTERN.search(q):
        return "payment_methods"
    if REVIEW_PATTERN.search(q):
        return "review_scores"
    if DELIVERY_PATTERN.search(q):
        return "delivery_time"
    if "delivered" in q:
        return "delivered"
    if "status" in q:
        return "status_breakdown"
    if any(w in q for w in ["state", "region", "location", "area", "province"]):
        return "state_asc" if is_lowest else "state_desc"
    if any(w in q for w in ["month", "period", "time", "date", "sales"]):
        return "month_asc" if is_lowest else "month_desc"
    if any(w in q for w in ["product", "item", "category", "goods"]):
        return "product_asc" if is_lowest else "product_desc"
    if any(w in q for w in ["customer", "buyer", "user", "client", "spent"]):
        return "customer_asc" if is_lowest else "customer_desc"
    return "default"


def map_llm_result_to_intent(data: dict) -> str:
    topic = data.get("topic")
    sort = data.get("sort", "desc")
    status_filter = data.get("status_filter")

    # newer topics first: an LLM that also sets status_filter="delivered" for
    # "delivery time" must not be routed to the delivered-orders list
    new_topics = {"aov": "aov", "delivery": "delivery_time", "payment": "payment_methods", "review": "review_scores"}
    if topic in new_topics:
        return new_topics[topic]
    if status_filter == "canceled":
        return "cancelled"
    if status_filter == "delivered":
        return "delivered"
    if topic == "status":
        return "status_breakdown"
    if topic == "state":
        return "state_asc" if sort == "asc" else "state_desc"
    if topic == "month":
        return "month_asc" if sort == "asc" else "month_desc"
    if topic == "product":
        return "product_asc" if sort == "asc" else "product_desc"
    if topic == "customer":
        return "customer_asc" if sort == "asc" else "customer_desc"
    return "default"


INTENT_ENDPOINT_MAP = {
    "cancelled":        ("orders-by-status", {"status": "canceled"}),
    "delivered":        ("orders-by-status", {"status": "delivered"}),
    "status_breakdown": ("order-status-breakdown", {}),
    "state_desc":       ("revenue-by-state", {}),
    "state_asc":        ("lowest-revenue-states", {}),
    "month_desc":       ("monthly-sales", {}),
    "month_asc":        ("lowest-monthly-sales", {}),
    "product_desc":     ("top-products", {}),
    "product_asc":      ("lowest-products", {}),
    "customer_desc":    ("top-customers", {}),
    "customer_asc":     ("lowest-spending-customers", {}),
    "aov":              ("average-order-value", {}),
    "delivery_time":    ("delivery-time-by-state", {}),
    "payment_methods":  ("payment-breakdown", {}),
    "review_scores":    ("review-score-by-category", {}),
    "default":          ("orders", {}),
}


def generate_answer_text(intent: str, question: str) -> str:
    special = new_intent_answer(intent)
    if special is not None:
        return special

    answer_text = f"Here is the detailed analysis based on your query: '{question}'."
    try:
        conn = get_db_connection()

        if intent in ("state_desc", "state_asc"):
            sort_order = "DESC" if intent == "state_desc" else "ASC"
            order_label = "highest / maximum" if intent == "state_desc" else "lowest / minimum"
            row = conn.execute(f"""
                SELECT c.customer_state as state, ROUND(SUM(p.payment_value), 2) as revenue
                FROM orders o JOIN customers c ON o.customer_id = c.customer_id
                JOIN payments p ON o.order_id = p.order_id
                GROUP BY c.customer_state ORDER BY revenue {sort_order} LIMIT 1
            """).fetchone()
            if row:
                answer_text = f"The state with the **{order_label}** revenue is **{row['state']}** with a total of **R$ {row['revenue']:,.2f}**."

        elif intent in ("month_desc", "month_asc"):
            sort_order = "DESC" if intent == "month_desc" else "ASC"
            order_label = "highest / maximum" if intent == "month_desc" else "lowest / minimum"
            row = conn.execute(f"""
                SELECT substr(o.order_purchase_timestamp, 1, 7) as month, ROUND(SUM(p.payment_value), 2) as total_sales
                FROM orders o JOIN payments p ON o.order_id = p.order_id
                WHERE o.order_purchase_timestamp IS NOT NULL
                GROUP BY month ORDER BY total_sales {sort_order} LIMIT 1
            """).fetchone()
            if row:
                m_formatted = format_month_name(row['month'])
                answer_text = f"The month with the **{order_label}** sales is **{m_formatted}** with a total of **R$ {row['total_sales']:,.2f}**."

        elif intent in ("product_desc", "product_asc"):
            sort_order = "DESC" if intent == "product_desc" else "ASC"
            order_label = "highest / maximum" if intent == "product_desc" else "lowest / minimum"
            row = conn.execute(f"""
                SELECT p.product_category_name as category, ROUND(SUM(pay.payment_value), 2) as revenue
                FROM order_items oi JOIN products p ON oi.product_id = p.product_id
                JOIN payments pay ON oi.order_id = pay.order_id
                WHERE p.product_category_name IS NOT NULL
                GROUP BY p.product_category_name ORDER BY revenue {sort_order} LIMIT 1
            """).fetchone()
            if row:
                answer_text = f"The product category with the **{order_label}** revenue is **{row['category']}** with **R$ {row['revenue']:,.2f}**."

        elif intent in ("customer_desc", "customer_asc"):
            sort_order = "DESC" if intent == "customer_desc" else "ASC"
            order_label = "highest / maximum" if intent == "customer_desc" else "lowest / minimum"
            row = conn.execute(f"""
                SELECT c.customer_unique_id as customer_id, ROUND(SUM(p.payment_value), 2) as total_spent
                FROM orders o JOIN customers c ON o.customer_id = c.customer_id
                JOIN payments p ON o.order_id = p.order_id
                GROUP BY c.customer_unique_id ORDER BY total_spent {sort_order} LIMIT 1
            """).fetchone()
            if row:
                answer_text = f"The customer with the **{order_label}** spending is **{row['customer_id']}** with a total of **R$ {row['total_spent']:,.2f}**."

        elif intent == "delivered":
            count = conn.execute("SELECT COUNT(*) FROM orders WHERE LOWER(TRIM(order_status)) = 'delivered'").fetchone()[0]
            answer_text = f"There are a total of **{count:,}** delivered orders in the system. Recent ones are listed below:"

        elif intent == "cancelled":
            count = conn.execute("SELECT COUNT(*) FROM orders WHERE LOWER(TRIM(order_status)) = 'canceled' OR LOWER(TRIM(order_status)) = 'cancelled'").fetchone()[0]
            answer_text = f"Found **{count:,}** cancelled orders in the system. Recent ones are listed below:"

        elif intent == "status_breakdown":
            rows = conn.execute("""
                SELECT order_status as status, COUNT(*) as cnt
                FROM orders GROUP BY order_status ORDER BY cnt DESC
            """).fetchall()
            if rows:
                top = rows[0]
                answer_text = f"Here's the breakdown of order statuses. The most common is **{top['status']}** with **{top['cnt']:,}** orders. Full breakdown below:"

        conn.close()
    except Exception as e:
        print(f"❌ Answer generation error: {e}")

    return answer_text


# ------------------------------------------------------------------
# Auto-insight: a short narrative summary for the dashboard.
#
# Design rule: the NUMBERS are computed by code from the database and the ML
# results; Gemini (when available) only PHRASES them. Every number in a Gemini
# answer is checked against the facts it was given, and anything that contains
# a number that isn't in those facts is thrown away in favour of a
# deterministic template. So the card always works (no API key needed) and can
# never show an invented figure.
# ------------------------------------------------------------------
INSIGHT_RETRY_SECONDS = 600   # after a failed Gemini attempt, wait this long before retrying
_INSIGHT_CACHE = {}

_INSIGHT_PROMPT = """You are writing a short business insight for an analytics dashboard.
Write 3 short sentences in plain English for a non-technical business owner, one per bullet.

Rules:
- Use ONLY the facts below. Do not add any other information.
- Copy every number EXACTLY as written in the facts (same digits and formatting). Do not round, convert units (no "million" or "lakh"), or calculate new numbers.
- Respect the direction words in the facts (up / down / flat).
- Do not invent reasons or events (no holidays, promotions, etc.).
- Forecasts are estimates: do not promise outcomes and do not give advice.
- Respond with ONLY a JSON object: {"bullets": ["...", "...", "..."]}

FACTS:
{facts}
"""

_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _extract_numbers(text):
    out = set()
    for tok in _NUM_RE.findall(text):
        try:
            out.add(float(tok.rstrip(",").replace(",", "")))
        except ValueError:
            pass
    return out


def numbers_are_grounded(text, allowed):
    """True only if every number in `text` also appears in the facts (small
    whole numbers up to 12, like '3-month' or '2 months', are always allowed)."""
    for v in _extract_numbers(text):
        if v in allowed:
            continue
        if float(v).is_integer() and 0 <= v <= 12:
            continue
        return False
    return True


def _money(x):
    return f"R$ {x:,.0f}"


def _change_phrase(pct):
    if pct is None:
        return None
    if round(pct, 1) == 0:
        return "essentially flat (0.0%)"
    return f"{'up' if pct > 0 else 'down'} {abs(pct):.1f}%"


def build_insight_facts(months, sales, results, best_name, anomalies, extras):
    """Pure function (no DB / network): turns computed results into
    (fact_lines for the LLM, template_bullets used as the fallback)."""
    last_m, last = months[-1], sales[-1]
    prev_m, prev = months[-2], sales[-2]
    mom = (last - prev) / prev * 100 if prev > 0 else None

    yoy, yoy_month = None, None
    yoy_key = f"{int(last_m[:4]) - 1}-{last_m[5:7]}"
    if yoy_key in months:
        base = sales[months.index(yoy_key)]
        if base > 0:
            yoy, yoy_month = (last - base) / base * 100, format_month_name(yoy_key)

    best = next(r for r in results if r["name"] == best_name)
    base_row = next(r for r in results if r["is_baseline"])
    beats = best["rmse"] < base_row["rmse"]
    gain = (base_row["rmse"] - best["rmse"]) / base_row["rmse"] * 100 if base_row["rmse"] > 0 else 0.0

    fc, mae = best["forecast_value"], best["mae"]
    lo, hi = max(0.0, fc - mae), fc + mae
    next_label = format_month_name(_next_month_label(last_m))
    growth_val = float(best["predicted_growth"].replace("%", "").replace("+", ""))

    last_name, prev_name = format_month_name(last_m), format_month_name(prev_m)
    mom_p, yoy_p, growth_p = _change_phrase(mom), _change_phrase(yoy), _change_phrase(growth_val)

    # ---- facts handed to the LLM: one line each, numbers pre-formatted ----
    fact_lines = [f"Latest complete month: {last_name}, sales {_money(last)}"]
    if mom_p:
        fact_lines.append(f"Change versus {prev_name}: {mom_p}")
    if yoy_p:
        fact_lines.append(f"Change versus {yoy_month} (a year earlier): {yoy_p}")
    fact_lines.append(f"Forecast model: {best['name']}")
    fact_lines.append(f"Forecast for {next_label}: {_money(fc)}, which is {growth_p} versus the recent 3-month average")
    fact_lines.append(f"Typical forecast error: {_money(mae)}; realistic range {_money(lo)} to {_money(hi)}")
    if beats:
        fact_lines.append(f"The model beats the naive 'same as last month' baseline, with {gain:.1f}% lower RMSE")
    else:
        fact_lines.append("The model does NOT beat the naive 'same as last month' baseline")

    notable = []
    if anomalies:
        an = max(anomalies, key=lambda a: abs(a["deviation_pct"]))
        side = "above" if an["deviation_pct"] >= 0 else "below"
        line = f"Unusual month: {an['month']}, a {an['type']}, {abs(an['deviation_pct'])}% {side} the level of the surrounding months"
        fact_lines.append(line)
        notable.append(f"{an['month']} stood out as a {an['type']}, {abs(an['deviation_pct'])}% {side} the surrounding months.")
    else:
        fact_lines.append("No unusual months were detected in the sales history")
        notable.append("No unusual months were detected in the sales history.")
    if extras.get("top_state"):
        line = f"Top state by revenue: {extras['top_state']} with {extras['top_state_share']}% of total revenue"
        fact_lines.append(line)
        notable.append(f"{extras['top_state']} brings in {extras['top_state_share']}% of total revenue.")
    if extras.get("top_category"):
        fact_lines.append(f"Top product category by revenue: {extras['top_category']}")
        notable.append(f"{extras['top_category']} is the top product category.")
    if extras.get("aov"):
        fact_lines.append(f"Average order value: {_money(extras['aov'])}")
        notable.append(f"The average order value is {_money(extras['aov'])}.")

    # ---- deterministic fallback text built from exactly the same facts ----
    b1 = f"In {last_name}, sales were {_money(last)}" + (f", {mom_p} versus {prev_name}" if mom_p else "")
    b1 += (f" and {yoy_p} versus {yoy_month}." if yoy_p else ".")
    b2 = (f"{best['name']} forecasts about {_money(fc)} for {next_label} ({growth_p} versus the recent 3-month average). "
          f"Its typical error is about {_money(mae)}, so a realistic range is {_money(lo)} to {_money(hi)}. ")
    b2 += (f"It beats the naive 'same as last month' baseline, with {gain:.1f}% lower RMSE."
           if beats else "It does not beat the naive 'same as last month' baseline, so treat it with extra caution.")
    return fact_lines, [b1, b2, " ".join(notable)]


def _top_state_category_aov():
    """Small DB lookups for the 'notable' bullet. Any failure just omits that fact."""
    extras = {}
    conn = get_db_connection()
    try:
        total = conn.execute("SELECT SUM(payment_value) FROM payments").fetchone()[0] or 0
        row = conn.execute("""
            SELECT c.customer_state AS state, SUM(p.payment_value) AS revenue
            FROM orders o JOIN customers c ON o.customer_id = c.customer_id
            JOIN payments p ON o.order_id = p.order_id
            GROUP BY c.customer_state ORDER BY revenue DESC LIMIT 1
        """).fetchone()
        if row and total > 0:
            extras["top_state"], extras["top_state_share"] = row["state"], round(100.0 * row["revenue"] / total, 1)
    except Exception as e:
        print(f"⚠️ insight: top state lookup failed: {e}")
    try:
        row = conn.execute("""
            SELECT p.product_category_name AS category, SUM(pay.payment_value) AS revenue
            FROM order_items oi JOIN products p ON oi.product_id = p.product_id
            JOIN payments pay ON oi.order_id = pay.order_id
            WHERE p.product_category_name IS NOT NULL
            GROUP BY p.product_category_name ORDER BY revenue DESC LIMIT 1
        """).fetchone()
        if row:
            extras["top_category"] = row["category"]
    except Exception as e:
        print(f"⚠️ insight: top category lookup failed: {e}")
    try:
        row = conn.execute("""
            SELECT SUM(payment_value) * 1.0 / COUNT(DISTINCT order_id) AS aov FROM payments
        """).fetchone()
        if row and row["aov"]:
            extras["aov"] = round(row["aov"], 2)
    except Exception as e:
        print(f"⚠️ insight: AOV lookup failed: {e}")
    finally:
        conn.close()
    return extras


def generate_insight_with_gemini(fact_lines):
    """Returns a list of bullets, or None if Gemini is off, errors out, answers
    in the wrong shape, or mentions any number that is not in the facts."""
    if not GEMINI_ENABLED:
        return None
    try:
        model = genai.GenerativeModel(GEMINI_MODEL, generation_config={"response_mime_type": "application/json"})
        prompt = _INSIGHT_PROMPT.replace("{facts}", "\n".join(f"- {l}" for l in fact_lines))
        try:
            response = model.generate_content(prompt, request_options={"timeout": 25})
        except TypeError:  # older SDK without request_options
            response = model.generate_content(prompt)
        raw = (response.text or "").strip().replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)
        bullets = data.get("bullets") if isinstance(data, dict) else None
        if not (isinstance(bullets, list) and 2 <= len(bullets) <= 4
                and all(isinstance(b, str) and b.strip() for b in bullets)):
            print("⚠️ insight: Gemini returned an unexpected shape; using template")
            return None
        bullets = [b.strip() for b in bullets]
        if not numbers_are_grounded(" ".join(bullets), _extract_numbers("\n".join(fact_lines))):
            print("⚠️ insight: Gemini output contained a number not in the facts; using template")
            return None
        return bullets
    except Exception as e:
        print(f"⚠️ insight: Gemini call failed: {e}")
        return None


@router.get("/auto-insight")
def get_auto_insight(refresh: bool = False):
    try:
        months, sales, _ = load_monthly_sales_series()
        if len(sales) < 5:
            return {"bullets": [], "source": "none", "status": "insufficient_data"}
        results, best_name = evaluate_all_models(months, sales)
        fact_lines, template_bullets = build_insight_facts(
            months, sales, results, best_name, detect_sales_anomalies(months, sales), _top_state_category_aov())

        key = "\n".join(fact_lines)
        entry = _INSIGHT_CACHE.get(key)
        if entry and not refresh:
            fresh_enough = (entry["result"]["source"] == "gemini" or not GEMINI_ENABLED
                            or time.time() - entry["time"] < INSIGHT_RETRY_SECONDS)
            if fresh_enough:
                return entry["result"]

        bullets = generate_insight_with_gemini(fact_lines)
        result = {
            "bullets": bullets or template_bullets,
            "source": "gemini" if bullets else "template",
            "model": GEMINI_MODEL if bullets else None,
            "gemini_attempted": GEMINI_ENABLED,
            "status": "success",
        }
        _INSIGHT_CACHE.clear()
        _INSIGHT_CACHE[key] = {"result": result, "time": time.time()}
        return result
    except Exception as e:
        print(f"❌ Auto-insight error: {e}")
        return {"bullets": [], "source": "none", "status": "error", "error": str(e)}


# ------------------------------------------------------------------
# Three analysis sections: Delivery, Customers, Sellers.
# Every function checks the schema first (the database may not have a given
# table/column) and answers with a plain-English note instead of failing.
# Results are cached per database file, so switching tabs doesn't re-run the
# heavier queries; replacing/updating the .db file invalidates the cache.
# ------------------------------------------------------------------
MIN_SELLER_ORDERS = 30        # sellers with fewer orders are too noisy to rank
MIN_STATE_ORDERS = 30         # states with fewer orders are too noisy to average
MIN_MONTH_ORDERS = 100        # partial / tiny months are left out of monthly charts
ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{6,64}$")

_SECTION_CACHE = {}


def _cached_section(name, builder, *args):
    try:
        mtime = os.path.getmtime(DB_PATH)
    except OSError:
        mtime = None
    key = (name, DB_PATH, mtime, args)
    if key not in _SECTION_CACHE:
        if len(_SECTION_CACHE) > 50:
            _SECTION_CACHE.clear()
        _SECTION_CACHE[key] = builder(*args)
    return _SECTION_CACHE[key]


def _section_unavailable(reason):
    return {"available": False, "note": reason}


# ----------------------------- Delivery ---------------------------------
def fetch_delivery_analysis():
    conn = get_db_connection()
    try:
        ocols = set(_table_columns(conn, "orders"))
        if not {"order_delivered_customer_date", "order_purchase_timestamp"} <= ocols:
            return _section_unavailable("The orders table has no delivery-date column, so delivery analysis isn't possible with this database.")

        has_est = "order_estimated_delivery_date" in ocols
        days = "(julianday(o.order_delivered_customer_date) - julianday(o.order_purchase_timestamp))"
        valid = ("julianday(o.order_delivered_customer_date) IS NOT NULL "
                 "AND julianday(o.order_purchase_timestamp) IS NOT NULL")
        if has_est:
            est_ok = "julianday(o.order_estimated_delivery_date) IS NOT NULL"
            # compared as DATES, so a delivery later on the promised day isn't "late"
            late = (f"(CASE WHEN {est_ok} THEN "
                    "(date(o.order_delivered_customer_date) > date(o.order_estimated_delivery_date)) END)")
            days_late = (f"(CASE WHEN {est_ok} AND date(o.order_delivered_customer_date) > date(o.order_estimated_delivery_date) "
                         "THEN julianday(date(o.order_delivered_customer_date)) - julianday(date(o.order_estimated_delivery_date)) END)")
        else:
            est_ok, late, days_late = "0", "NULL", "NULL"

        k = conn.execute(f"""
            SELECT COUNT(*) AS n, ROUND(AVG({days}), 1) AS avg_days,
                   ROUND(AVG({late}) * 100, 1) AS late_pct,
                   ROUND(AVG({days_late}), 1) AS avg_days_late,
                   COUNT({late}) AS with_estimate
            FROM orders o WHERE {valid}
        """).fetchone()
        if not k or not k["n"]:
            return _section_unavailable("No delivered orders with valid dates were found.")

        kpis = {
            "delivered_orders": k["n"],
            "avg_days": k["avg_days"],
            "late_pct": k["late_pct"],
            "on_time_pct": round(100 - k["late_pct"], 1) if k["late_pct"] is not None else None,
            "avg_days_late": k["avg_days_late"],
        }

        by_state = [dict(r) for r in conn.execute(f"""
            SELECT c.customer_state AS state, COUNT(*) AS orders,
                   ROUND(AVG({days}), 1) AS avg_days, ROUND(AVG({late}) * 100, 1) AS late_pct
            FROM orders o JOIN customers c ON o.customer_id = c.customer_id
            WHERE {valid} AND c.customer_state IS NOT NULL
            GROUP BY c.customer_state HAVING orders >= ?
            ORDER BY avg_days DESC
        """, (MIN_STATE_ORDERS,)).fetchall()]

        monthly = [dict(r) for r in conn.execute(f"""
            SELECT substr(o.order_purchase_timestamp, 1, 7) AS month, COUNT(*) AS orders,
                   ROUND(AVG({days}), 1) AS avg_days, ROUND(AVG({late}) * 100, 1) AS late_pct
            FROM orders o WHERE {valid}
            GROUP BY month HAVING orders >= ? ORDER BY month ASC
        """, (MIN_MONTH_ORDERS,)).fetchall()]
        for r in monthly:
            r["month"] = format_month_name(r["month"])

        b = conn.execute(f"""
            SELECT SUM(CASE WHEN {days} <= 7 THEN 1 ELSE 0 END) AS b1,
                   SUM(CASE WHEN {days} > 7 AND {days} <= 14 THEN 1 ELSE 0 END) AS b2,
                   SUM(CASE WHEN {days} > 14 AND {days} <= 21 THEN 1 ELSE 0 END) AS b3,
                   SUM(CASE WHEN {days} > 21 AND {days} <= 30 THEN 1 ELSE 0 END) AS b4,
                   SUM(CASE WHEN {days} > 30 THEN 1 ELSE 0 END) AS b5
            FROM orders o WHERE {valid}
        """).fetchone()
        labels = ["0-7 days", "8-14 days", "15-21 days", "22-30 days", "31+ days"]
        buckets = [{"bucket": lab, "orders": b[f"b{i + 1}"] or 0,
                    "share_pct": round(100.0 * (b[f"b{i + 1}"] or 0) / k["n"], 1)} for i, lab in enumerate(labels)]

        review_impact, notes = None, []
        reviews_table = _find_table_with_columns(conn, ["review_score", "order_id"])
        if not has_est:
            notes.append("No estimated-delivery date column was found, so on-time / late figures can't be computed.")
        elif not reviews_table:
            notes.append("No reviews table was found, so the effect of late delivery on review scores can't be shown.")
        else:
            rows = conn.execute(f"""
                SELECT CASE WHEN date(o.order_delivered_customer_date) > date(o.order_estimated_delivery_date)
                            THEN 'late' ELSE 'on_time' END AS grp,
                       ROUND(AVG(r.review_score), 2) AS score, COUNT(*) AS n
                FROM orders o JOIN "{reviews_table}" r ON r.order_id = o.order_id
                WHERE {valid} AND {est_ok} AND r.review_score IS NOT NULL
                GROUP BY grp
            """).fetchall()
            review_impact = {r["grp"]: {"score": r["score"], "reviews": r["n"]} for r in rows}

        return {"available": True, "has_estimate": has_est, "kpis": kpis, "by_state": by_state,
                "monthly": monthly, "buckets": buckets, "review_impact": review_impact, "notes": notes}
    except Exception as e:
        print(f"❌ Delivery analysis error: {e}")
        return _section_unavailable("Delivery analysis could not be computed from this database.")
    finally:
        conn.close()


# ----------------------------- Customers --------------------------------
def fetch_customer_overview():
    conn = get_db_connection()
    try:
        if not ({"customer_id", "customer_unique_id"} <= set(_table_columns(conn, "customers"))):
            return _section_unavailable("The customers table has no customer_unique_id column, so customers can't be grouped.")

        # Temp tables are built once and reused by every query below.
        conn.execute("""
            CREATE TEMP TABLE order_totals AS
            SELECT o.order_id AS order_id, c.customer_unique_id AS uid, c.customer_state AS state,
                   o.order_purchase_timestamp AS ts, SUM(p.payment_value) AS total
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            JOIN payments p ON p.order_id = o.order_id
            WHERE o.order_purchase_timestamp IS NOT NULL
              AND COALESCE(o.order_status, '') NOT IN ('canceled', 'unavailable')
            GROUP BY o.order_id
        """)
        conn.execute("""
            CREATE TEMP TABLE cust AS
            SELECT uid, MAX(state) AS state, COUNT(*) AS orders, SUM(total) AS spend,
                   MIN(ts) AS first_ts, MAX(ts) AS last_ts
            FROM order_totals GROUP BY uid
        """)

        k = conn.execute("""
            SELECT COUNT(*) AS n, SUM(CASE WHEN orders >= 2 THEN 1 ELSE 0 END) AS repeat_n,
                   AVG(orders) AS avg_orders, AVG(spend) AS avg_spend, SUM(spend) AS total_spend,
                   SUM(CASE WHEN orders >= 2 THEN spend ELSE 0 END) AS repeat_spend
            FROM cust
        """).fetchone()
        if not k or not k["n"]:
            return _section_unavailable("No customer orders with payments were found.")
        kpis = {
            "customers": k["n"], "repeat_customers": k["repeat_n"],
            "repeat_pct": round(100.0 * k["repeat_n"] / k["n"], 1),
            "avg_orders": round(k["avg_orders"], 2), "avg_spend": round(k["avg_spend"], 2),
            "repeat_revenue_share_pct": round(100.0 * k["repeat_spend"] / k["total_spend"], 1) if k["total_spend"] else 0.0,
        }

        orders_dist = [{"orders_placed": r["bucket"], "customers": r["n"]} for r in conn.execute("""
            SELECT CASE WHEN orders >= 4 THEN '4+' ELSE CAST(orders AS TEXT) END AS bucket, COUNT(*) AS n
            FROM cust GROUP BY bucket ORDER BY bucket
        """).fetchall()]

        # Recency is measured from the LATEST order in the data, not today's date
        # (the dataset is historical, so "today" would make everyone inactive).
        ref = conn.execute("SELECT MAX(ts) FROM order_totals").fetchone()[0]
        recency = [dict(r) for r in conn.execute("""
            SELECT CASE WHEN d <= 90 THEN 'Active (last 90 days)'
                        WHEN d <= 180 THEN 'Lapsing (91-180 days)'
                        ELSE 'Inactive (180+ days)' END AS segment,
                   COUNT(*) AS customers, ROUND(SUM(spend), 2) AS revenue
            FROM (SELECT spend, julianday(date(?)) - julianday(date(last_ts)) AS d FROM cust)
            GROUP BY segment
        """, (ref,)).fetchall()]
        order = {"Active (last 90 days)": 0, "Lapsing (91-180 days)": 1, "Inactive (180+ days)": 2}
        recency.sort(key=lambda r: order[r["segment"]])
        total_rev = sum(r["revenue"] for r in recency) or 1
        for r in recency:
            r["revenue_share_pct"] = round(100.0 * r["revenue"] / total_rev, 1)

        monthly_orders = dict(conn.execute("SELECT substr(ts, 1, 7), COUNT(*) FROM order_totals GROUP BY 1").fetchall())
        monthly_new = dict(conn.execute("SELECT substr(first_ts, 1, 7), COUNT(*) FROM cust GROUP BY 1").fetchall())
        monthly = []
        for m in sorted(monthly_orders):
            if monthly_orders[m] >= MIN_MONTH_ORDERS:
                new = monthly_new.get(m, 0)
                monthly.append({"month": format_month_name(m), "new_customers": new,
                                "returning_orders": max(0, monthly_orders[m] - new)})

        by_state = [dict(r) for r in conn.execute("""
            SELECT state, COUNT(*) AS customers, ROUND(SUM(spend), 2) AS revenue, ROUND(AVG(orders), 2) AS avg_orders
            FROM cust WHERE state IS NOT NULL GROUP BY state ORDER BY customers DESC LIMIT 10
        """).fetchall()]

        top_customers = [dict(r) for r in conn.execute("""
            SELECT uid AS customer_id, state, orders, ROUND(spend, 2) AS spend, substr(last_ts, 1, 10) AS last_purchase
            FROM cust ORDER BY spend DESC LIMIT 10
        """).fetchall()]

        return {"available": True, "kpis": kpis, "orders_distribution": orders_dist, "recency": recency,
                "monthly": monthly, "by_state": by_state, "top_customers": top_customers,
                "reference_date": (ref or "")[:10],
                "notes": ["Canceled and unavailable orders are excluded, so totals here can differ slightly from the dashboard's total revenue."]}
    except Exception as e:
        print(f"❌ Customer overview error: {e}")
        return _section_unavailable("Customer analysis could not be computed from this database.")
    finally:
        conn.close()


def fetch_customer_detail(customer_id):
    cid = (customer_id or "").strip()
    if not ID_PATTERN.match(cid):
        return {"found": False, "note": "Enter at least 6 characters of a customer ID (letters, digits, - or _ only)."}
    conn = get_db_connection()
    try:
        # exact-prefix match with substr(), so '_' / '%' in the input are never wildcards
        matches = [r[0] for r in conn.execute(
            "SELECT DISTINCT customer_unique_id FROM customers WHERE substr(customer_unique_id, 1, ?) = ? LIMIT 6",
            (len(cid), cid)).fetchall()]
        if not matches:
            return {"found": False, "note": "No customer matches that ID."}
        if len(matches) > 1:
            return {"found": False, "note": "Several customers start with that ID. Type more characters.", "matches": matches[:5]}
        uid = matches[0]

        ocols = set(_table_columns(conn, "orders"))
        delivery = ""
        if {"order_delivered_customer_date", "order_purchase_timestamp"} <= ocols:
            delivery = ", ROUND(julianday(o.order_delivered_customer_date) - julianday(o.order_purchase_timestamp), 1) AS delivery_days"
        rows = [dict(r) for r in conn.execute(f"""
            SELECT o.order_id AS order_id, o.order_status AS status,
                   substr(o.order_purchase_timestamp, 1, 10) AS purchased,
                   ROUND(SUM(p.payment_value), 2) AS total, c.customer_state AS state{delivery}
            FROM orders o JOIN customers c ON o.customer_id = c.customer_id
            LEFT JOIN payments p ON p.order_id = o.order_id
            WHERE c.customer_unique_id = ?
            GROUP BY o.order_id ORDER BY o.order_purchase_timestamp DESC LIMIT 200
        """, (uid,)).fetchall()]

        counted = [r for r in rows if (r["status"] or "") not in ("canceled", "unavailable")]
        spend = round(sum(r["total"] or 0 for r in counted), 2)
        dates = [r["purchased"] for r in counted if r["purchased"]]

        favourite = None
        try:
            fav = conn.execute("""
                SELECT p.product_category_name AS cat, COUNT(*) AS n
                FROM orders o JOIN customers c ON o.customer_id = c.customer_id
                JOIN order_items oi ON oi.order_id = o.order_id
                JOIN products p ON p.product_id = oi.product_id
                WHERE c.customer_unique_id = ? AND p.product_category_name IS NOT NULL
                GROUP BY cat ORDER BY n DESC LIMIT 1
            """, (uid,)).fetchone()
            favourite = fav["cat"] if fav else None
        except Exception:
            pass

        return {"found": True,
                "customer": {"customer_id": uid, "state": rows[0]["state"] if rows else None,
                             "orders": len(counted), "all_orders": len(rows), "total_spend": spend,
                             "avg_order_value": round(spend / len(counted), 2) if counted else None,
                             "first_purchase": min(dates) if dates else None,
                             "last_purchase": max(dates) if dates else None,
                             "favourite_category": favourite},
                "orders": rows}
    except Exception as e:
        print(f"❌ Customer detail error: {e}")
        return {"found": False, "note": "Customer details could not be loaded from this database."}
    finally:
        conn.close()


# ----------------------------- Sellers ----------------------------------
def fetch_seller_performance():
    conn = get_db_connection()
    try:
        oi_cols = set(_table_columns(conn, "order_items"))
        if not {"seller_id", "order_id", "price"} <= oi_cols:
            return _section_unavailable("The order_items table has no seller_id / price columns, so seller performance can't be analysed with this database.")

        ocols = set(_table_columns(conn, "orders"))
        reviews_table = _find_table_with_columns(conn, ["review_score", "order_id"])
        has_dates = {"order_delivered_customer_date", "order_estimated_delivery_date"} <= ocols
        has_seller_state = "sellers" in _table_names(conn) and {"seller_id", "seller_state"} <= set(_table_columns(conn, "sellers"))
        ok_status = "COALESCE(o.order_status, '') NOT IN ('canceled', 'unavailable')"
        seller_orders = (f"(SELECT DISTINCT oi.seller_id AS seller_id, oi.order_id AS order_id FROM order_items oi "
                         f"JOIN orders o ON o.order_id = oi.order_id WHERE {ok_status} AND oi.seller_id IS NOT NULL)")

        sellers = {}
        for r in conn.execute(f"""
            SELECT oi.seller_id AS seller_id, COUNT(DISTINCT oi.order_id) AS orders, COUNT(*) AS items,
                   ROUND(SUM(oi.price), 2) AS revenue
            FROM order_items oi JOIN orders o ON o.order_id = oi.order_id
            WHERE {ok_status} AND oi.seller_id IS NOT NULL
            GROUP BY oi.seller_id
        """).fetchall():
            sellers[r["seller_id"]] = {"seller_id": r["seller_id"], "state": None, "orders": r["orders"],
                                       "items": r["items"], "revenue": r["revenue"],
                                       "avg_review": None, "late_pct": None}
        if not sellers:
            return _section_unavailable("No seller sales were found.")

        notes = []
        if reviews_table:
            for r in conn.execute(f"""
                SELECT so.seller_id AS seller_id, ROUND(AVG(r.review_score), 2) AS avg_review
                FROM {seller_orders} so JOIN "{reviews_table}" r ON r.order_id = so.order_id
                WHERE r.review_score IS NOT NULL GROUP BY so.seller_id
            """).fetchall():
                sellers[r["seller_id"]]["avg_review"] = r["avg_review"]
        else:
            notes.append("No reviews table was found, so seller review scores are not shown.")

        if has_dates:
            for r in conn.execute(f"""
                SELECT so.seller_id AS seller_id,
                       ROUND(AVG(date(o.order_delivered_customer_date) > date(o.order_estimated_delivery_date)) * 100, 1) AS late_pct
                FROM {seller_orders} so JOIN orders o ON o.order_id = so.order_id
                WHERE julianday(o.order_delivered_customer_date) IS NOT NULL
                  AND julianday(o.order_estimated_delivery_date) IS NOT NULL
                GROUP BY so.seller_id
            """).fetchall():
                sellers[r["seller_id"]]["late_pct"] = r["late_pct"]
        else:
            notes.append("No delivery / estimated-delivery dates were found, so late-delivery rates are not shown.")

        if has_seller_state:
            for r in conn.execute("SELECT seller_id, seller_state FROM sellers").fetchall():
                if r["seller_id"] in sellers:
                    sellers[r["seller_id"]]["state"] = r["seller_state"]
        else:
            notes.append("No sellers table with seller_state was found, so the by-state view is not shown.")

        rows = list(sellers.values())
        total_revenue = sum(r["revenue"] for r in rows)
        by_revenue = sorted(rows, key=lambda r: r["revenue"], reverse=True)
        qualifying = [r for r in rows if r["orders"] >= MIN_SELLER_ORDERS]
        reviewed = [r["avg_review"] for r in qualifying if r["avg_review"] is not None]

        by_state = []
        if has_seller_state:
            groups = {}
            for r in rows:
                if r["state"]:
                    g = groups.setdefault(r["state"], {"state": r["state"], "sellers": 0, "revenue": 0.0})
                    g["sellers"] += 1
                    g["revenue"] = round(g["revenue"] + r["revenue"], 2)
            by_state = sorted(groups.values(), key=lambda g: g["revenue"], reverse=True)[:10]

        return {
            "available": True,
            "min_orders_for_ranking": MIN_SELLER_ORDERS,
            "kpis": {
                "sellers": len(rows), "total_revenue": round(total_revenue, 2),
                "top10_share_pct": round(100.0 * sum(r["revenue"] for r in by_revenue[:10]) / total_revenue, 1) if total_revenue else 0.0,
                "avg_review": round(sum(reviewed) / len(reviewed), 2) if reviewed else None,
                "ranked_sellers": len(qualifying),
            },
            "top_sellers": by_revenue[:10],
            "by_state": by_state,
            "lowest_rated": sorted([r for r in qualifying if r["avg_review"] is not None], key=lambda r: r["avg_review"])[:5],
            "most_late": sorted([r for r in qualifying if r["late_pct"] is not None], key=lambda r: r["late_pct"], reverse=True)[:5],
            "notes": notes,
        }
    except Exception as e:
        print(f"❌ Seller performance error: {e}")
        return _section_unavailable("Seller performance could not be computed from this database.")
    finally:
        conn.close()


@router.get("/delivery-analysis")
def get_delivery_analysis():
    return _cached_section("delivery", fetch_delivery_analysis)


@router.get("/customer-overview")
def get_customer_overview():
    return _cached_section("customers", fetch_customer_overview)


@router.get("/customer-detail")
def get_customer_detail(customer_id: str = ""):
    return fetch_customer_detail(customer_id)


@router.get("/seller-performance")
def get_seller_performance():
    return _cached_section("sellers", fetch_seller_performance)


@router.get("/system-info")
def get_system_info():
    """Lets the UI show what is ACTUALLY answering chat questions, instead of a
    hard-coded model name."""
    return {"ai_enabled": GEMINI_ENABLED, "ai_model": GEMINI_MODEL if GEMINI_ENABLED else None}


@router.get("/ask-ai")
def ask_ai(question: str):
    llm_result = classify_intent_with_llm(question)
    if llm_result:
        intent = map_llm_result_to_intent(llm_result)
        source = "gemini"
    else:
        intent = classify_intent_fallback(question)
        source = "rules"

    endpoint, params = INTENT_ENDPOINT_MAP.get(intent, INTENT_ENDPOINT_MAP["default"])
    answer_text = generate_answer_text(intent, question)

    return {
        "answer": answer_text,
        "intent": intent,
        "endpoint": endpoint,
        "params": params,
        "classified_by": source
    }