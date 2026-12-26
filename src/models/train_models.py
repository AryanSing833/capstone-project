"""Train leakage-safe baseline cyclone models on normalized IMD tracks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import OUTPUT_DIR


FEATURES = [
    "latitude",
    "longitude",
    "wind_kt",
    "pressure_hpa",
    "wind_change_6h",
    "pressure_change_6h",
    "translation_speed_kt",
    "movement_direction_deg",
]


def _bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lat2 = math.radians(lat1), math.radians(lat2)
    delta_lon = math.radians(lon2 - lon1)
    return (math.degrees(math.atan2(
        math.sin(delta_lon) * math.cos(lat2),
        math.cos(lat1) * math.sin(lat2)
        - math.sin(lat1) * math.cos(lat2) * math.cos(delta_lon),
    )) + 360) % 360


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    lat1, lat2 = math.radians(lat1), math.radians(lat2)
    delta_lat = lat2 - lat1
    delta_lon = math.radians(lon2 - lon1)
    value = math.sin(delta_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(value))


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    frame = frame.sort_values(["storm_id", "timestamp"])
    grouped = frame.groupby("storm_id", group_keys=False)
    frame["wind_change_6h"] = grouped["wind_kt"].diff(2)
    frame["pressure_change_6h"] = grouped["pressure_hpa"].diff(2)
    previous_lat = grouped["latitude"].shift(1)
    previous_lon = grouped["longitude"].shift(1)
    frame["_previous_lat"] = previous_lat
    frame["_previous_lon"] = previous_lon
    hours = grouped["timestamp"].diff().dt.total_seconds().div(3600)
    frame["translation_speed_kt"] = (
        frame.apply(
            lambda row: np.nan
            if pd.isna(row["latitude"])
            else _distance_km(
                row["latitude"], row["longitude"],
                row["_previous_lat"], row["_previous_lon"],
            ) * 0.539957,
            axis=1,
        ) / hours
    )
    frame["movement_direction_deg"] = frame.apply(
        lambda row: np.nan
        if pd.isna(row["_previous_lat"])
        else _bearing(
            row["_previous_lat"], row["_previous_lon"],
            row["latitude"], row["longitude"],
        ),
        axis=1,
    )
    return frame.drop(columns=["_previous_lat", "_previous_lon"], errors="ignore")


def _split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = frame["storm_id"]
    first, rest = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(frame, groups=groups))
    train_groups = set(frame.iloc[first]["storm_id"])
    test_groups = set(frame.iloc[rest]["storm_id"])
    train_index, validation_index = next(
        GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(
            frame[frame["storm_id"].isin(train_groups)],
            groups=frame[frame["storm_id"].isin(train_groups)]["storm_id"],
        )
    )
    training = frame[frame["storm_id"].isin(train_groups)].iloc[train_index]
    validation = frame[frame["storm_id"].isin(train_groups)].iloc[validation_index]
    testing = frame[frame["storm_id"].isin(test_groups)]
    return training, validation, testing


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else float("nan"),
    }


def train_intensity(frame: pd.DataFrame, model_dir: Path) -> dict[str, Any]:
    rows = []
    for horizon in (6, 12, 24):
        target = frame[["storm_id", "timestamp", "wind_kt"]].copy()
        target["target_time"] = target["timestamp"] + pd.Timedelta(hours=horizon)
        future = target.assign(target_timestamp=target["target_time"]).rename(
            columns={"wind_kt": "target_wind_kt"}
        )
        joined = pd.merge_asof(
            frame.sort_values("timestamp"),
            future.sort_values("target_timestamp"),
            left_on="timestamp",
            right_on="target_timestamp",
            by="storm_id",
            direction="forward",
            tolerance=pd.Timedelta(minutes=1),
        )
        joined = joined.dropna(subset=FEATURES + ["target_wind_kt"])
        if joined.empty:
            continue
        training, _, testing = _split(joined)
        x_train, x_test = training[FEATURES], testing[FEATURES]
        y_train, y_test = training["target_wind_kt"], testing["target_wind_kt"]
        models = {
            "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
            "random_forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
            "gradient_boosting": GradientBoostingRegressor(random_state=42),
        }
        for name, model in models.items():
            model.fit(x_train, y_train)
            predicted = model.predict(x_test)
            result = _metrics(y_test.to_numpy(), predicted)
            result.update({"model": name, "horizon_hours": horizon, "samples": len(y_test)})
            rows.append(result)
            joblib.dump(model, model_dir / f"intensity_{horizon}h_{name}.joblib")
        persistence = _metrics(y_test.to_numpy(), testing["wind_kt"].to_numpy())
        persistence.update({"model": "persistence", "horizon_hours": horizon, "samples": len(y_test)})
        rows.append(persistence)
    return {"metrics": rows}


def train_category(frame: pd.DataFrame, model_dir: Path) -> dict[str, Any]:
    data = frame.dropna(subset=FEATURES + ["grade"]).copy()
    training, _, testing = _split(data)
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
    }
    results = []
    for name, model in models.items():
        model.fit(training[FEATURES], training["grade"])
        predicted = model.predict(testing[FEATURES])
        results.append({
            "model": name,
            "accuracy": float(accuracy_score(testing["grade"], predicted)),
            "f1_weighted": float(f1_score(testing["grade"], predicted, average="weighted", zero_division=0)),
            "samples": len(testing),
        })
        joblib.dump(model, model_dir / f"category_{name}.joblib")
    return {"metrics": results, "classes": sorted(data["grade"].unique())}


def train_path(frame: pd.DataFrame, model_dir: Path) -> dict[str, Any]:
    current = frame.sort_values(["storm_id", "timestamp"]).copy()
    future = current[["storm_id", "timestamp", "latitude", "longitude"]].copy()
    future["target_timestamp"] = future["timestamp"]
    future = future.rename(
        columns={
            "latitude": "target_latitude",
            "longitude": "target_longitude",
        }
    )
    current["target_timestamp"] = current["timestamp"] + pd.Timedelta(hours=12)
    data = pd.merge_asof(
        current.sort_values("target_timestamp"),
        future.sort_values("target_timestamp"),
        on="target_timestamp",
        by="storm_id",
        direction="forward",
        tolerance=pd.Timedelta(minutes=1),
        suffixes=("", "_future"),
    )
    data = data.dropna(subset=FEATURES + ["target_latitude", "target_longitude"])
    training, _, testing = _split(data)
    model = MultiOutputRegressor(RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
    model.fit(training[FEATURES], training[["target_latitude", "target_longitude"]])
    predicted = model.predict(testing[FEATURES])
    errors = [
        _distance_km(row.latitude, row.longitude, pred[0], pred[1])
        for row, pred in zip(testing.itertuples(), predicted)
    ]
    joblib.dump(model, model_dir / "path_12h_random_forest.joblib")
    return {"metrics": [{"model": "random_forest", "horizon_hours": 12, "mean_geodesic_error_km": float(np.mean(errors)), "samples": len(errors)}]}


def train_clusters(frame: pd.DataFrame, model_dir: Path) -> dict[str, Any]:
    grouped = frame.groupby("storm_id")
    summary = grouped.agg(
        max_wind_kt=("wind_kt", "max"),
        min_pressure_hpa=("pressure_hpa", "min"),
        duration_hours=("timestamp", lambda values: (values.max() - values.min()).total_seconds() / 3600),
        mean_latitude=("latitude", "mean"),
        mean_longitude=("longitude", "mean"),
    ).dropna()
    features = summary.columns.tolist()
    model = make_pipeline(StandardScaler(), KMeans(n_clusters=min(4, len(summary)), random_state=42, n_init=20))
    labels = model.fit_predict(summary[features])
    summary["cluster"] = labels
    joblib.dump(model, model_dir / "clusters_kmeans.joblib")
    return {"clusters": int(summary["cluster"].nunique()), "members": summary["cluster"].value_counts().sort_index().to_dict(), "features": features}


def train_all(input_path: Path, output_dir: Path) -> dict[str, Any]:
    frame = pd.read_csv(input_path, parse_dates=["timestamp"])
    frame = build_features(frame)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    usable = frame.dropna(subset=["wind_kt", "pressure_hpa"] + FEATURES)
    report = {
        "data": {"rows": len(frame), "usable_rows": len(usable), "storms": int(frame["storm_id"].nunique())},
        "intensity": train_intensity(usable, model_dir),
        "category": train_category(usable, model_dir),
        "path": train_path(usable, model_dir),
        "clustering": train_clusters(frame, model_dir),
        "limitations": [
            "This baseline does not use ADT-HURSAT features.",
            "The leakage-safe IBTrACS training extract is restricted to 2010 onward and excludes interpolated wind and pressure rows.",
            "Path prediction is a 12-hour two-observation (6-hour steps) baseline.",
        ],
    }
    report_path = output_dir / "model_metrics.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=OUTPUT_DIR / "processed" / "imd_best_track.csv")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    report = train_all(args.input, args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
