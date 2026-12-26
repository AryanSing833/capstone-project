from pathlib import Path

import pandas as pd

from src.models import train_models


def _feature_frame(storm_count: int = 5, observations: int = 4) -> pd.DataFrame:
    rows = []
    for storm_number in range(storm_count):
        for observation in range(observations):
            rows.append(
                {
                    "storm_id": f"storm-{storm_number}",
                    "timestamp": pd.Timestamp("2020-01-01") + pd.Timedelta(hours=6 * observation),
                    "latitude": 10.0 + storm_number + observation * 0.5,
                    "longitude": 70.0 + storm_number + observation * 0.5,
                    "wind_kt": 30.0 + storm_number + observation,
                    "pressure_hpa": 1000.0 - storm_number - observation,
                    "grade": "D" if storm_number % 2 == 0 else "CS",
                }
            )
    return pd.DataFrame(rows)


def test_build_features_calculates_lagged_and_motion_features():
    features = train_models.build_features(_feature_frame(storm_count=1, observations=3))

    assert features.loc[0, "wind_change_6h"] != features.loc[0, "wind_change_6h"]
    assert features.loc[2, "wind_change_6h"] == 2.0
    assert features.loc[1, "translation_speed_kt"] > 0
    assert 0 <= features.loc[1, "movement_direction_deg"] <= 360


def test_split_keeps_storms_in_one_partition():
    training, validation, testing = train_models._split(
        train_models.build_features(_feature_frame())
    )

    assert set(training["storm_id"]).isdisjoint(validation["storm_id"])
    assert set(training["storm_id"]).isdisjoint(testing["storm_id"])
    assert set(validation["storm_id"]).isdisjoint(testing["storm_id"])
    assert len(training) + len(validation) + len(testing) == 20


def test_train_clusters_writes_model_and_reports_members(tmp_path: Path):
    frame = train_models.build_features(_feature_frame())

    report = train_models.train_clusters(frame, tmp_path)

    assert (tmp_path / "clusters_kmeans.joblib").exists()
    assert report["clusters"] == 4
    assert sum(report["members"].values()) == 5


def test_train_all_writes_report_and_orchestrates_stages(tmp_path, monkeypatch):
    input_path = tmp_path / "input.csv"
    _feature_frame().to_csv(input_path, index=False)
    calls = []

    def fake_stage(name, result):
        def stage(frame, model_dir):
            calls.append((name, len(frame), model_dir))
            return result

        return stage

    monkeypatch.setattr(train_models, "train_intensity", fake_stage("intensity", {"metrics": []}))
    monkeypatch.setattr(train_models, "train_category", fake_stage("category", {"metrics": [], "classes": []}))
    monkeypatch.setattr(train_models, "train_path", fake_stage("path", {"metrics": []}))
    monkeypatch.setattr(train_models, "train_clusters", fake_stage("clustering", {"clusters": 1}))

    report = train_models.train_all(input_path, tmp_path / "outputs")

    assert [name for name, _, _ in calls] == ["intensity", "category", "path", "clustering"]
    assert report["data"]["storms"] == 5
    assert (tmp_path / "outputs" / "model_metrics.json").exists()