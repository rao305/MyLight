import json

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


def make_replay(root, name="demo", n=3):
    d = root / name
    (d / "frames").mkdir(parents=True)
    rows = []
    for i in range(n):
        green = i < 2
        rows.append(
            {
                "index": i,
                "name": f"{i}.jpg",
                "timestamp": i * 0.5,
                "movement": "LEFT",
                "signals": [
                    {
                        "track_id": 1,
                        "box": [1, 1, 5, 9],
                        "color": "RED",
                        "governing": True,
                        "temporal_state": "UNKNOWN" if i == 0 else "STEADY_RED",
                        "association_score": 0.9,
                        "shape": "ARROW",
                        "direction": "LEFT",
                    }
                ],
                "baseline_a": {"color": "GREEN", "abstained": False, "selected": 0, "reason": "g"},
                "baseline_b": {"color": "RED", "abstained": False, "selected": 0, "reason": "b"},
                "mylight": {
                    "color": "RED" if green else "UNKNOWN",
                    "abstained": not green,
                    "governing": [0],
                    "reason": "r",
                    "confidence": 0.9,
                },
                "latency_ms": {"detection": 100.0 + i, "total": 120.0 + i},
            }
        )
        cv2.imwrite(str(d / "frames" / f"{i:06d}.jpg"), np.zeros((8, 8, 3), np.uint8))
    (d / "predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return d


@pytest.fixture
def client(tmp_path, monkeypatch):
    make_replay(tmp_path)
    monkeypatch.setenv("MYLIGHT_REPLAY_ROOT", str(tmp_path))
    from app.server import app

    return TestClient(app)


def test_index_and_health(client):
    assert client.get("/").status_code == 200
    assert "MyLight" in client.get("/").text
    assert client.get("/api/health").json()["mode"] == "offline replay only"
    assert "not" in client.get("/api/disclaimer").json()["text"]
    assert client.get("/static/app.js").status_code == 200


def test_list_and_frames(client):
    reps = client.get("/api/replays").json()
    assert reps[0]["name"] == "demo" and reps[0]["frames"] == 3
    page = client.get("/api/replays/demo/frames?offset=1&limit=1").json()
    assert page["total"] == 3 and page["frames"][0]["index"] == 1
    assert client.get("/api/replays/demo/frames/2").json()["mylight"]["abstained"] is True
    img = client.get("/api/replays/demo/frames/0/image")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"


def test_timeline_latency_summary(client):
    tl = client.get("/api/replays/demo/timeline").json()
    assert [a["mylight"] for a in tl["answers"]] == ["RED", "ABSTAIN"]
    assert tl["disagreement_frames"] == [0, 1, 2]
    assert [t["state"] for t in tl["track_states"]] == ["UNKNOWN", "STEADY_RED"]
    lat = client.get("/api/replays/demo/latency").json()
    assert lat["percentiles"]["total"]["p50"] == 121.0
    assert client.get("/api/replays/demo/summary").json()["mylight_answers"] == {
        "RED": 2,
        "ABSTAIN": 1,
    }


def test_bad_names_and_missing(client):
    assert client.get("/api/replays/..%2Fetc/frames").status_code in (400, 404)
    assert client.get("/api/replays/missing/frames").status_code == 404
    assert client.get("/api/replays/demo/frames/99").status_code == 404
    assert client.get("/api/replays/demo/video").status_code == 404
    r = client.post("/api/replays", json={"input": "/nope", "name": "x"})
    assert r.status_code == 400
