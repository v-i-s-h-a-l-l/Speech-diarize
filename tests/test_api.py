"""The API contract and the messages people see, using a fake model so the tests run in seconds."""
import io
import time
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as service


class FakeDiarizer:
    config = {"version": "test", "speaker_model": "fake", "window_seconds": 1.5, "threshold": 0.2}
    detector = type("Detector", (), {"config": {"version": "test", "parameters": 1}})

    def __init__(self, folder):
        pass

    def __call__(self, wav, progress=None):
        progress(0.5)
        if np.abs(wav).max() > 0.95:
            raise RuntimeError("made to fail")
        return [{"speaker": "Speaker 1", "start": 0.0, "end": round(len(wav) / 16000, 2)}]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(service, "Diarizer", FakeDiarizer)
    with TestClient(service.app) as client:
        while not client.get("/health").json()["ready"]:
            time.sleep(0.01)
        yield client


def recording(seconds, rate=16000, channels=1, level=0.1):
    tone = level * np.sin(2 * np.pi * 220 * np.arange(int(seconds * rate)) / rate)
    file = io.BytesIO()
    with wave.open(file, "wb") as w:
        w.setnchannels(channels); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(np.repeat((tone * 32767).astype("<i2"), channels).tobytes())
    return file.getvalue()


def send(client, data, name="meeting.wav"):
    return client.post("/diarize", files={"file": (name, data)})


def finished(client, job_id):
    for _ in range(200):
        job = client.get(f"/diarize/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.01)
    pytest.fail("the job never finished")


def test_a_recording_becomes_segments(client):
    answer = send(client, recording(2, rate=44100, channels=2))
    assert answer.status_code == 202
    job = finished(client, answer.json()["job_id"])
    assert job["status"] == "done" and job["progress"] == 1.0
    assert job["segments"] == [{"speaker": "Speaker 1", "start": 0.0, "end": pytest.approx(2, abs=0.05)}]


def test_health_names_the_models(client):
    health = client.get("/health").json()
    assert health["ready"] is True
    assert set(health["models"]) == {"speech_detector", "speaker_model", "speaker_grouping"}


@pytest.mark.parametrize("data, words", [
    (b"", "empty"),
    (b"this is not audio at all" * 50, "could not be read"),
    (recording(0.2), "shorter than half a second"),
    (recording(182), "longer than 3 minutes"),
])
def test_bad_recordings_get_a_clear_message(client, data, words):
    answer = send(client, data)
    assert answer.status_code == 400
    assert words in answer.json()["detail"]


def test_exactly_three_minutes_is_allowed(client):
    assert send(client, recording(180)).status_code == 202


def test_missing_file_and_unknown_job(client):
    assert "'file'" in client.post("/diarize").json()["detail"]
    unknown = client.get("/diarize/nothing-here")
    assert unknown.status_code == 404 and "no job" in unknown.json()["detail"]


def test_one_failed_job_does_not_stop_the_next(client):
    broken = finished(client, send(client, recording(1, level=1.0)).json()["job_id"])
    assert broken["status"] == "failed" and "Try it again" in broken["message"]
    assert finished(client, send(client, recording(1)).json()["job_id"])["status"] == "done"
