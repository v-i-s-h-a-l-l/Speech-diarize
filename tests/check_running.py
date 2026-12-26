"""Checks a running copy from the outside, the way a reviewer would. Needs only Python.

    docker compose up -d --wait
    python tests/check_running.py
"""
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
SAMPLE = Path(__file__).parents[1] / "samples" / "meeting.wav"


def call(path, data=None, name="meeting.wav"):
    headers = {}
    if data is not None:
        edge = "check-running-boundary"
        data = (f'--{edge}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n\r\n'.encode()
                + data + f"\r\n--{edge}--\r\n".encode())
        headers["Content-Type"] = f"multipart/form-data; boundary={edge}"
    try:
        with urllib.request.urlopen(urllib.request.Request(BASE + path, data, headers), timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as problem:
        return problem.code, problem.read()


def check(name, passed, detail=""):
    print(("PASS  " if passed else "FAIL  ") + name, detail)
    if not passed:
        sys.exit(1)


status, page = call("/")
check("the page opens", status == 200 and b"Who spoke when" in page)
health = json.loads(call("/health")[1])
check("the service is ready", health["ready"], json.dumps(health["models"]))

status, body = call("/diarize", b"not audio", "notes.txt")
check("a bad file gets a clear message", status == 400, json.loads(body)["detail"])

began = time.time()
status, body = call("/diarize", SAMPLE.read_bytes())
check("the sample is accepted", status == 202, body.decode())
seen, job = [], {"status": "queued"}
while job["status"] in ("queued", "processing"):
    time.sleep(0.2)
    job = json.loads(call(f"/diarize/{json.loads(body)['job_id']}")[1])
    seen.append(job["progress"])
check("the sample finishes", job["status"] == "done", f"{time.time() - began:.1f} s for {job['duration']:.0f} s of audio")
check("progress only goes up", seen == sorted(seen))
good = all(0 <= s["start"] < s["end"] <= job["duration"] + 0.1 and s["speaker"] for s in job["segments"])
check("segments have a speaker, start and end", bool(job["segments"]) and good,
      f"{job['speakers']} speakers, {len(job['segments'])} segments")
