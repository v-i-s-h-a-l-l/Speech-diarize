"""The model service's API. The gateway passes /diarize and /health requests here."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from audio import BadAudio, read_audio
from diarize_runtime import Diarizer
from jobs import Busy, Jobs

MODELS = Path(__file__).parent / "models"
MAX_BYTES = 100 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    app.state.jobs = Jobs(lambda: Diarizer(MODELS))
    yield


app = FastAPI(title="Who spoke when", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def missing_file(request, problem):
    return JSONResponse({"detail": "Send an audio file in a form field called 'file'."}, status_code=422)


@app.post("/diarize", status_code=202)
def start(file: UploadFile = File()):
    """Check the recording, put it in the queue and return a job ID."""
    jobs = app.state.jobs
    if not jobs.ready:
        raise HTTPException(503, "The models are still loading. Try again in a few seconds.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file is larger than 100 MB. Choose a smaller one.")
    try:
        job = jobs.add(read_audio(data))
    except BadAudio as problem:
        raise HTTPException(400, str(problem))
    except Busy:
        raise HTTPException(503, "Too many recordings are waiting. Try again in a minute.")
    return {"job_id": job.id}


@app.get("/diarize/{job_id}")
def result(job_id: str):
    """Progress while the job runs, then who spoke when."""
    job = app.state.jobs.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "There is no job with this ID. Results are lost when the service restarts.")
    answer = {"job_id": job.id, "status": job.status, "progress": job.progress, "message": job.message,
              "duration": job.seconds}
    if job.status == "done":
        answer["speakers"] = len({s["speaker"] for s in job.segments})
        answer["segments"] = job.segments
    return answer


@app.get("/health")
def health():
    """Whether the service can take work, and which models it runs."""
    jobs = app.state.jobs
    if jobs.problem:
        return {"ready": False, "status": f"The models could not be loaded: {jobs.problem}", "models": {}}
    if not jobs.ready:
        return {"ready": False, "status": "loading", "models": {}}
    detector, grouping = jobs.diarizer.detector.config, jobs.diarizer.config
    return {"ready": True, "status": "ready", "models": {
        "speech_detector": {"version": detector["version"], "parameters": detector["parameters"]},
        "speaker_model": {"name": grouping["speaker_model"]},
        "speaker_grouping": {"version": grouping["version"], "window_seconds": grouping["window_seconds"],
                             "threshold": grouping.get("threshold")},
    }}
