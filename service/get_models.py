"""Run once while the image is built: fetch the speaker model if it is missing, then check that everything loads."""
import sys
import urllib.request
from pathlib import Path

import numpy as np

MODELS = Path(__file__).parent / "models"
COMMITTED = ("speech_detector.onnx", "speech_detector.json", "diarizer.json", "speaker_space.npz")


def fetch(url, target):
    if not url or "YOUR-USERNAME" in url:
        sys.exit("SPEAKER_MODEL_URL is not set. Put your GitHub release link in docker-compose.yml, "
                 "or copy speaker_model.onnx into service/models.")
    print("Downloading", url, flush=True)
    partial = target.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, partial)
    except OSError as problem:
        sys.exit(f"Could not download the speaker model: {problem}\nCheck that the release is public and the link is right.")
    partial.replace(target)


def main(url):
    missing = [name for name in COMMITTED if not (MODELS / name).exists()]
    if missing:
        sys.exit(f"Missing from service/models: {', '.join(missing)}")
    speaker_model = MODELS / "speaker_model.onnx"
    if not speaker_model.exists():
        fetch(url, speaker_model)

    from diarize_runtime import Diarizer, SR
    diarizer = Diarizer(MODELS)
    size = int(diarizer.config["window_seconds"] * SR)
    voice = diarizer.run(np.zeros((1, size), np.float32))
    assert voice.shape == (1, len(diarizer.centre)), "The speaker model does not match speaker_space.npz"
    diarizer(np.zeros(SR, np.float32))
    print("All models load and run")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
