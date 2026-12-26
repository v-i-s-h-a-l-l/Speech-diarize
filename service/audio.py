"""Turn an uploaded file into the audio the models expect, or explain why that is not possible."""
import io

import av
import numpy as np

from vad_runtime import SR

MAX_SECONDS = 180
MIN_SECONDS = 0.5


class BadAudio(Exception):
    """The message is shown to the user as it is."""


def read_audio(data):
    """Decode any common audio format to 16 kHz mono, with values between -1 and 1."""
    if not data:
        raise BadAudio("The file is empty. Choose a recording with sound in it.")
    try:
        with av.open(io.BytesIO(data)) as container:
            if not container.streams.audio:
                raise BadAudio("This file has no audio track. Choose a sound recording.")
            wav = decode(container)
    except av.FFmpegError:
        raise BadAudio("This file could not be read as audio. Use WAV, MP3, M4A, FLAC or OGG.") from None
    if len(wav) < MIN_SECONDS * SR:
        raise BadAudio("The recording is shorter than half a second. Choose a longer one.")
    return wav


def decode(container):
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SR)
    pieces, samples = [], 0
    for frame in container.decode(audio=0):
        for part in resampler.resample(frame):
            pieces.append(part.to_ndarray()[0])
            samples += len(pieces[-1])
        if samples > (MAX_SECONDS + 0.5) * SR:      # stop early, so a huge file cannot fill the memory
            raise BadAudio("The recording is longer than 3 minutes. Cut it to 3 minutes or less.")
    pieces += [part.to_ndarray()[0] for part in resampler.resample(None)]
    wav = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
    return np.nan_to_num(wav.astype(np.float32))
