"""Speech detection at run time. Needs NumPy; SpeechDetector also needs ONNX Runtime."""
import json
import numpy as np

SR = 16000      # samples per second; mono audio, values between -1 and 1
HOP = 160       # one decision every 10 ms


def level_gain(wav):
    """Gain that brings a recording to a standard loudness. Near-silent files are not boosted without limit."""
    rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64)))) if len(wav) else 0.0
    return 0.05 / max(rms, 1e-4)


def sliding_probs(predict, wav, window_seconds, batch=16):
    """Run `predict` on half-overlapping windows and blend them into one probability per 10 ms."""
    n = len(wav) // HOP
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    size = min(n, int(window_seconds * SR) // HOP)
    starts = list(range(0, n - size + 1, max(1, size // 2)))
    if starts[-1] != n - size:
        starts.append(n - size)                     # last window ends exactly at the end
    # Frames near a window edge have less context, so they count for less.
    weight = np.minimum(np.arange(1, size + 1), np.arange(size, 0, -1)).astype(np.float32)
    total, norm = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for b in range(0, len(starts), batch):
        part = starts[b:b + batch]
        x = np.stack([wav[s * HOP:(s + size) * HOP] for s in part]).astype(np.float32)
        for s, p in zip(part, predict(x)):
            total[s:s + size] += p * weight
            norm[s:s + size] += weight
    return total / norm


def runs(mask):
    """Start and end (exclusive) of every run of True values."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0]))
    return edges[0::2], edges[1::2]


def find_regions(score, onset, offset):
    """Regions that stay above `offset` and reach `onset` at least once."""
    s, e = runs(score >= offset)
    if len(s):
        hits = np.r_[0, np.cumsum(score >= onset)]
        keep = hits[e] > hits[s]
        s, e = s[keep], e[keep]
    return s, e


def tidy(s, e, n, pad, min_gap, min_speech):
    """Widen each region by `pad`, fill gaps up to `min_gap`, then drop segments under `min_speech`."""
    if len(s):
        s, e = np.maximum(s - pad, 0), np.minimum(e + pad, n)
        split = s[1:] - e[:-1] > min_gap
        s, e = s[np.r_[True, split]], e[np.r_[split, True]]
        keep = e - s >= min_speech
        s, e = s[keep], e[keep]
    return s, e


def clean(score, onset, offset, pad, min_gap, min_speech):
    """Turn frame scores into speech segments. All results and lengths are in 10 ms frames."""
    return tidy(*find_regions(score, onset, offset), len(score), pad, min_gap, min_speech)


def energy_score(wav):
    """Baseline: loudness in dB above the recording's own quiet level, smoothed over 90 ms."""
    n = len(wav) // HOP
    if n == 0:
        return np.zeros(0)
    power = np.square(wav[:n * HOP].reshape(n, HOP).astype(np.float64)).mean(1)
    power = np.convolve(np.pad(power, 4, mode="edge"), np.ones(9) / 9, mode="valid")
    db = 10 * np.log10(power + 1e-10)
    return db - np.percentile(db, 10)


class SpeechDetector:
    """detector = SpeechDetector("speech_detector.onnx", "speech_detector.json")
    detector(wav) -> [(start_seconds, end_seconds), ...]"""

    def __init__(self, model_path, config_path, threads=0):
        import onnxruntime as ort
        with open(config_path) as f:
            self.config = json.load(f)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads      # 0 lets ONNX Runtime decide
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])

    def probs(self, wav):
        run = lambda x: self.session.run(None, {"audio": x})[0]
        return sliding_probs(run, wav * np.float32(level_gain(wav)), self.config["window_seconds"], batch=4)

    def __call__(self, wav):
        s, e = clean(self.probs(wav), **self.config["cleanup"])
        return [(float(a) * HOP / SR, float(b) * HOP / SR) for a, b in zip(s, e)]
