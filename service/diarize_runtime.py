"""Who spoke when. Needs NumPy, SciPy, ONNX Runtime and vad_runtime.py."""
import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.cluster.vq import kmeans2
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

from vad_runtime import HOP, SR, SpeechDetector
from voice_gate import keep_voiced

BLOCK = 10      # the speaker is decided every 10 frames (0.1 s); speech boundaries stay at 10 ms


def unit(x):
    """Scale every row to length 1, so a dot product is a cosine similarity."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


# ---- 1. Windows and embeddings ----

def make_windows(starts, ends, size, step):
    """Cut speech segments into windows of `size` frames. Shorter segments give one shorter window."""
    windows = []
    for s, e in zip(starts, ends):
        if e - s <= size:
            windows.append((s, e))
        else:
            first = list(range(s, e - size + 1, step))
            if first[-1] != e - size:
                first.append(e - size)              # the last window ends exactly at the end
            windows += [(f, f + size) for f in first]
    return np.array(windows, dtype=int).reshape(-1, 2)


def embed(run, wav, windows, size, batch=16, progress=None):
    """One embedding per window. `run` takes a batch of equally long audio pieces."""
    found = []
    for b in range(0, len(windows), batch):
        part = windows[b:b + batch]
        audio = np.stack([np.resize(wav[s * HOP:e * HOP], size * HOP) for s, e in part])    # repeats short pieces
        found.append(run(audio.astype(np.float32)))
        if progress:
            progress(min(1.0, (b + batch) / len(windows)))
    return np.concatenate(found) if found else np.zeros((0, 192), np.float32)


def project(embeddings, centre, matrix):
    """Move embeddings into the space chosen during tuning."""
    return unit((unit(embeddings) - centre) @ matrix)


# ---- 2. Grouping ----

def build_tree(x):
    """Merge the two most similar groups again and again, comparing groups by average similarity."""
    return linkage(x, "average", metric="cosine") if len(x) > 1 else None


def cut_tree(tree, n, threshold, min_share):
    """Stop merging below `threshold` similarity, then drop groups holding too little speech (label -1)."""
    group = np.zeros(n, int) if tree is None else fcluster(tree, 1 - threshold, "distance") - 1
    size = np.bincount(group)
    keep = np.flatnonzero(size >= max(min_share * n, 1))
    if len(keep) == 0:
        keep = np.array([size.argmax()])
    new = np.full(len(size), -1)
    new[keep] = np.arange(len(keep))
    return new[group]


def spectral_groups(x, neighbours, max_speakers=10):
    """Link each window to its nearest neighbours, then count the groups from the largest eigenvalue gap."""
    n = len(x)
    if n < 4:
        return np.zeros(n, int)
    near = min(n, max(4, int(round(neighbours * n))))
    similarity = x @ x.T
    link = np.zeros((n, n), np.float32)
    np.put_along_axis(link, np.argpartition(-similarity, near - 1, axis=1)[:, :near], 1.0, axis=1)
    link = (link + link.T) / 2
    scale = 1 / np.sqrt(link.sum(1))
    link *= scale[:, None] * scale[None]
    count = min(max_speakers + 1, n - 1)
    if n < 400:
        values, vectors = np.linalg.eigh(link.astype(np.float64))
        values, vectors = values[-count:], vectors[:, -count:]
    else:
        values, vectors = eigsh(link, k=count, which="LA", v0=np.ones(n, np.float32), tol=1e-3)
    order = np.argsort(-values)
    values, vectors = values[order], vectors[:, order]
    k = int(np.argmax(values[:-1] - values[1:])) + 1
    if k == 1:
        return np.zeros(n, int)
    group = kmeans2(unit(vectors[:, :k]).astype(np.float64), k, iter=30, minit="++", seed=0)[1]
    return np.unique(group, return_inverse=True)[1]


# ---- 3. Speaker for every moment ----

def cover_matrix(windows, n_frames):
    """How strongly each window counts for each 0.1 s block. The middle of a window counts most."""
    blocks = -(-n_frames // BLOCK)
    rows, cols, vals = [], [], []
    for w, (s, e) in enumerate(windows):
        b = np.arange(s // BLOCK, min(-(-e // BLOCK), blocks))
        middle = (b + 0.5) * BLOCK
        rows.append(b); cols.append(np.full(len(b), w))
        vals.append(np.maximum(1 - np.abs(middle - (s + e) / 2) / ((e - s) / 2 + BLOCK), 0.05))
    if not rows:
        return csr_matrix((blocks, 0))
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (blocks, len(windows)))


def label_frames(x, group, cover, is_speech):
    """Speaker number for every 10 ms frame, or -1 where there is no speech."""
    label = np.full(len(is_speech), -1)
    if len(x) == 0:
        return label
    centres = unit(np.stack([x[group == g].mean(0) for g in range(group.max() + 1)]))
    best = np.asarray(cover @ (x @ centres.T)).argmax(1)
    label[is_speech] = np.repeat(best, BLOCK)[:len(is_speech)][is_speech]
    return label


def to_turns(label):
    """Turn frame labels into (speaker, start, end), numbering speakers by who talks first."""
    edges = np.r_[0, np.flatnonzero(np.diff(label)) + 1, len(label)] if len(label) else np.zeros(1, int)
    names, turns = {}, []
    for s, e in zip(edges[:-1], edges[1:]):
        if label[s] >= 0:
            turns.append((names.setdefault(int(label[s]), len(names) + 1), int(s), int(e)))
    return turns


class Diarizer:
    """diarizer = Diarizer("models")
    diarizer(wav) -> [{"speaker": "Speaker 1", "start": 0.42, "end": 3.1}, ...]     (16 kHz mono audio)"""

    def __init__(self, folder, threads=0, speaker_model=True):
        import onnxruntime as ort
        folder = Path(folder)
        self.detector = SpeechDetector(folder / "speech_detector.onnx", folder / "speech_detector.json", threads)
        self.config = json.loads((folder / "diarizer.json").read_text())
        space = np.load(folder / "speaker_space.npz")
        self.centre, self.matrix = space["centre"], space["matrix"]
        if speaker_model:
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            session = ort.InferenceSession(str(folder / "speaker_model.onnx"), options, providers=["CPUExecutionProvider"])
            self.run = lambda audio: session.run(None, {"audio": audio})[0]

    def group(self, x):
        c = self.config
        if c["method"] == "tree":
            return cut_tree(build_tree(x), len(x), c["threshold"], c["min_share"])
        return spectral_groups(x, c["neighbours"])

    def label(self, wav, segments=None, progress=None):
        """Speaker number per 10 ms frame. `segments` (in frames) replaces the detector when given."""
        n = len(wav) // HOP
        if segments is None:
            found = self.detector(wav)
            segments = [np.array([round(t[i] * SR / HOP) for t in found], dtype=int) for i in (0, 1)]
            segments = keep_voiced(wav, *segments)
        is_speech = np.zeros(n, bool)
        for s, e in zip(*segments):
            is_speech[s:e] = True
        size = int(self.config["window_seconds"] * SR) // HOP
        windows = make_windows(*segments, size, int(self.config["step_seconds"] * SR) // HOP)
        if len(windows) == 0:
            return np.full(n, -1)
        x = project(embed(self.run, wav, windows, size, progress=progress), self.centre, self.matrix)
        return label_frames(x, self.group(x), cover_matrix(windows, n), is_speech)

    def __call__(self, wav, progress=None):
        return [dict(speaker=f"Speaker {k}", start=round(s * HOP / SR, 2), end=round(e * HOP / SR, 2))
                for k, s, e in to_turns(self.label(wav, progress=progress))]
