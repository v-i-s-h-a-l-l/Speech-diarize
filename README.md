# Who spoke when, from one distant microphone

Upload a meeting recording of up to three minutes and see who spoke when, with one coloured row per speaker. Click a segment to play it. Everything runs locally on a CPU.

**Video walkthrough:** https://youtu.be/yZ2VrjYclfo

## Run it

You need Docker. The first build downloads the 84 MB speaker model from this repository's `v1.0` release. After that, nothing is downloaded.

```bash
git clone https://github.com/v-i-s-h-a-l-l/Speech-diarize.git
cd Speech-diarize
docker compose up
```

Open http://localhost:8080 and choose **Try the sample**. If port 8080 is taken, use `PORT=9090 docker compose up`.

## API

```bash
curl -F "file=@samples/meeting.wav" http://localhost:8080/diarize
# {"job_id": "f71a6e290b68"}

curl http://localhost:8080/diarize/f71a6e290b68
# {"status": "processing", "progress": 0.42, "message": "Comparing voices", ...}
# {"status": "done", "progress": 1.0, "speakers": 5,
#  "segments": [{"speaker": "Speaker 1", "start": 4.27, "end": 6.02}, ...], ...}

curl http://localhost:8080/health
```

Bad input gets a plain message, for example `{"detail": "The recording is longer than 3 minutes. Cut it to 3 minutes or less."}`.

## Architecture

```mermaid
flowchart TB
    B["Browser<br/>one row per speaker, click to play"]
    subgraph D["docker compose up"]
        G["gateway (nginx, port 8080)<br/>serves the page and sample, forwards API calls"]
        subgraph M["model-service (FastAPI, CPU only)"]
            A["API<br/>checks and decodes the audio, returns a job ID"]
            Q["Job queue<br/>one recording at a time, in the background"]
            V["Step 1: speech detector<br/>my small PyTorch model, run with ONNX Runtime"]
            R["Step 2: voice gate<br/>RNNoise drops speech with no voice in it"]
            E["Step 3: voice embeddings<br/>pretrained ECAPA on 1.5 s windows"]
            C["Step 4: grouping<br/>merges similar voices, estimates the speaker count"]
            A --> Q --> V --> R --> E --> C
        end
        G -->|"/diarize and /health"| A
    end
    REL["GitHub release v1.0<br/>speaker_model.onnx"] -.->|"downloaded once, at build"| M
    B <-->|"upload, then ask for progress and result"| G
```

## How it works

1. **Find speech.** A small PyTorch model (18,833 parameters), trained from scratch on six AMI meetings, marks speech every 10 ms.
2. **Describe the voice.** Speech is cut into 1.5 s windows, one every 0.75 s. The pretrained ECAPA model turns each window into a speaker embedding.
3. **Group by speaker.** Similar windows are merged until no two groups have an average similarity above 0.20. The groups left are the estimated speakers. Groups with under 5% of the speech are dropped.

On held-out speakers, the speech detector's error was 8.0%, against 14.3% for a tuned energy threshold. A model with 16 times the parameters reached 7.7%, so I kept the small one.

**The product:** `gateway/` (nginx) serves the page in `web/` and passes API requests to `service/` (FastAPI). Recordings wait in a queue and are processed one at a time in the background, so the page never freezes. Audio is not kept.

**Tests:** `pip install -r requirements-dev.txt && pytest`, or `python tests/check_running.py` against a running copy.

## Results

First three meetings of the AMI test file (`sdm/test/0000.parquet`), chosen before seeing any results. No speaker appears in the training data. All values are percentages of total speaking time.

| Run | Missed speech | False alarm | Speaker confusion | Total error rate |
|---|---|---|---|---|
| Your full system | 19.82 | 2.86 | 4.48 | **27.17** |
| Perfect speech boundaries | 14.31 | 0.00 | 6.90 | **21.21** |

**Scoring:** one decision every 10 ms, no tolerance around boundaries, overlap included, so two people talking at once both count. With a 0.25 s tolerance and overlap skipped, the full system scores 11.99%.

| Meeting | Run | Missed speech | False alarm | Speaker confusion | Total error rate | Speakers found |
|---|---|---|---|---|---|---|
| EN2002b | Full system | 28.48 | 2.97 | 4.50 | 35.96 | 4 of 4 |
| | Perfect boundaries | 24.01 | 0.00 | 4.65 | 28.66 | 4 of 4 |
| TS3003a | Full system | 19.66 | 2.55 | 9.35 | 31.55 | 1 of 4 |
| | Perfect boundaries | 4.67 | 0.00 | 21.52 | 26.19 | 2 of 4 |
| ES2004c | Full system | 12.40 | 2.91 | 2.25 | 17.55 | 4 of 4 |
| | Perfect boundaries | 10.33 | 0.00 | 2.16 | 12.49 | 4 of 4 |

**Measured on:** Google Colab, with a T4 GPU for training and scoring. A 3-minute file took 27.7 s on its 2-core CPU. On my laptop (ASUS Vivobook 16, Intel Core Ultra 5 225H, 16 GB; Docker given 8 GB), a 3-minute file took about 7 s. The file was the 30 s sample repeated six times, with the voice gate off. With the gate on, which is the default, the same file took about 28 s on battery power.

![Truth against system output for five minutes of EN2002b](docs/timeline_test.png)

### What to fix first: the speech detector

Perfect boundaries remove 6.0 points of error. The confusion left with them, 6.9 points, belongs to grouping. That is close, but the detector cost more in two of the three test meetings and on validation (7.2 against 4.1 points). Most of the grouping error comes from one meeting, TS3003a.

## One decision and what it cost

The system names **one speaker at a time**. This keeps it small and simple, but the second voice is always missed when people overlap. That costs 14.3 points, more than either half of the system.

## What still fails

- **Overlapping speech** is given to one person only.
- **A dominant speaker can hide the others.** In TS3003a the system found one speaker out of four. I did not retune after seeing this, because that would mean tuning on the test file.
- **Quiet speakers can disappear**, possibly because of the 5% rule. One validation meeting showed three speakers instead of four.

## Noise detected as speech

One weakness of my speech detector is that it can mark noise as speech, and the noise is then given to a speaker. Training it on enough noisy audio should help prevent this, but I have not tested that.

Instead, I added a voice gate that uses [RNNoise](https://github.com/xiph/rnnoise). It drops detected speech where RNNoise hears no voice. It does not remove noise from the audio. It is **on by default** in the product. The error tables above come from the notebooks and were measured without it. To turn it off:

```bash
VOICE_GATE=0 docker compose up
```

In PowerShell: `$env:VOICE_GATE="0"; docker compose up`

- **It helped** on a 17.6 s recording of my own: without it, 4.9 s of noise at the start was given to a speaker and the system found three speakers. With it, the noise was dropped and the system found two.
- **It did harm** on the sample clip: the system found five speakers with it, against four without it.

## Reproduce the results

Run `notebooks/speech_detector_training.ipynb`, then `notebooks/speaker_grouping.ipynb`, in Colab. Both are saved with their outputs. Settings were chosen on the validation file only. I moved the merge threshold from 0.16 to 0.20, the middle of the flat part of the validation curve, before running the test.

## Credits

- **Data:** [AMI Meeting Corpus](https://huggingface.co/datasets/diarizers-community/ami), CC BY 4.0. The sample clip comes from it.
- **Speaker model and its network code:** [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)
- **Voice gate:** [RNNoise](https://github.com/xiph/rnnoise), through the [pyrnnoise](https://pypi.org/project/pyrnnoise/) package
- **AI tools:** I used Claude a lot. It wrote the notebooks and the product code, including the noise filter, and drafted this README. It also organised the repo and ran the automated tests and fresh-clone checks. I ran the app and tried it with my own recording, and noticed that noise was being counted as a speaker. The volume filter didn't fix it, so I suggested trying RNNoise, and it worked on my recording. I chose to keep it on by default, even though it finds one extra speaker on the sample clip.
