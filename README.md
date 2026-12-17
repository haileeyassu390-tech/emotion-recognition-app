<<<<<<< HEAD
# Visage — AI Facial Emotion Recognition System

A real-time facial expression dashboard: your webcam feed streams into the
browser with live face detection, each face gets an expression label and
confidence score, and the session's emotion distribution and activity log
update continuously. Built with Python, OpenCV, DeepFace, and Flask on the
backend; Bootstrap, Chart.js, and vanilla JS on the frontend.

![status](https://img.shields.io/badge/stack-Flask%20%7C%20OpenCV%20%7C%20DeepFace-29D3C7)

## Features

- Live webcam streaming with real-time face detection (bounding boxes drawn
  directly on the video).
- Nine expression categories: **Happy, Sad, Angry, Neutral, Surprised,
  Fearful, Disgusted, Smiling, Laughing** — with a friendly on-screen message
  for each.
- Multi-face support: every face in frame gets its own box, label, and
  confidence score, tracked across frames.
- Live hand landmarks and extended-finger counts for up to two visible hands.
- A live emotion-distribution chart and a scrolling activity log of every
  reading, timestamped.
- Start / Stop / Reset controls, camera-permission error handling, and
  loading states.
- Dark and light themes; responsive layout down to mobile widths.

## How expression detection works

1. **Face detection** — OpenCV Haar cascades locate faces in each frame.
2. **Emotion classification** — [DeepFace](https://github.com/serengil/deepface)'s
   pretrained CNN scores the seven standard emotions (angry, disgust, fear,
   happy, neutral, sad, surprise) for each face.
3. **Smiling vs. Laughing** — DeepFace's model doesn't have separate
   categories for these. When "happy" is the dominant emotion, this app
   looks at how wide/open a Haar-cascade smile detection is relative to the
   face to split it into **Smiling** (closed-ish grin) or **Laughing**
   (wide, open). These two describe an observed facial *movement*, not a
   verified internal feeling — someone can smile for a photo without being
   happy — which is why the UI phrases them as "You are smiling!" rather
   than claiming a confirmed emotional state.

If DeepFace/TensorFlow isn't installed yet, the app still runs end-to-end
using a much coarser smile-based fallback so you can see the full UI
immediately — the dashboard will show a small notice when it's in this mode.
Install DeepFace (see below) for real emotion classification.

Hand tracking uses MediaPipe and is included in `requirements.txt`. If the app
was installed before this feature was added, run `pip install -r requirements.txt`
again and restart it. The first camera session downloads the
hand model once (about 8 MB); an internet connection is needed for that initial
download. Keep your hand fully in frame and spread your fingers for more
reliable counts.

## Project structure

```
emotion-recognition-app/
├── backend/
│   ├── app.py              # Flask app: routes + API
│   ├── camera_stream.py    # Threaded webcam capture, analysis loop, MJPEG stream
│   ├── emotion_detector.py # Face detection + DeepFace classification + heuristics
│   ├── config.py           # All tunable constants in one place
│   └── ml/                 # FER data validation, HOG features, training and evaluation
├── frontend/
│   └── README.md           # Explains where the actual frontend source lives
├── models/
│   └── README.md           # Notes on how model weights are fetched/cached
├── static/
│   ├── css/style.css       # Design system, themes, layout
│   └── js/main.js          # Dashboard behavior (fetch/poll/render)
├── templates/
│   └── index.html          # Dashboard markup
├── tests/                  # pytest unit + route tests (no webcam required)
├── requirements.txt
├── run.py                  # `python run.py` entry point
└── README.md
```

## Installation

**Requirements:** Python 3.9–3.11 recommended (DeepFace/TensorFlow's
wheels lag behind the newest Python releases), a webcam, and an internet
connection for the first run (to install TensorFlow and to let DeepFace
download its emotion-model weights, ~6 MB, on first use).

```bash
# 1. Clone/unzip the project, then from its root:
cd emotion-recognition-app

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** `deepface` pulls in TensorFlow, which is a large download and
> can take a few minutes depending on your connection. If you only want to
> try the UI quickly first, you can skip this and run the app anyway — it
> will use the lightweight fallback estimator described above until you
> install DeepFace.

## Running

```bash
python run.py
```

Then open **http://localhost:5000** in your browser and click **Start
camera**. Your browser/OS will prompt for camera permission the first time
the native webcam is accessed by Python/OpenCV (this happens at the OS
level, not in the browser, since the webcam is captured server-side).

Stop the server with `Ctrl+C`.

### Configuration

Environment variables (all optional, see `backend/config.py` for defaults):

| Variable        | Purpose                                   | Default |
|-----------------|--------------------------------------------|---------|
| `PORT`          | Port Flask listens on                      | `5000`  |
| `HOST`          | Host/interface Flask binds to              | `0.0.0.0` |
| `CAMERA_INDEX`  | Which webcam to use (0 = default/first)    | `0`     |
| `FLASK_DEBUG`   | `1` for Flask's debug/reload mode          | `1`     |

Example: `CAMERA_INDEX=1 PORT=8080 python run.py`

## Running the tests

```bash
pip install pytest
pytest
```

## Train a local emotion model

The project includes a CPU-friendly, trainable FER2013 baseline. It reads the
standard CSV format (`emotion`, `pixels`, and optional `Usage` columns), checks
the image rows, extracts HOG features, and fits a class-balanced logistic
regression model. The trained model is independent from DeepFace and can be
selected by the live detector.

Download FER2013 from a source you are authorized to use and place the CSV at
`data/fer2013.csv` (the data file is not bundled). Inspect labels and generate
a contact sheet before training:

```bash
python -m backend.ml.cli inspect data/fer2013.csv --preview data/fer-preview.png
```

Audit class balance, pixel statistics, blank images, and exact duplicate images
that appear in multiple data splits:

```bash
python -m backend.ml.cli audit data/fer2013.csv --json data/fer-audit.json
```

Train a model and save its validation metrics next to the artifact:

```bash
python -m backend.ml.cli train data/fer2013.csv --output models/fer_hog.joblib --verbose
```

Optional mild rotation/shift/brightness/flip variants are generated from the
training split only, leaving validation and test data untouched:

```bash
python -m backend.ml.cli train data/fer2013.csv --augmentation-copies 1 --output models/fer_augmented.joblib
```

The trainer uses official `Training` / `PublicTest` usage splits when present.
When a CSV does not contain usable split values, it creates a deterministic,
stratified validation split from the labeled rows. A small sample can be used
to try the complete workflow before a full run:

```bash
python -m backend.ml.cli train data/fer2013.csv --max-samples 1200 --output models/fer_quick.joblib
```

Evaluate against a labeled held-out split, or classify a standalone image:

```bash
python -m backend.ml.cli evaluate models/fer_hog.joblib data/fer2013.csv --split test
python -m backend.ml.cli predict models/fer_hog.joblib path/to/face.jpg --json
```

To use the trained model in the webcam dashboard, set `EMOTION_MODEL_PATH` to
the artifact before starting the server. The local model takes precedence over
DeepFace. Without either classifier installed/configured, the existing
lightweight smile heuristic remains available.

```powershell
$env:EMOTION_MODEL_PATH = "models/fer_hog.joblib"
python run.py
```

The model artifact is a Python joblib file; only load artifacts you created or
trust. Keep downloaded datasets and trained weights out of version control.

The tests don't require a webcam: `test_emotion_detector.py` exercises face
detection and classification on synthetic images, and `test_app.py` checks
the Flask routes, including that `/api/start` fails gracefully (HTTP 503
with a clear message) when no camera hardware is available — exactly the
behavior you want in CI or on a headless machine.

## Troubleshooting

- **"Could not access the webcam"** — another application (Zoom, Teams, a
  previous run of this app) may already be using it; close other apps and
  try again. On macOS, also check System Settings → Privacy & Security →
  Camera and allow your terminal/Python. On Linux, confirm the device
  exists with `ls /dev/video*` and that your user is in the `video` group.
- **Multiple cameras / wrong camera opens** — set `CAMERA_INDEX=1` (or `2`,
  etc.) as shown above.
- **DeepFace/TensorFlow import errors on install** — these are usually a
  Python-version mismatch; using Python 3.9–3.11 in a fresh virtual
  environment resolves most of them. If you see a Keras-version error
  specifically, confirm `tf-keras` installed correctly (`pip show tf-keras`).
- **Low frame rate / high CPU** — emotion analysis runs on a timer
  (`ANALYSIS_INTERVAL_SECONDS` in `backend/config.py`, default 0.6s) rather
  than on every frame specifically so the video stream stays smooth; raise
  that value on slower machines, or lower `STREAM_FPS_LIMIT`.
- **First analysis is slow** — DeepFace downloads its weights file the very
  first time it analyzes a face; subsequent runs use the cached copy.

## Notes on accuracy

This is a demo/portfolio-grade system, not a clinically or forensically
validated one. Facial expression recognition from a single webcam frame is
an estimate, affected by lighting, camera angle, and the limits of the
underlying model — and, as above, *Smiling* and *Laughing* reflect detected
facial movement rather than a confirmed internal emotional state.
=======
# emotion-recognition-app
>>>>>>> da00f7d7aad27465df781373d61b21d935b241f6
