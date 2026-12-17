# models/

This project doesn't ship pretrained weight files directly; they're fetched
automatically the first time you run the app, by the libraries that need
them, so the repository stays small:

- **Face & smile detection** — OpenCV's Haar cascades
  (`haarcascade_frontalface_default.xml`, `haarcascade_smile.xml`) ship
  *inside* the `opencv-python` package itself (under `cv2.data.haarcascades`).
  Nothing to download.
- **Emotion classification** — DeepFace downloads its pretrained emotion
  model (`facial_expression_model_weights.h5`, ~6 MB) from its GitHub
  releases the first time `DeepFace.analyze(...)` is called, and caches it
  in `~/.deepface/weights/`. Subsequent runs reuse the cached copy.

If you're deploying somewhere without internet access at runtime, run the
app once with internet access first so the cache is populated, then copy
`~/.deepface/weights/` alongside the deployment.

## Locally trained model

`python -m backend.ml.cli train ...` writes a joblib artifact and a JSON
validation report. Set `EMOTION_MODEL_PATH` to the artifact path to use that
model in the dashboard. Model files and FER2013 data are intentionally not
checked into source control; see the root README for the training commands.
