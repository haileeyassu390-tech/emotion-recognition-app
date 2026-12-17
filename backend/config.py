"""
Centralized configuration for the Facial Emotion Recognition System.

Every tunable constant lives here so behaviour can be adjusted without
hunting through the camera/detector/Flask code.
"""

import os

# --- Flask -------------------------------------------------------------
SECRET_KEY = os.environ.get("SECRET_KEY", "dev-emotion-recognition-secret")
DEBUG = os.environ.get("FLASK_DEBUG", "1") == "1"
HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "5000"))

# --- Camera --------------------------------------------------------------
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
STREAM_FPS_LIMIT = 20          # cap on the MJPEG stream's frame rate
JPEG_QUALITY = 80              # 0-100, higher = better quality / more bandwidth

# --- Analysis ------------------------------------------------------------
ANALYSIS_INTERVAL_SECONDS = 0.6    # how often the heavier emotion model runs
MAX_FACES = 5                      # cap on faces analyzed per cycle (perf)
FACE_MATCH_MAX_DISTANCE = 80       # px; simple centroid tracking for face IDs
HISTORY_MAX_LENGTH = 200           # rolling history entries kept server-side

# --- Expression classification heuristics (Smiling / Laughing) -----------
# DeepFace's base model only reports 7 emotions. When "happy" is dominant we
# refine it using how wide/open a Haar-cascade smile detection is, relative
# to face width, to distinguish a closed-mouth smile from an open laugh.
SMILE_WIDTH_RATIO_THRESHOLD = 0.38   # smile width / face width >= this -> "smiling"
LAUGH_WIDTH_RATIO_THRESHOLD = 0.55   # >= this -> "laughing"
SMILE_MIN_NEIGHBORS = 22             # higher value rejects weak Haar smile matches
SMILE_MIN_HAPPY_CONFIDENCE = 65.0    # require a strong happy score
SMILE_MIN_HAPPY_MARGIN = 18.0        # happy must clearly beat the next emotion
SMILE_MAX_ANGRY_CONFIDENCE = 15.0    # any notable anger blocks smile/laugh labels

# --- Emotion categories & presentation -----------------------------------
# Keys "angry".."surprise" match DeepFace's emotion dict keys exactly.
# "smiling" / "laughing" are derived heuristics layered on top of "happy".
EXPRESSIONS = {
    "happy":    {"emoji": "😊", "label": "Happy",     "message": "You appear happy! 😊"},
    "sad":      {"emoji": "😢", "label": "Sad",       "message": "You appear sad. 😢"},
    "angry":    {"emoji": "😠", "label": "Angry",     "message": "You appear angry. 😠"},
    "neutral":  {"emoji": "😐", "label": "Neutral",   "message": "You appear neutral. 😐"},
    "surprise": {"emoji": "😲", "label": "Surprised", "message": "You seem surprised! 😲"},
    "fear":     {"emoji": "😨", "label": "Fearful",   "message": "You appear fearful. 😨"},
    "disgust":  {"emoji": "🤢", "label": "Disgusted", "message": "You appear disgusted. 🤢"},
    "smiling":  {"emoji": "😁", "label": "Smiling",   "message": "You are smiling! 😁"},
    "laughing": {"emoji": "😂", "label": "Laughing",  "message": "You appear to be laughing! 😂"},
}

# Colors used consistently across the bounding box overlay and the chart,
# keyed to each expression's meaning rather than an arbitrary palette.
EXPRESSION_COLORS = {
    "happy":    "#E8B13D",
    "sad":      "#4D8FDB",
    "angry":    "#D9534F",
    "neutral":  "#8A97A6",
    "surprise": "#9B6BD9",
    "fear":     "#5E4B8B",
    "disgust":  "#6E8F4E",
    "smiling":  "#29D3C7",
    "laughing": "#E85DA0",
}

HAAR_FACE_CASCADE = "haarcascade_frontalface_default.xml"
HAAR_SMILE_CASCADE = "haarcascade_smile.xml"
