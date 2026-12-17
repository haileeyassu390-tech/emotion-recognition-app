"""
Entry point for the AI Facial Emotion Recognition System.

Usage:
    python run.py
"""

from backend.app import app
from backend import config

if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG, threaded=True)
