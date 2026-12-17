"""
Flask application factory: serves the dashboard and exposes the camera/
emotion API consumed by static/js/main.js.
"""

from __future__ import annotations

import logging

from flask import Flask, Response, jsonify, render_template

from backend import config
from backend.camera_stream import VideoCamera, CameraError

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder="../templates",
        static_folder="../static",
    )
    app.config.from_object(config)

    # A single shared camera instance is fine here: this is a local,
    # single-user desktop-style app, not a multi-tenant web service.
    camera = VideoCamera()
    app.camera = camera

    @app.route("/")
    def index():
        return render_template(
            "index.html",
            deepface_available=camera.deepface_available,
            classifier_available=camera.classifier_available,
            hand_tracking_available=camera.hand_tracking_available,
            hand_tracking_installed=camera.hand_tracking_installed,
            expressions=config.EXPRESSIONS,
            expression_colors=config.EXPRESSION_COLORS,
        )

    @app.route("/video_feed")
    def video_feed():
        if not camera.is_running:
            return Response(status=204)
        return Response(
            camera.generate_mjpeg(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/api/start", methods=["POST"])
    def api_start():
        try:
            camera.start()
        except CameraError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 503
        return jsonify({"ok": True})

    @app.route("/api/stop", methods=["POST"])
    def api_stop():
        camera.stop()
        return jsonify({"ok": True})

    @app.route("/api/reset", methods=["POST"])
    def api_reset():
        camera.reset()
        return jsonify({"ok": True})

    @app.route("/api/status")
    def api_status():
        return jsonify(camera.get_status())

    @app.errorhandler(500)
    def handle_500(exc):
        logger.exception("Unhandled server error: %s", exc)
        return jsonify({"ok": False, "error": "Internal server error."}), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG, threaded=True)
