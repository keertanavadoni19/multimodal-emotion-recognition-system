"""
app.py
======
Main Flask application entry point for the
Real-Time Multimodal Sentiment Analysis and Emotion Recognition platform.

Run with:
    python app.py

Debug mode is OFF by default. For local development only:
    set FLASK_DEBUG=1        (Windows cmd)
    $env:FLASK_DEBUG = "1"   (PowerShell)

Make sure you have already run `python download_models.py` at least once.
"""

import os
import logging

from flask import Flask, render_template, request
from flask_cors import CORS

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("app")


def create_app():
    app = Flask(__name__)
    app.config.from_object(config.Config)

    CORS(app)

    if not os.path.exists(config.FER_MODEL_PATH):
        logger.warning(
            "FER model not found at %s. Run `python download_models.py` first!",
            config.FER_MODEL_PATH,
        )

    # -----------------------------------------------------------------------
    # Register Blueprints
    # -----------------------------------------------------------------------
    from routes.home_routes import home_bp
    from routes.webcam_routes import webcam_bp
    from routes.video_routes import video_bp
    from routes.speech_routes import speech_bp
    from routes.text_routes import text_bp
    from routes.behavior_routes import behavior_bp
    from routes.fusion_routes import fusion_bp
    from routes.explain_routes import explain_bp
    from routes.results_routes import results_bp
    from routes.report_routes import report_bp  # NEW
    from routes.api_routes import api_bp, json_error_response

    app.register_blueprint(home_bp)
    app.register_blueprint(webcam_bp, url_prefix="/webcam")
    app.register_blueprint(video_bp, url_prefix="/video")
    app.register_blueprint(speech_bp, url_prefix="/speech")
    app.register_blueprint(text_bp, url_prefix="/text")
    app.register_blueprint(behavior_bp, url_prefix="/behavior")
    app.register_blueprint(fusion_bp, url_prefix="/fusion")
    app.register_blueprint(explain_bp, url_prefix="/explain")
    app.register_blueprint(results_bp, url_prefix="/results")
    app.register_blueprint(report_bp, url_prefix="/report")  # NEW
    app.register_blueprint(api_bp, url_prefix="/api/v1")    # Unity / external clients

    def _is_api_request():
        return request.path.startswith("/api/")

    @app.errorhandler(404)
    def not_found(e):
        if _is_api_request():
            return json_error_response(404, "not_found", "Unknown API endpoint.")
        return render_template("base.html", error_message="Page not found (404)"), 404

    @app.errorhandler(405)
    def method_not_allowed(e):
        if _is_api_request():
            return json_error_response(405, "method_not_allowed", "HTTP method not allowed for this endpoint.")
        return e

    @app.errorhandler(413)
    def too_large(e):
        if _is_api_request():
            return json_error_response(413, "payload_too_large", "Request body is too large.")
        return {"error": "Uploaded file is too large."}, 413

    @app.errorhandler(500)
    def server_error(e):
        logger.exception("Internal server error")
        if _is_api_request():
            return json_error_response(500, "internal_error", "Internal server error.")
        return render_template(
            "base.html", error_message="Internal server error. Check terminal logs."
        ), 500

    return app


app = create_app()

if __name__ == "__main__":
    print("=" * 70)
    print(" Multimodal Sentiment Analysis Dashboard")
    print(" Starting Flask development server...")
    print(f" Open your browser at: http://127.0.0.1:{config.SERVER_PORT}")
    print(f" Debug mode: {'ON' if config.DEBUG_MODE else 'OFF'}  (set FLASK_DEBUG=1 to enable)")
    print("=" * 70)
    # Binds to 127.0.0.1 by default. To accept Unity clients on other devices
    # (e.g. a headset on the LAN) set MERS_HOST=0.0.0.0 - and set
    # MERS_API_KEY so the API is not open to everyone on the network.
    app.run(host=config.SERVER_HOST, port=config.SERVER_PORT, debug=config.DEBUG_MODE,
            threaded=True, use_reloader=False)