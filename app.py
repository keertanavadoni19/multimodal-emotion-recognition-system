"""
app.py
======
Main Flask application entry point for the
Real-Time Multimodal Sentiment Analysis and Emotion Recognition platform.

Run with:
    python app.py

Make sure you have already run `python download_models.py` at least once.
"""

import os
import logging

from flask import Flask, render_template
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

    @app.errorhandler(404)
    def not_found(e):
        return render_template("base.html", error_message="Page not found (404)"), 404

    @app.errorhandler(500)
    def server_error(e):
        logger.exception("Internal server error")
        return render_template(
            "base.html", error_message="Internal server error. Check terminal logs."
        ), 500

    return app


app = create_app()

if __name__ == "__main__":
    print("=" * 70)
    print(" Multimodal Sentiment Analysis Dashboard")
    print(" Starting Flask development server...")
    print(" Open your browser at: http://127.0.0.1:5000")
    print("=" * 70)
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True, use_reloader=False)