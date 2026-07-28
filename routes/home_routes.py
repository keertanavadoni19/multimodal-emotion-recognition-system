"""
routes/home_routes.py
======================
Home Dashboard blueprint.

Serves the landing page that gives an overview of all modules and
links out to each analysis tool. Also exposes a lightweight health-check
endpoint used by the frontend to confirm the backend + models are ready.
"""

import os
import logging

from flask import Blueprint, render_template, jsonify

import config

logger = logging.getLogger(__name__)

home_bp = Blueprint("home", __name__)


@home_bp.route("/")
def index():
    """
    Render the Home Dashboard.

    Passes a `module_status` dict to the template so the dashboard can
    show green/red indicators for whether each pretrained model is
    actually present on disk (useful sanity check before a live demo).
    """
    module_status = {
        "fer_model": os.path.exists(config.FER_MODEL_PATH),
        "ser_model_dir": os.path.isdir(config.SER_MODEL_DIR) and len(
            os.listdir(config.SER_MODEL_DIR)
        ) > 0,
        "text_model_dir": os.path.isdir(config.TEXT_MODEL_DIR) and len(
            os.listdir(config.TEXT_MODEL_DIR)
        ) > 0,
        "labels_file": os.path.exists(config.LABELS_PATH),
    }

    all_ready = all(module_status.values())

    return render_template(
        "index.html",
        module_status=module_status,
        all_ready=all_ready,
        active_page="home",
    )


@home_bp.route("/health")
def health():
    """
    Simple JSON health-check endpoint.

    Useful for a quick pre-demo test:
        curl http://127.0.0.1:5000/health
    """
    status = {
        "fer_model": os.path.exists(config.FER_MODEL_PATH),
        "ser_model_dir": os.path.isdir(config.SER_MODEL_DIR),
        "text_model_dir": os.path.isdir(config.TEXT_MODEL_DIR),
        "labels_file": os.path.exists(config.LABELS_PATH),
    }
    status["all_ready"] = all(status.values())
    return jsonify(status)