"""
routes package
===============
This package contains all Flask Blueprints for the Multimodal Sentiment
Analysis platform. Each module (webcam, video, speech, text, behavior,
fusion, explain, results) is isolated into its own blueprint file and
registered centrally in app.py.

Keeping this file minimal on purpose — blueprints are imported directly
where needed (in app.py) to avoid circular import issues with utils/.
"""