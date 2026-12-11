# Real-Time Multimodal Emotion Recognition System (MERS)
### Using Deep Learning and Explainable AI

A Flask + pretrained deep-learning platform that analyzes emotion and sentiment
across four modalities (**facial expression**, **voice**, **text** and
**behavior**) and fuses them into one explainable prediction using **SHAP** and
**LIME**. A REST API lets external clients, such as the planned Unity AR app,
use the same models.

---

## 1. Tech Stack

| Layer           | Technology |
|-----------------|------------|
| Backend         | Python 3.11, Flask |
| Frontend        | HTML, CSS, JavaScript, Bootstrap 5, Chart.js |
| Computer Vision | OpenCV (Haar Cascade), MediaPipe Face Mesh 0.10.21 |
| Deep Learning   | TensorFlow/Keras (mini_XCEPTION, FER2013), HuggingFace Transformers (Wav2Vec2 SER, DistilBERT) |
| Audio           | Librosa, SpeechRecognition, ffmpeg (bundled via imageio-ffmpeg) |
| Explainability  | SHAP, LIME |
| Reporting       | ReportLab (PDF) |

### Models

| Modality | Model | Output |
|----------|-------|--------|
| Face     | mini_XCEPTION trained on FER2013 | 7 emotions |
| Speech   | `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` | arousal, dominance, valence (about 0..1) mapped to 7 emotions via a documented prototype mapping |
| Text     | `distilbert-base-uncased-finetuned-sst-2-english` | POSITIVE / NEGATIVE |
| Behavior | MediaPipe Face Mesh + geometry | eye contact %, smile %, blink rate, head pose |

> The speech model is licensed **CC BY-NC-SA 4.0** (non-commercial use only).

---

## 2. Setup on Windows (VS Code)

Requires **Python 3.11** (3.9–3.12 work; MediaPipe 0.10.21 and TensorFlow 2.16
have no wheels for 3.13). Open the project folder in VS Code, then in the
terminal (PowerShell):

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python download_models.py      # one time, needs internet (~1.5 GB)
python app.py
```

Open http://127.0.0.1:5000 (use `localhost` or `127.0.0.1`, otherwise the
browser blocks microphone access).

If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use
`venv\Scripts\activate.bat` from `cmd`.

No separate ffmpeg installation is needed: the binary shipped with
`imageio-ffmpeg` is used automatically when `ffmpeg` is not on PATH.

### Configuration (environment variables)

| Variable | Default | Meaning |
|----------|---------|---------|
| `FLASK_DEBUG` | off | `1` enables Flask debug mode (development only) |
| `MERS_HOST` / `MERS_PORT` | `127.0.0.1` / `5000` | Bind address. Use `0.0.0.0` so a Unity device on your LAN can connect |
| `MERS_API_KEY` | (empty) | When set, `/api/v1/*` requires the header `X-API-Key` |
| `MERS_CAMERA_INDEX` | `0` | Server webcam index for the dashboard pages |
| `MERS_CAMERA_BACKENDS` | auto | e.g. `DSHOW,MSMF` (Windows), `AVFOUNDATION` (macOS), `V4L2` (Linux) |
| `MERS_FUSION_MAX_AGE_SEC` | `0` | Ignore modality results older than N seconds in fusion (0 = never) |

PowerShell example: `$env:MERS_HOST="0.0.0.0"; $env:MERS_API_KEY="change-me"; python app.py`

### Running the tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

FER and MediaPipe tests use the real models (FER is skipped if
`download_models.py` has not been run). The large Hugging Face models are
replaced by tiny local checkpoints with the same architecture. These test the
loading and inference code, not accuracy.

---

## 3. Dashboard workflow

1. **Live Webcam**: live predictions are averaged over a rolling 30 s window and
   saved automatically for fusion while a face is visible.
2. **Upload Video**: face timeline, plus the audio track is analysed by the
   speech emotion model and transcribed.
3. **Speech**: record in the browser; speech emotion + transcription.
4. **Text**: DistilBERT sentiment (can reuse the transcription).
5. **Behavior**: eye contact %, smile %, blink rate, head pose over the last
   60 s. "Capture Behavior Snapshot" saves the summary (needs enough face frames).
6. **Feature Fusion**: weighted late fusion of whatever is available. Missing,
   failed and (optionally) stale modalities are excluded and the weights are
   re-normalised. Each modality's status is returned.
7. **Explainable AI**, **Results** and **PDF report**.

---

## 4. REST API for Unity / external clients

Base URL `http://<server>:5000/api/v1`. All responses are JSON:
`{"success": true, "api_version": "1.0", ...}` or
`{"success": false, "error": {"code": "...", "message": "..."}}`.

Identify a client session with the header `X-Session-Id: <id>` (or a
`session_id` field), using 1–64 characters from `A-Z a-z 0-9 _ - .`. The default is
`default`. Sessions are isolated from each other and from the dashboard and
expire after 1 h of inactivity. **The API never opens the server's webcam or
microphone.** Frames and audio always come from the client.

| Method | Path | Input | Result |
|--------|------|-------|--------|
| GET | `/health` | none | model / dependency status |
| POST | `/face` | image (JPEG/PNG, max 8 MB); `?behavior=true` optional | per-frame emotion + rolling session summary (+ behavior) |
| POST | `/speech` | audio wav/webm/ogg/mp3/m4a (max 25 MB); `?transcribe=false` optional | speech emotion (+ transcription) |
| POST | `/text` | `{"text": "..."}` (max 2000 chars) | sentiment |
| POST/GET | `/fusion` | optional `{"max_age_sec": 30}` | fused result of this session |
| GET / DELETE | `/session` | none | inspect / clear this session |

Images and audio can be sent as a multipart field (`frame`/`image`, `audio`),
as base64 in JSON (`image_base64`, `audio_base64`, data URLs accepted), or as
a raw body with `Content-Type: image/*` / `audio/*`.

Error codes: `missing_input`, `empty_input`, `invalid_json`, `invalid_base64`,
`invalid_image`, `invalid_audio`, `unsupported_format`, `invalid_session_id`,
`text_too_long`, `payload_too_large` (413), `unusable_audio` (422, too short or
silent), `no_session_data` (404), `no_usable_modalities` (422),
`unauthorized` (401), `model_unavailable` (503).

### Examples

```bash
curl -X POST -H "X-Session-Id: headset-1" -F "frame=@face.jpg" "http://127.0.0.1:5000/api/v1/face?behavior=true"
```
```json
{"success": true, "api_version": "1.0", "session_id": "headset-1", "timestamp": 1765420000.1,
 "face": {"face_detected": true, "bbox": [177, 67, 93, 93], "emotion": "happy", "confidence": 0.9969,
          "probabilities": {"angry": 0.0, "disgust": 0.0, "fear": 0.0001, "happy": 0.9969, "sad": 0.0, "surprise": 0.0028, "neutral": 0.0002}},
 "session_face_summary": {"source": "unity", "dominant_emotion": "happy", "face_frames": 1, "...": "..."},
 "behavior": {"available": true, "frame": {"eye_contact": true, "is_smiling": true, "head_pose": {"yaw": 0.6, "pitch": 5.6, "roll": 3.2}, "...": "..."},
              "summary": {"status": "insufficient_data", "...": "..."}}}
```

```bash
curl -X POST -H "X-Session-Id: headset-1" -F "audio=@clip.wav" http://127.0.0.1:5000/api/v1/speech
```
```json
{"success": true, "session_id": "headset-1",
 "emotion": {"emotion": "neutral", "confidence": 0.61, "probabilities": {"...": "..."},
             "probability_source": "dimensional_mapping",
             "raw_dimensions": {"arousal": 0.52, "dominance": 0.55, "valence": 0.49}, "duration_sec": 2.4},
 "transcription": {"text": "hello there", "success": true, "error": null}}
```

```bash
curl -X POST -H "Content-Type: application/json" -H "X-Session-Id: headset-1" -d "{\"text\": \"I love this\"}" http://127.0.0.1:5000/api/v1/text
curl -X POST -H "Content-Type: application/json" -H "X-Session-Id: headset-1" -d "{}" http://127.0.0.1:5000/api/v1/fusion
```
```json
{"success": true, "session_id": "headset-1",
 "fusion": {"final_emotion": "happy", "final_sentiment": "POSITIVE", "confidence": 0.71,
            "unified_probabilities": {"...": "..."}, "modalities_used": ["face", "voice", "text"],
            "modalities_missing": ["behavior"],
            "modality_status": {"behavior": {"status": "missing", "reason": "No result available", "timestamp": null, "age_sec": null}, "...": "..."},
            "weights_applied": {"face": 0.4118, "voice": 0.2941, "text": 0.2941}}}
```

Unity (C#) sketch:

```csharp
var form = new WWWForm();
form.AddBinaryData("frame", tex.EncodeToJPG(75), "frame.jpg", "image/jpeg");
using var req = UnityWebRequest.Post($"{baseUrl}/api/v1/face", form);
req.SetRequestHeader("X-Session-Id", SystemInfo.deviceUniqueIdentifier);
yield return req.SendWebRequest();
var json = req.downloadHandler.text;   // parse with JsonUtility / Newtonsoft
```

Send roughly 2–5 frames per second. The rolling summary and the behavior
metrics (blinks, eye-contact %) need a continuous stream from the same session.

---

## 5. Known limitations

* Speech emotions are derived from arousal/dominance/valence with a heuristic
  mapping (`config.SER_PAD_PROTOTYPES`). The model is not a 7-class classifier.
* Text sentiment is binary; its mapping to emotions is coarse.
* Behaviour-based fusion input is a heuristic proxy with a low weight (0.15).
* Transcription uses Google's free Web Speech API and needs internet access.
* Session data is in memory and resets when the server restarts.
* The Unity client itself is not part of this repository.
