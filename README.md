# FaceGuard AI

FaceGuard AI is a webcam-based attendance system built for COS30082 Applied Machine Learning at Swinburne. It combines YuNet face detection, passive anti-spoofing, face recognition against a registered gallery, and emotion classification. By default, the app records one check-in per person per session after five consecutive frames identify the same person as live.

## Run the demo

From the repository root, use Python 3.12–3.14 in a virtual environment. The project's Windows setup uses Python 3.14 and the shared CUDA 13.0 dependency lock. See the [environment and training guide](docs/training-guide.md) for the setup script, manual installation, and CPU execution.

```powershell
python -m pip install -r requirements.txt
python -m app.run --config app/config.mock.yaml
```

Open [the web app](http://127.0.0.1:8000) or [the API docs](http://127.0.0.1:8000/docs). The repository includes the built frontend. Mock mode uses dummy recognition, liveness, and emotion models so you can inspect the interface without the trained checkpoints. Both modes use YuNet and download its detector weights on first start if needed.

For the real demo, get the checkpoints from the team's shared Drive and place them at these paths relative to the repository root. The source bundle does not include the trained checkpoints.

| Model | Checkpoint path |
| --- | --- |
| Passive anti-spoofing | `model/Anti-spoofing/Liveness.pt` |
| Face recognition (Model A) | `model/Classification/Model_A.pt` |
| Emotion recognition | `model/Emotion/emotionv4.pt` |

```powershell
python -m app.run
```

Open **Register** to enrol a person, then **Live** to test recognition and liveness. Use **Attendance** to manage sessions and export CSVs, and **Settings** to inspect models and adjust thresholds. See the [web app guide](app/README.md) for frontend development, model configuration, and how to install MediaPipe for ASL. Registration photos and attendance data are stored locally under `app/instance/`.

## Individual features

Each feature has its own tab under **Individual**. Paths below are relative to the repository root. Đức Anh's tab also requires the MediaPipe hand-landmarker asset and gesture dependencies listed in the [web app guide](app/README.md).

| Contributor | Feature | Checkpoint path |
| --- | --- | --- |
| Hoàng Hữu Hoan | Adaptive liveness with a head-turn challenge for uncertain predictions | `model/individual/Hoan/adaptive-liveness-distilled.pt` |
| Giáp Hoàng Gia Khánh | Attendance confidence MLP for a variable-size gallery | `model/individual/Gia Khanh/MLP-variable.pt` |
| Lê Đức Anh | Dynamic ASL recognition using hand landmarks and an MLP + GRU | `model/individual/Duc Anh/best (2).pt` |
| Trần Mạnh Đức | Face parsing with a BiSeNet-style network | `model/individual/Duc/best.pt` |
| Lê Đức Thành | Head-pose estimation from facial landmarks | `model/individual/Thanh/model.safetensors` |
| Nguyễn Nam Khánh | Mask detection with MobileNetV3-Small | `model/individual/Nam Khanh/mask_mobilenetv3s.pt` |

## Training and evaluation

| Task | Source and documentation |
| --- | --- |
| Face recognition | [Recognition package](src/recognition/README.md), [Model A training and verification](docs/recognition-training.md), [metric-learning notebooks](notebooks/metrics-learn/RECOGNITION.md) |
| Passive anti-spoofing | [Training notebook](notebooks/liveness_training.ipynb) and [liveness package](src/liveness/). The experiment compares MobileNetV3-Large and DeepPixBiS using wider face crops for print and replay detection. The app uses the MobileNetV3 checkpoint. |
| Emotion recognition | [Emotion package](src/emotion/) and [web app integration](app/README.md) |
| Shared tooling | [Training guide](docs/training-guide.md), [dataset preparation](docs/dataset-preparation.md), [local dataset layout](data/README.md), and [project documentation](docs/README.md) |

Anti-spoofing evaluation calibrates the decision threshold on the validation split and reports APCER (spoof acceptance), BPCER (live rejection), and ACER on held-out data. The inference checkpoint carries the crop settings and calibrated threshold.

Run the backend smoke tests with dummy models.

```powershell
python -m pytest tests/test_app_backend.py
```
