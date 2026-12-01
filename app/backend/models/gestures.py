"""Serve a trained ASL Alphabet MLP with one hand tracker per stream."""

import json
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from time import monotonic_ns

import numpy as np

from src.training.config import resolve_device


class GestureRecognizer:
    def __init__(self, path: Path, hand_model: Path, device: str):
        alphabet = import_module("src.hand-gestures.alphabet")
        self._video_landmarker = import_module(
            "src.hand-gestures.landmarks"
        ).video_landmarker
        features = import_module("src.hand-gestures.features")
        self._min_scale = features.MIN_SCALE
        import_module("mediapipe")

        run = None
        if path.is_file() or path.suffix.lower() == ".pt":
            self.checkpoint = path
        else:
            run = path
            if not (run / "metadata.json").is_file():
                candidates = sorted(
                    item.parent
                    for item in path.glob("mlp_*/metadata.json")
                    if item.with_name("best.pt").is_file()
                )
                if not candidates:
                    raise FileNotFoundError(f"No completed Alphabet MLP runs in {path}")
                run = candidates[-1]
            self.checkpoint = run / "best.pt"
        self.device = str(resolve_device(device))
        saved, self._predict = import_module(
            "src.hand-gestures.alphabet_mlp"
        ).load_alphabet_checkpoint(self.checkpoint, self.device)
        metadata = saved["metadata"]
        if (
            metadata.get("schema") != alphabet.SCHEMA
            or metadata.get("classes") != list(alphabet.CLASSES)
            or metadata.get("columns") != list(features.STATIC_COLUMNS)
        ):
            raise ValueError(f"Incompatible ASL Alphabet artifact: {self.checkpoint}")
        if run is not None:
            run_metadata = json.loads(
                (run / "metadata.json").read_text(encoding="utf-8")
            )
            if run_metadata != metadata:
                raise ValueError(f"ASL Alphabet checkpoint metadata mismatch: {run}")
        self.classes = metadata["classes"]
        self.val_metrics = saved.get("val_metrics") or {}
        self._hand_model = hand_model.read_bytes()

    @contextmanager
    def open_stream(self, *, detailed: bool = False):
        with self._video_landmarker(self._hand_model) as detect:
            started = monotonic_ns()
            previous_ms = -1

            def predict(frame, clock=None):
                nonlocal previous_ms
                elapsed_ms = (monotonic_ns() - started) // 1_000_000
                previous_ms = max(previous_ms + 1, elapsed_ms)
                if clock is None:
                    points, side, _, _ = detect(frame, previous_ms)
                else:
                    points, side, _, _ = clock.run("hand", detect, frame, previous_ms)
                height, width = frame.shape[:2]
                hand = points * np.array([1, height / width, 1], dtype=np.float32)
                result = {"status": "no_hand", "label": None, "confidence": None}
                if detailed:
                    result.update(top=[], handedness=None, points=None)
                if (
                    not np.isfinite(hand).all()
                    or np.linalg.norm(hand[9] - hand[0]) <= self._min_scale
                ):
                    return result
                scores = (
                    self._predict(hand[None])
                    if clock is None
                    else clock.run("gesture", self._predict, hand[None])
                )[0]
                best = int(scores.argmax())
                confidence = float(scores[best])
                if not 0 <= confidence <= 1:
                    raise ValueError("Invalid ASL classifier confidence")
                result.update(
                    status="detected", label=self.classes[best], confidence=confidence
                )
                if detailed:
                    result.update(
                        top=[
                            {"label": self.classes[i], "prob": float(scores[i])}
                            for i in np.argsort(-scores, kind="stable")[:3]
                        ],
                        handedness=side or None,
                        points=points[:, :2].tolist(),
                    )
                return result

            yield predict
