"""Duc Anh's ASL Alphabet MLP runs on each frame with one detected hand."""

from contextlib import ExitStack

from ..models.gestures import GestureRecognizer
from . import Feature as BaseFeature


class Feature(BaseFeature):
    uses_faces = False

    @staticmethod
    def load(config, spec):
        if spec.type != "alphabet_mlp":
            raise ValueError(f"unknown gesture model type {spec.type!r}")
        extra = spec.model_extra or {}
        model = GestureRecognizer(
            config.path(spec.path or ""),
            config.path(extra["hand_model"]),
            extra.get("device", "auto"),
        )
        return model, {
            "classes": model.classes,
            "device": model.device,
            "val_accuracy": model.val_metrics.get("val_accuracy"),
            "val_macro_f1": model.val_metrics.get("val_macro_f1"),
        }

    def __init__(self, ctx, model, pipeline):
        super().__init__(ctx, model, pipeline)
        self._stack = ExitStack()
        self._predict = self._stack.enter_context(model.open_stream(detailed=True))

    def close(self) -> None:
        self._stack.close()

    def frame(self, frame, clock) -> dict:
        return self._predict(frame, clock)
