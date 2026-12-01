import pytest
import torch
from torch import nn

from src.head_pose import predictor


class TinyLandmarkNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.b = nn.Linear(1, 1)
        self.side_300w = nn.Linear(1, 1)
        self.side_wflw = nn.Linear(1, 1)


@pytest.fixture
def weights(monkeypatch):
    monkeypatch.setattr(predictor, "LandmarkNet", TinyLandmarkNet)
    return {
        name: torch.full_like(value, 0.25)
        for name, value in TinyLandmarkNet().state_dict().items()
    }


def test_load_native_head_pose_checkpoint(tmp_path, weights):
    path = tmp_path / "best.pt"
    backbone = {key: value for key, value in weights.items() if key.startswith("b.")}
    head = {
        key.removeprefix("side_300w."): value
        for key, value in weights.items()
        if key.startswith("side_300w.")
    }
    torch.save({"net": backbone, "side_300w": head, "epoch": 4}, path)

    model = predictor.load_landmark_net(path)
    assert not model.training
    torch.testing.assert_close(model.b.weight, weights["b.weight"])
    torch.testing.assert_close(model.side_300w.weight, weights["side_300w.weight"])

    torch.save({"net": {**backbone, "extra": torch.ones(1)}, "side_300w": head}, path)
    with pytest.raises(ValueError, match=r"unexpected=\['extra'\]"):
        predictor.load_landmark_net(path)

    torch.save({"net": backbone, "side_300w": {"weight": head["weight"]}}, path)
    with pytest.raises(ValueError, match="missing=.*side_300w.bias"):
        predictor.load_landmark_net(path)

    torch.save(
        {"net": backbone, "side_300w": {**head, "weight": torch.zeros(2, 1)}}, path
    )
    with pytest.raises(RuntimeError, match="size mismatch for side_300w.weight"):
        predictor.load_landmark_net(path)


def test_legacy_head_pose_checkpoint_still_loads_strictly(weights, monkeypatch):
    legacy = {
        "net.b.weight": weights["b.weight"],
        "net.b.bias": weights["b.bias"],
        "side.300w.weight": weights["side_300w.weight"],
        "side.300w.bias": weights["side_300w.bias"],
        "side.wflw.weight": weights["side_wflw.weight"],
        "side.wflw.bias": weights["side_wflw.bias"],
        "side_rf.300w.weight": torch.ones(1),
    }
    monkeypatch.setattr(predictor, "read_safetensors", lambda _path: legacy)
    model = predictor.load_landmark_net("model.safetensors")
    for key, value in weights.items():
        torch.testing.assert_close(model.state_dict()[key], value)

    legacy.pop("side.wflw.bias")
    with pytest.raises(RuntimeError, match="side_wflw.bias"):
        predictor.load_landmark_net("model.safetensors")
