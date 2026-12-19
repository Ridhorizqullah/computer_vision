import json
import numpy as np
import torch
import torch.nn as nn
from app.adapters.onnx_inference import OnnxInferenceAdapter
from app.domain.contracts import GeomFeatures


class _DummyFusionLite(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.img_net = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 8), nn.ReLU())
        self.geom_net = nn.Sequential(nn.Linear(3, 4), nn.ReLU())
        self.head = nn.Linear(12, 3)

    def forward(self, img: torch.Tensor, geom: torch.Tensor) -> torch.Tensor:
        fi = self.img_net(img)
        fg = self.geom_net(geom[:, :3])
        return self.head(torch.cat([fi, fg], dim=1))


def test_pytorch_onnx_adapter_parity(tmp_path):
    bundle_dir = tmp_path / "model_bundle"
    bundle_dir.mkdir()

    torch.manual_seed(42)
    model = _DummyFusionLite().eval()

    dummy_img = torch.randn(1, 3, 112, 112)
    dummy_geom = torch.randn(1, 3)
    torch.onnx.export(
        model,
        (dummy_img, dummy_geom),
        str(bundle_dir / "model.onnx"),
        opset_version=17,
        input_names=["img", "geom"],
        output_names=["logits"],
        dynamo=False,
    )

    with open(bundle_dir / "scaler.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "all_geom_features": ["mar_inner", "mar_outer", "mouth_box_ratio"],
                "mean": [0.0, 0.0, 0.0],
                "std": [1.0, 1.0, 1.0],
                "active_geom_features": ["mar_inner", "mar_outer", "mouth_box_ratio"],
            },
            f,
        )

    with open(bundle_dir / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "architecture": "FusionLiteNet",
                "backbone": "Dummy",
                "classes": ["Normal", "Talking", "Yawning"],
                "input_size": 112,
                "imagenet_mean": [0.485, 0.456, 0.406],
                "imagenet_std": [0.229, 0.224, 0.225],
            },
            f,
        )

    adapter = OnnxInferenceAdapter(bundle_dir=str(bundle_dir), allow_demo_fallback=False)
    assert adapter.metadata["bundle_loaded"] is True

    rgb = np.full((112, 112, 3), 128, dtype=np.uint8)
    geom = GeomFeatures(mar_inner=0.42, mar_outer=0.51, mouth_box_ratio=0.73)

    adapter_probs = adapter.predict(rgb, geom)

    arr = rgb.astype(np.float32) / 255.0
    arr = (np.transpose(arr, (2, 0, 1))[None, ...] - np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)) / np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    with torch.no_grad():
        pt_logits = model(torch.from_numpy(arr), torch.tensor([[0.42, 0.51, 0.73]], dtype=torch.float32))
        pt_probs = torch.softmax(pt_logits, dim=1).numpy()[0]

    assert abs(adapter_probs.Normal - float(pt_probs[0])) < 1e-5
    assert abs(adapter_probs.Talking - float(pt_probs[1])) < 1e-5
    assert abs(adapter_probs.Yawning - float(pt_probs[2])) < 1e-5
