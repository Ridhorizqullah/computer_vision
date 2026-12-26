import json
import os
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
from app.domain.contracts import ClassProbs, GeomFeatures


class OnnxInferenceAdapter:
    """
    Adapter behind InferenceEnginePort.
    Loads exported ONNX model + scaler.json + model_meta.json from model_bundle/.
    Supports explicit demo fallback when bundle is not yet exported from notebook.
    """

    def __init__(self, bundle_dir: str, allow_demo_fallback: bool = True) -> None:
        self.bundle_dir = bundle_dir
        self._session = None
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None
        self._all_geom_features: List[str] = ["mar_inner", "mar_outer", "mouth_box_ratio"]
        self._input_size: int = 112
        self._imagenet_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
        self._imagenet_std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
        self._meta: Dict[str, Any] = {
            "model_name": "FusionLiteNet",
            "backbone": "MobileNetV4-Conv-S",
            "classes": ["Normal", "Talking", "Yawning"],
            "runtime": "demo-heuristic",
            "bundle_loaded": False,
        }
        self._load_bundle(allow_demo_fallback)

    def _load_bundle(self, allow_demo_fallback: bool) -> None:
        onnx_path = os.path.join(self.bundle_dir, "model.onnx")
        scaler_path = os.path.join(self.bundle_dir, "scaler.json")
        meta_path = os.path.join(self.bundle_dir, "model_meta.json")

        if not (os.path.exists(onnx_path) and os.path.exists(scaler_path) and os.path.exists(meta_path)):
            if not allow_demo_fallback:
                raise FileNotFoundError(f"Model bundle not found in {self.bundle_dir}")
            return

        import onnxruntime as ort

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        with open(scaler_path, "r", encoding="utf-8") as f:
            scaler = json.load(f)

        self._session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self._input_names = [inp.name for inp in self._session.get_inputs()]
        self._mean = np.array(scaler["mean"], dtype=np.float32)
        self._std = np.array(scaler["std"], dtype=np.float32)
        self._all_geom_features = scaler.get("all_geom_features", self._all_geom_features)
        self._input_size = int(meta.get("input_size", 112))
        self._imagenet_mean = np.array(meta.get("imagenet_mean", [0.485, 0.456, 0.406]), dtype=np.float32).reshape(1, 3, 1, 1)
        self._imagenet_std = np.array(meta.get("imagenet_std", [0.229, 0.224, 0.225]), dtype=np.float32).reshape(1, 3, 1, 1)
        self._meta = {
            "model_name": meta.get("architecture", "FusionLiteNet"),
            "backbone": meta.get("backbone", "MobileNetV4-Conv-S"),
            "classes": meta.get("classes", ["Normal", "Talking", "Yawning"]),
            "runtime": "onnxruntime-cpu",
            "bundle_loaded": True,
        }

    @property
    def metadata(self) -> Dict[str, Any]:
        return dict(self._meta)

    def _preprocess_image(self, mouth_crop_rgb: np.ndarray) -> np.ndarray:
        resized = cv2.resize(mouth_crop_rgb, (self._input_size, self._input_size), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]  # [1, 3, H, W]
        return (arr - self._imagenet_mean) / self._imagenet_std

    def _preprocess_geom(self, geom: GeomFeatures) -> np.ndarray:
        n_feat = len(self._all_geom_features)
        vec = np.zeros(n_feat, dtype=np.float32)
        mapping = {
            "mar_inner": geom.mar_inner,
            "mar_outer": geom.mar_outer,
            "mouth_box_ratio": geom.mouth_box_ratio,
        }
        for i, name in enumerate(self._all_geom_features):
            if name in mapping:
                vec[i] = float(mapping[name])
        if self._mean is not None and self._std is not None:
            safe_std = np.where(self._std > 1e-8, self._std, 1.0)
            vec = (vec - self._mean) / safe_std
        return vec[None, :]

    def predict(self, mouth_crop_rgb: np.ndarray, geom: GeomFeatures) -> ClassProbs:
        if self._session is None:
            # Explicit demo heuristic when ONNX bundle is not yet exported
            mar = geom.mar_inner
            if mar >= 0.45:
                return ClassProbs(Normal=0.10, Talking=0.15, Yawning=0.75)
            if mar >= 0.18:
                return ClassProbs(Normal=0.25, Talking=0.60, Yawning=0.15)
            return ClassProbs(Normal=0.82, Talking=0.13, Yawning=0.05)

        img_tensor = self._preprocess_image(mouth_crop_rgb)
        feeds = {"img": img_tensor}
        if "geom" in getattr(self, "_input_names", ["img", "geom"]):
            feeds["geom"] = self._preprocess_geom(geom)
        logits = self._session.run(["logits"], feeds)[0][0]
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        return ClassProbs(
            Normal=float(probs[0]),
            Talking=float(probs[1]),
            Yawning=float(probs[2]),
        )
