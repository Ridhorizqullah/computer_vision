import base64
import json
import time
import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from app.domain.contracts import err, ok
from app.domain.temporal_state import TemporalAlertStateMachine
from app.services.inference_service import InferenceService

router = APIRouter(tags=["stream"])


def _decode_jpeg_bytes(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Invalid image frame")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@router.websocket("/ws/stream")
async def stream_inference(websocket: WebSocket):
    await websocket.accept()
    container = websocket.app.state.container
    state_machine = TemporalAlertStateMachine()
    infer_svc = InferenceService(
        extractor=container.extractor,
        engine=container.engine,
        state_machine=state_machine,
    )
    start_ts = time.monotonic()

    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break

            threshold_override = None
            ema_override = None
            timestamp_s = time.monotonic() - start_ts

            try:
                if msg.get("bytes") is not None:
                    rgb = _decode_jpeg_bytes(msg["bytes"])
                elif msg.get("text") is not None:
                    payload = json.loads(msg["text"])
                    b64 = payload.get("image_b64", "")
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    rgb = _decode_jpeg_bytes(base64.b64decode(b64))
                    if "timestamp_s" in payload:
                        timestamp_s = float(payload["timestamp_s"])
                    if "threshold" in payload:
                        threshold_override = float(payload["threshold"])
                    if "ema_alpha" in payload:
                        ema_override = float(payload["ema_alpha"])
                else:
                    continue

                pred = infer_svc.process_frame(
                    rgb_frame=rgb,
                    timestamp_s=timestamp_s,
                    threshold_override=threshold_override,
                    ema_alpha_override=ema_override,
                )
                await websocket.send_json(ok(data=pred.model_dump()))
            except Exception as exc:
                await websocket.send_json(err(message=str(exc), errors=[{"field": "frame", "reason": str(exc)}]))
    except WebSocketDisconnect:
        pass
