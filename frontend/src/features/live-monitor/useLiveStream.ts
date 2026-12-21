"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { getWsStreamUrl } from "@/lib/apiClient";
import type { ApiResponse, FramePredictionData } from "@/types/api";
import type { ProbPoint } from "@/components/ProbabilityChart";

export function useLiveStream() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const timerRef = useRef<number | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [isRunning, setIsRunning] = useState(false);
  const [threshold, setThreshold] = useState(0.7);
  const [emaAlpha, setEmaAlpha] = useState(0.25);
  const [audioEnabled, setAudioEnabled] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [latest, setLatest] = useState<FramePredictionData | null>(null);
  const [history, setHistory] = useState<ProbPoint[]>([]);

  const playBeep = useCallback(() => {
    try {
      const ctx = new AudioContext();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = 880;
      gain.gain.value = 0.08;
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.15);
    } catch {
      // Ignore if browser blocks audio before gesture
    }
  }, []);

  const drawOverlay = useCallback((d: FramePredictionData) => {
    const ov = overlayRef.current;
    const cap = canvasRef.current;
    if (!ov || !cap || cap.width === 0 || cap.height === 0) return;
    if (ov.width !== cap.width || ov.height !== cap.height) {
      ov.width = cap.width;
      ov.height = cap.height;
    }
    const ctx = ov.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, ov.width, ov.height);
    if (!d.face_detected) return;

    const items =
      d.faces && d.faces.length > 0
        ? d.faces.map((f) => ({
            label: `#${f.face_index} ${f.predicted_class}`,
            cls: f.predicted_class,
            probs: f.probs,
            bbox: f.mouth_bbox,
            landmarks: f.mouth_landmarks,
          }))
        : [
            {
              label: d.predicted_class,
              cls: d.predicted_class,
              probs: d.smoothed_probs,
              bbox: d.mouth_bbox,
              landmarks: d.mouth_landmarks,
            },
          ];

    for (const item of items) {
      const color =
        item.cls === "Yawning"
          ? "#fb7185"
          : item.cls === "Talking"
          ? "#fbbf24"
          : "#34d399";

      if (item.bbox && item.bbox.length === 4) {
        const [x1, y1, x2, y2] = item.bbox;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        const p = item.probs
          ? Math.round(item.probs[item.cls as keyof typeof item.probs] * 100)
          : null;
        ctx.fillStyle = color;
        ctx.font = "bold 13px monospace";
        ctx.fillText(p !== null ? `${item.label} ${p}%` : item.label, x1, Math.max(14, y1 - 6));
      }

      if (item.landmarks) {
        ctx.fillStyle = "#38bdf8";
        for (const [lx, ly] of item.landmarks) {
          ctx.beginPath();
          ctx.arc(lx, ly, 2, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  }, []);

  const stop = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setIsRunning(false);
  }, []);

  const start = useCallback(async () => {
    setError(null);
    setHistory([]);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Akses kamera diblokir browser pada HTTP non-localhost. Gunakan HTTPS (domain + Caddy) atau SSH tunnel ke localhost.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      const ws = new WebSocket(getWsStreamUrl());
      wsRef.current = ws;

      ws.onmessage = (ev) => {
        const msg: ApiResponse<FramePredictionData> = JSON.parse(ev.data);
        if (msg.status === "success" && msg.data) {
          const d = msg.data;
          setLatest(d);
          drawOverlay(d);
          if (d.smoothed_probs) {
            setHistory((prev) => [
              ...prev.slice(-39),
              { timestamp_s: d.timestamp_s, probs: d.smoothed_probs! },
            ]);
          }
          if (d.is_alert_active && audioEnabled) {
            playBeep();
          }
        } else if (msg.status === "error") {
          setError(msg.message);
        }
      };

      ws.onerror = () => setError("Koneksi WebSocket ke backend gagal.");

      const startTime = performance.now();
      timerRef.current = window.setInterval(() => {
        if (!videoRef.current || !canvasRef.current || ws.readyState !== WebSocket.OPEN) return;
        const v = videoRef.current;
        if (v.videoWidth === 0) return;

        const maxW = 640;
        const scale = Math.min(1, maxW / v.videoWidth);
        const w = Math.round(v.videoWidth * scale);
        const h = Math.round(v.videoHeight * scale);
        canvasRef.current.width = w;
        canvasRef.current.height = h;
        const ctx = canvasRef.current.getContext("2d");
        if (!ctx) return;
        ctx.drawImage(v, 0, 0, w, h);

        const b64 = canvasRef.current.toDataURL("image/jpeg", 0.75);
        ws.send(
          JSON.stringify({
            image_b64: b64,
            timestamp_s: (performance.now() - startTime) / 1000,
            threshold,
            ema_alpha: emaAlpha,
          })
        );
      }, 150);

      setIsRunning(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Gagal mengakses kamera.");
      stop();
    }
  }, [audioEnabled, emaAlpha, playBeep, stop, threshold]);

  useEffect(() => stop, [stop]);

  return {
    videoRef,
    canvasRef,
    overlayRef,
    isRunning,
    threshold,
    setThreshold,
    emaAlpha,
    setEmaAlpha,
    audioEnabled,
    setAudioEnabled,
    error,
    latest,
    history,
    start,
    stop,
  };
}
