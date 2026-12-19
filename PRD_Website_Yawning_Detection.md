# PRD: Driver Yawning Detection Web Platform

**Status:** Draft Siap Implementasi  
**Sumber Riset:** [`driver_yawning_detection_v3.ipynb`](file:///f:/comvis/driver_yawning_detection_v3.ipynb), [`Laporan_Refactor_v3.md`](file:///f:/comvis/Laporan_Refactor_v3.md), [`main.tex`](file:///f:/comvis/revisi-v2/main.tex)  
**Arsitektur Acuan:** `/architecture-design` (Deep Modules, Seams & Adapters, 3-Tier Layer Invariance, Container/Presentational)

---

## 1. Ringkasan Eksekutif & Konteks Riset

Project Computer Vision ini mendeteksi indikator kantuk pengemudi melalui peristiwa **menguap (yawning)** pada 3 kelas: `Normal (0)`, `Talking (1)`, dan `Yawning (2)`, dengan fokus ketahanan lintas-domain dari pencahayaan siang (**YawDD**) ke malam (**NITYMED**).

### Kesenjangan Saat Ini (Notebook $\rightarrow$ Production)
- Pipeline training, strong labeling, dan demo offline (`generate_demo_video()`) sudah ada di `driver_yawning_detection_v3.ipynb`.
- **Gap:** Belum ada ekspor artefak model siap-produksi (ONNX + parameter normalisasi) dan belum ada antarmuka web untuk inferensi real-time maupun analisis video.
- **Catatan Validitas:** Angka output yang tersimpan di `v2` berasal dari `QUICK_MODE=True` (weak label). Implementasi web wajib menggunakan model hasil run penuh `v3` (`QUICK_MODE=False`, strong segment labels).

### Tujuan Produk
Mengubah model `FusionLiteNet` (dan varian `MODEL_REGISTRY`) menjadi aplikasi web interaktif untuk:
1. **Live Webcam Detection:** Deteksi menguap real-time dengan peringatan visual/audio dan grafik probabilitas.
2. **Video Batch Analysis:** Unggah video pengemudi, jalankan inferensi + agregasi event, tampilkan timeline segmen & video beranotasi.
3. **Cross-Domain Benchmark Explorer:** Visualisasi performa model (Macro-F1, Recall Yawning, FA/jam, Event-F1) antara domain Siang vs Malam.

---

## 2. Target Pengguna & Use Case

| Persona | Kebutuhan Utama | Fitur Kunci |
| :--- | :--- | :--- |
| **Peneliti / Penguji Skripsi** | Mendemonstrasikan model lintas-domain tanpa membuka Colab/Jupyter | Live Webcam Demo, Benchmark Explorer, Video Upload |
| **Fleet / Safety Evaluator** | Mengecek rekaman dashcam/kabin untuk mendeteksi kejadian menguap | Batch Video Analysis, Timeline Segmen, Ekspor CSV/JSON |
| **Developer** | Mengintegrasikan model ke sistem monitoring kabin | REST & WebSocket API dengan kontrak JSON standar |

---

## 3. Prasyarat Teknis: Model Bundle Contract (Bridge dari Notebook v3)

Sebelum website dibangun, notebook `v3` harus mengekspor satu direktori bundel model (`model_bundle/`) agar preprocessing di web **100% identik** dengan saat training:

```text
model_bundle/
├── model.onnx            # Ekspor PyTorch -> ONNX (opset 17), input: img [B,3,112,112], geom [B,3]
├── scaler.json           # Mean & std StandardScaler untuk FUSION_LITE_FEATURES
└── model_meta.json       # Konfigurasi inferensi & versi kontrak
```

**Spesifikasi `model_meta.json` (berdasarkan `CONFIG` di v3):**
- `classes`: `["Normal", "Talking", "Yawning"]`
- `backbone`: `"MobileNetV4-Conv-S"` (`mobilenetv4_conv_small.e2400_r224_in1k`) atau model terpilih dari `MODEL_REGISTRY`
- `architecture`: `"FusionLiteNet"`
- `geom_features`: `["mar_inner", "mar_outer", "mouth_box_ratio"]`
- `input_size`: `112` (crop persegi dengan `crop_scale_face = 0.60` terhadap lebar wajah)
- `normalization`: `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`
- `temporal_defaults`: `ema_alpha = 0.35`, `yawn_prob_threshold = 0.5`, `min_event_s = 1.5`, `merge_gap_s = 1.0`, `alert_hold_s = 1.0`

---

## 4. Lingkup Fitur (Scope)

### MVP (Phase 1 & 2)
1. **Live Webcam Monitoring:**
   - Akses kamera browser (`getUserMedia`).
   - Ekstraksi 478 landmark wajah (MediaPipe Face Landmarker) $\rightarrow$ hitung `mar_inner`, `mar_outer`, `mouth_box_ratio` + crop mulut `112x112`.
   - Stream frame/fitur ke backend via WebSocket (atau inferensi client-side ONNX Runtime Web sebagai opsi lanjutan).
   - Tampilan: video feed + bounding box mulut, status kelas aktif, grafik probabilitas 5 detik terakhir (`P(Normal)`, `P(Talking)`, `P(Yawning)`), garis threshold `0.5`, dan banner + audio alert saat event Yawning terkonfirmasi.
   - Kontrol pengguna: Start/Stop kamera, slider `yawn_prob_threshold` & `ema_alpha`, toggle audio alert.
2. **Video Upload & Analysis:**
   - Unggah video (`.mp4`, `.avi`, `.mov`, `.mkv`, maks. 200 MB).
   - Proses asinkron (job queue) dengan progress indicator.
   - Output: tabel event menguap (`start_s`, `end_s`, `duration_s`, `peak_prob`), total durasi & jumlah kejadian, video hasil overlay, serta tombol unduh CSV/JSON.

### V2 (Phase 3)
3. **Cross-Domain Benchmark Dashboard:**
   - Membaca artefak `results_*.csv` / `tables_*.xlsx` hasil run penuh `v3`.
   - Perbandingan interaktif antar-backbone (`MobileNetV4-Conv-S`, `MobileNetV2`, `MobileNetV3-Small`, `StarNet-S1`, `RepViT-M0.9`) & jenis model (`ImageClassifier`, `GeometricMLP`, `FusionLiteNet`) pada domain YawDD vs NITYMED.

### Non-Goals (Di Luar Lingkup)
- Pelatihan ulang model di browser/server web.
- Estimasi tingkat kantuk klinis (skala KSS) — sistem hanya mendeteksi indikator menguap.
- Penyimpanan permanen rekaman webcam pengguna (privacy-by-design).

---

## 5. Arsitektur Sistem (`/architecture-design`)

### A. Diagram Aliran Data
```text
[Browser: Next.js + TypeScript]
   ├── Webcam / Video File
   ├── (Opsional) MediaPipe JS Landmark Extractor
   └── WebSocket / REST API
           │
           ▼
[Backend: FastAPI (Python 3.11+)]
   ├── 1. Transport Layer   : Route handlers & WebSocket endpoints (validasi Pydantic)
   ├── 2. Domain Service    : TemporalAlertStateMachine, VideoAnalysisService, InferenceService
   └── 3. Adapters (Seams)  : OnnxInferenceAdapter, MediaPipeAdapter, LocalJobStorageAdapter
```

### B. Deep Modules & Seams (Isolasi Batas Eksternal)

| Komponen | Jenis | Antarmuka Publik (Small Interface) | Implementasi Tersembunyi (Deep Implementation) |
| :--- | :--- | :--- | :--- |
| **`TemporalAlertStateMachine`** | Deep Module (Pure Logic) | `update(probs, timestamp_s) -> AlertState` | EMA smoothing (`alpha=0.35`), hysteresis `alert_hold_s`, penggabungan gap (`merge_gap_s=1.0`), filter durasi minimum (`min_event_s=1.5`). |
| **`LandmarkExtractorPort`** | Seam (Protocol/ABC) | `extract(rgb_frame) -> LandmarkResult \| None` | `MediaPipeFaceMeshAdapter`: deteksi 478 titik, kalkulasi rasio `mar_inner`, `mar_outer`, `mouth_box_ratio`, kalkulasi bbox crop `0.60 * face_width`. |
| **`InferenceEnginePort`** | Seam (Protocol/ABC) | `predict(mouth_crop, geom_vec) -> ClassProbs` | `OnnxRuntimeAdapter`: load `model.onnx` & `scaler.json`, ImageNet normalize, standardisasi fitur geometri, eksekusi ONNX session. |
| **`JobStoragePort`** | Seam (Protocol/ABC) | `save_upload()`, `get_path()`, `save_result()` | `LocalDiskStorageAdapter` (MVP) / `S3StorageAdapter` (Prod) dengan auto-cleanup TTL. |

> **Aturan Ketat:** Layer Domain Service **dilarang** mengimpor `onnxruntime`, `mediapipe`, `cv2.VideoCapture` secara langsung tanpa melalui Seam/Adapter, agar seluruh logika bisnis dapat di-unit-test secara instan menggunakan fake/in-memory adapter.

### C. 3-Tier Layer Invariance (Backend)
1. **Transport (`app/api/v1/`):** Parsing multipart/JSON/WebSocket, validasi ukuran & ekstensi file, memetakan error domain ke HTTP status (`400`, `413`, `422`, `500`).
2. **Domain Service (`app/services/`):** Orkestrasi ekstraksi $\rightarrow$ inferensi $\rightarrow$ temporal state machine. Tidak tahu-menahu soal HTTP/FastAPI.
3. **Adapters & Repository (`app/adapters/`):** Eksekusi model ONNX, pembacaan frame OpenCV/MediaPipe, penyimpanan job status & file sementara.

### D. Frontend Architecture (Next.js App Router + TypeScript + Tailwind)
- **Container vs Presentational:**
  - **Containers** (`features/live-monitor/LiveMonitorContainer.tsx`, `features/video-analysis/VideoAnalysisContainer.tsx`): Mengelola state lokal (colocation), koneksi WebSocket, polling status job, dan meneruskan data bersih ke komponen UI.
  - **Presentational** (`components/ProbabilityChart.tsx`, `components/AlertBanner.tsx`, `components/EventTimeline.tsx`, `components/MetricTable.tsx`): Pure components yang hanya menerima `props` dan merender UI. Dilarang melakukan `fetch` atau mengakses global store di dalam komponen presentational.
- **State Colocation:** State threshold, status kamera, dan buffer grafik 5 detik disimpan di custom hook lokal fitur terkait (`useLiveStream.ts`), bukan di global Redux/Zustand store.

---

## 6. Kontrak API & Payload Standar

Semua endpoint REST mengembalikan format amplop standar:
- **Sukses:** `{ "status": "success", "message": string, "data": T }`
- **Error:** `{ "status": "error", "message": string, "errors": [{ "field": string, "reason": string }] }`

### Daftar Endpoint MVP

1. **`GET /api/v1/health`**
   - **Data:** `{ "model_name": "FusionLiteNet", "backbone": "MobileNetV4-Conv-S", "classes": ["Normal", "Talking", "Yawning"], "runtime": "onnxruntime-cpu" }`
2. **`WS /api/v1/ws/stream`**
   - **Client $\rightarrow$ Server:** Binary JPEG frame (atau JSON base64 + `timestamp_ms` + optional config override `threshold`, `ema_alpha`).
   - **Server $\rightarrow$ Client:**
     ```json
     {
       "status": "success",
       "data": {
         "timestamp_s": 12.4,
         "face_detected": true,
         "raw_probs": { "Normal": 0.12, "Talking": 0.18, "Yawning": 0.70 },
         "smoothed_probs": { "Normal": 0.20, "Talking": 0.22, "Yawning": 0.58 },
         "predicted_class": "Yawning",
         "is_alert_active": true,
         "geom": { "mar_inner": 0.62, "mar_outer": 0.71, "mouth_box_ratio": 0.84 }
       }
     }
     ```
3. **`POST /api/v1/videos/analyze`**
   - **Request:** `multipart/form-data` (`file`, opsional `threshold`, `ema_alpha`).
   - **Response (`202 Accepted`):** `{ "status": "success", "message": "Job queued", "data": { "job_id": "uuid" } }`
4. **`GET /api/v1/videos/jobs/{job_id}`**
   - **Response (`200 OK`):** `{ "status": "success", "message": "OK", "data": { "job_id": "...", "state": "completed", "progress": 100, "summary": { "duration_s": 30.0, "yawn_count": 2, "yawn_events": [...] }, "annotated_video_url": "/api/v1/videos/jobs/{job_id}/artifact" } }`
5. **`GET /api/v1/benchmarks`** (V2)
   - **Response:** Data terstruktur dari `results_*.csv` untuk tabel & grafik domain shift.

---

## 7. Kebutuhan Non-Fungsional, Keamanan & Testing

### Performa
- **Latensi Inferensi Live:** Target $\le 50\text{ ms}$ per frame di CPU standar ($\ge 15\text{–}20\text{ FPS}$ efektif; sampling rate minimum `5.0 fps` sesuai `CONFIG["sample_fps"]` tetap valid).
- **Ukuran Payload Frame:** Resize sisi terpanjang frame webcam ke maks. `640px` di client sebelum dikirim lewat WebSocket.

### Keamanan & Privasi
- **Validasi File Upload:** Cek ekstensi, MIME type, magic bytes video, dan batas ukuran (`<= 200 MB`) di Transport layer. Gunakan nama file acak (`uuid`) untuk mencegah path traversal.
- **Privasi:** Frame webcam diproses in-memory dan langsung dibuang. File video upload dihapus otomatis oleh background cleanup setelah TTL (mis. 1 jam).
- **Konfigurasi:** Semua path model, batas ukuran file, CORS origins, dan TTL diatur via `.env` / environment variables.

### Strategi Testing
1. **Parity Test (Kritis):** Bandingkan output probabilitas `OnnxRuntimeAdapter` + `MediaPipeFaceMeshAdapter` terhadap output PyTorch `FusionLiteNet` pada 10 frame sampel dari `v3` (toleransi selisih $\le 10^{-4}$).
2. **Unit Test Domain Service:** Uji `TemporalAlertStateMachine` (EMA, `min_event_s`, `merge_gap_s`, `alert_hold_s`) dengan deret probabilitas sintetis tanpa menyalakan server atau model.
3. **API Contract Test:** Uji endpoint FastAPI menggunakan `TestClient` dengan `FakeInferenceAdapter`.

---

## 8. Roadmap Implementasi

| Fase | Deliverable Utama | Kriteria Selesai (DoD) |
| :--- | :--- | :--- |
| **Phase 0: Model Export** | Tambah cell ekspor ONNX + `scaler.json` + `model_meta.json` di `driver_yawning_detection_v3.ipynb` | `model_bundle/` dihasilkan dari run `QUICK_MODE=False`; parity test PyTorch vs ONNX lolos |
| **Phase 1: Backend Core** | Repo FastAPI dengan struktur 3-tier + `OnnxRuntimeAdapter` + `MediaPipeAdapter` + `TemporalAlertStateMachine` | Unit test domain & parity test hijau; `WS /ws/stream` berjalan lokal |
| **Phase 2: Frontend MVP** | Aplikasi Next.js (Live Monitor + Video Upload) dengan Container/Presentational separation | User bisa webcam live dengan alert real-time & upload video hingga mendapat timeline + hasil overlay |
| **Phase 3: Benchmark & Deploy** | Benchmark Explorer + Docker Compose (Backend + Frontend) + dokumentasi run | `docker compose up` langsung berjalan di dev/prod tanpa konfigurasi manual berulang |
