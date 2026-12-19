# Driver Yawning Detection — Web Platform

Implementasi aplikasi web dari [`PRD_Website_Yawning_Detection.md`](PRD_Website_Yawning_Detection.md) menggunakan arsitektur 3-tier **FastAPI** (backend) dan **Next.js + TypeScript** (frontend).

## 1. Ekspor Model Bundle (Phase 0)
1. Buka `driver_yawning_detection_v3.ipynb` dan jalankan dengan `QUICK_MODE = False`.
2. Section 15 (`export_model_bundle`) akan menghasilkan folder `model_bundle/` berisi:
   - `model.onnx`
   - `scaler.json`
   - `model_meta.json`
3. Salin isi `model_bundle/` ke `backend/model_bundle/`.
   > Jika `backend/model_bundle/` belum ada dan `ALLOW_DEMO_FALLBACK=true`, backend berjalan dalam mode demo heuristik berbasis rasio MAR.

## 2. Menjalankan Secara Lokal (Development)

### Backend (FastAPI)
```powershell
cd f:\comvis\backend
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8000
```
Jalankan unit & contract test:
```powershell
cd f:\comvis\backend
python -m pytest -v
```

### Frontend (Next.js)
```powershell
cd f:\comvis\frontend
npm install
npm run dev
```
Buka `http://localhost:3000`.

## 3. Menjalankan dengan Docker Compose
```powershell
cd f:\comvis
docker compose up --build
```
