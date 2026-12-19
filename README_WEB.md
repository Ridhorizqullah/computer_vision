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

## 3. Menjalankan dengan Docker Compose (Lokal & VPS Tencent)

### Lokal
```powershell
cd f:\comvis
docker compose up --build
```

### Deploy ke VPS Tencent Cloud
1. **Buka Firewall di Console Tencent Cloud** (Security Group / Lighthouse Firewall): izinkan TCP port `3000` (Frontend) dan `8000` (Backend API).
2. **SSH ke VPS**, pastikan Docker & Docker Compose terpasang, lalu clone repo:
   ```bash
   git clone https://github.com/Ridhorizqullah/computer_vision.git
   cd computer_vision
   ```
3. **Konfigurasi `.env`** (wajib agar frontend tidak memanggil `localhost` di browser user):
   ```bash
   cp .env.example .env
   # Edit .env, ganti dengan IP Publik VPS Anda, misal:
   # CORS_ORIGINS=http://<IP_VPS>:3000
   # NEXT_PUBLIC_API_URL=http://<IP_VPS>:8000
   ```
4. *(Opsional)* Salin folder `model_bundle/` hasil ekspor notebook ke `backend/model_bundle/`.
5. **Build & jalankan di background:**
   ```bash
   docker compose up -d --build
   docker compose logs -f
   ```
6. Buka `http://<IP_VPS>:3000`.
   > **Catatan Webcam (Live Monitor):** Browser memblokir akses kamera (`getUserMedia`) di HTTP non-localhost. Untuk uji webcam di VPS tanpa domain HTTPS, gunakan SSH port forwarding dari laptop Anda:
   > `ssh -L 3000:localhost:3000 -L 8000:localhost:8000 user@<IP_VPS>` lalu buka `http://localhost:3000`. Untuk produksi publik, pasang reverse proxy HTTPS (Nginx/Caddy + domain).
