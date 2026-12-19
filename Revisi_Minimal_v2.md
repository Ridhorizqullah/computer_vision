# Revisi minimal v2 → `driver_yawning_detection_v2_minimal.ipynb`

Hanya 3 perubahan. **Tidak diubah:** MobileNetV4, FusionNet, optimizer, scheduler, loss, sampler, augmentasi, split, loop training. Nomor cell = indeks notebook v2 (0–43). Output lama dihapus karena berasal dari QUICK_MODE=True; jalankan ulang dari atas.

## Perubahan 1 — Strong labeling (`yawn_segments.csv`)
**Cell diedit:** 4 (config), 9 (markdown), 10 (`b2032091`), 11 (`576cc44b`).

**Kode lama (cell 10):**
```python
def load_annotations(path):
    if not os.path.exists(path):
        return {}
    a = pd.read_csv(path).dropna(subset=["start_s", "end_s"])
    ann = {}
    for r in a.itertuples():
        ann.setdefault(r.video_uid, []).append((float(r.start_s), float(r.end_s), int(getattr(r, "label", 2))))
    return ann


def export_annotation_template(df_index_list, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tpl = pd.concat(df_index_list)
    tpl = tpl[tpl["video_label"] == 2][["video_uid", "rel_path", "duration_s"]].copy()
    tpl["start_s"], tpl["end_s"], tpl["label"] = np.nan, np.nan, 2
    tpl_path = path.replace(".csv", "_TEMPLATE.csv")
    tpl.to_csv(tpl_path, index=False)
    return tpl_path


ANNOTATIONS = load_annotations(CONFIG["annotation_csv"])
LABEL_MODE = "segment" if ANNOTATIONS else "weak"
if LABEL_MODE == "weak":
    tpl = export_annotation_template([df_vid_yawdd, df_vid_nity], CONFIG["annotation_csv"])
    print("!!! LABEL_MODE = 'weak' : label frame = label video. Template anotasi dibuat di:\n   ", tpl)
    print("    Satu baris per kejadian menguap (duplikasi baris untuk video dengan beberapa yawn).")
else:
    print(f"LABEL_MODE = 'segment' : {len(ANNOTATIONS)} video memiliki anotasi segmen.")


def frame_label(video_uid, video_label, t_s, cfg=CONFIG):
    """Label frame: segmen anotasi jika ada; frame dekat batas segmen -> -1 (dibuang)."""
    segs = ANNOTATIONS.get(video_uid)
    if not segs:
        return video_label
    m = cfg["ignore_margin_s"]
    for s, e, lbl in segs:
        if s <= t_s <= e:
            return lbl
        if (s - m) <= t_s < s or e < t_s <= (e + m):
            return -1
    return cfg["outside_segment_label"]
```
**Kode baru (cell 10):**
```python
def _video_keys(rel_path, video_uid):
    rel = rel_path.replace("\\", "/").lower()
    base = os.path.basename(rel)
    return {rel, base, os.path.splitext(base)[0], str(video_uid).lower()}


def load_annotations(path, df_index):
    """
    Baca yawn_segments.csv (kolom: video,start_s,end_s) -> {video_uid: [(start_s, end_s, 2), ...]}.
    `video` = nama file, nama tanpa ekstensi, atau path relatif. Baris tak cocok / ambigu / tidak valid dilaporkan.
    """
    if not os.path.exists(path):
        return {}
    a = pd.read_csv(path)
    a.columns = [c.strip().lower() for c in a.columns]
    if "video" not in a.columns and "video_uid" in a.columns:     # format lama v2 tetap terbaca
        a = a.rename(columns={"video_uid": "video"})
    miss = [c for c in ("video", "start_s", "end_s") if c not in a.columns]
    if miss:
        raise ValueError(f"{path}: kolom wajib hilang {miss}. Format: video,start_s,end_s")
    a["start_s"] = pd.to_numeric(a["start_s"], errors="coerce"); a["end_s"] = pd.to_numeric(a["end_s"], errors="coerce")
    a = a.dropna(subset=["video", "start_s", "end_s"])

    lookup = {}
    for r in df_index.itertuples():
        for k in _video_keys(r.rel_path, r.video_uid):
            lookup.setdefault(k, set()).add(r.video_uid)
    dur = df_index.set_index("video_uid")["duration_s"].to_dict()
    ann, bad = {}, {"tak_cocok": [], "ambigu": [], "tidak_valid": []}
    for r in a.itertuples():
        key = str(r.video).strip().replace("\\", "/").lower()
        c = lookup.get(key) or lookup.get(os.path.basename(key)) or lookup.get(os.path.splitext(os.path.basename(key))[0])
        if not c:
            bad["tak_cocok"].append(r.video); continue
        if len(c) > 1:
            bad["ambigu"].append(r.video); continue
        uid = next(iter(c)); s, e = float(r.start_s), float(r.end_s)
        if not (0 <= s < e) or e > dur.get(uid, np.inf) + 1.0:
            bad["tidak_valid"].append((r.video, s, e)); continue
        ann.setdefault(uid, []).append((s, e, 2))
    for k, v in bad.items():
        if v:
            warnings.warn(f"yawn_segments.csv: {len(v)} baris {k}: {v[:5]}", stacklevel=2)
    return ann


_ALL_INDEX = pd.concat([df_vid_yawdd, df_vid_nity], ignore_index=True)
ANNOTATIONS = load_annotations(CONFIG["annotation_csv"], _ALL_INDEX)
LABEL_MODE = "segment" if ANNOTATIONS else "weak"
ANNOT_HASH = (hashlib.md5(open(CONFIG["annotation_csv"], "rb").read()).hexdigest()[:8]
              if os.path.exists(CONFIG["annotation_csv"]) else "none")

if LABEL_MODE == "weak":
    _tpl = _ALL_INDEX[_ALL_INDEX["video_label"] == 2][["rel_path", "duration_s"]].copy()
    _tpl.insert(0, "video", _tpl["rel_path"].str.replace("\\", "/", regex=False))
    _tpl["start_s"], _tpl["end_s"] = np.nan, np.nan
    os.makedirs(os.path.dirname(CONFIG["annotation_csv"]), exist_ok=True)
    _tpl_path = CONFIG["annotation_csv"].replace(".csv", "_TEMPLATE.csv")
    _tpl[["video", "start_s", "end_s", "duration_s"]].to_csv(_tpl_path, index=False)
    _msg = (f"FILE ANOTASI TIDAK DITEMUKAN / KOSONG: {CONFIG['annotation_csv']}\n"
            "LABEL_MODE='weak': semua frame video Yawning berlabel Yawning (termasuk mulut tertutup) -> label noise masif; "
            "metrik TIDAK valid untuk klaim deteksi menguap.\nTemplate (isi start_s,end_s lalu simpan sebagai yawn_segments.csv): " + _tpl_path)
    warnings.warn(_msg, stacklevel=2)
    display(HTML("<div style='border:2px solid #c62828;padding:8px;color:#b71c1c;font-weight:600'>" + _msg.replace("\n", "<br>") + "</div>"))
else:
    print(f"LABEL_MODE = 'segment' : {len(ANNOTATIONS)} video beranotasi | policy = {CONFIG['label_policy']}")
    for ds, g in _ALL_INDEX[_ALL_INDEX.video_label == 2].groupby("dataset"):
        k = int(g.video_uid.isin(ANNOTATIONS).sum())
        print(f"  cakupan video Yawning [{ds}]: {k}/{len(g)}" + ("" if k == len(g) else
              f"  <-- {len(g) - k} video TANPA anotasi (policy '{CONFIG['label_policy']}')"))


def frame_label(video_uid, video_label, t_s, cfg=CONFIG):
    """Label frame dari timestamp t_s. -1 = dekat batas segmen (dibuang); -2 = video Yawning tanpa anotasi (dibuang, policy strict)."""
    segs = ANNOTATIONS.get(video_uid)
    if segs:
        m = cfg["ignore_margin_s"]
        for s, e, lbl in segs:
            if s <= t_s <= e:
                return lbl
        for s, e, _ in segs:
            if (s - m) <= t_s < s or e < t_s <= (e + m):
                return -1
        return cfg["outside_segment_label"]
    if video_label == 2 and LABEL_MODE == "segment" and cfg["label_policy"] == "strict":
        return -2
    return video_label
```
**Cell 4 — tambah di CONFIG:** `"label_policy": "strict",`

**Cell 11 — lama → baru:**
```python
# lama
+ CROP_VERSION + LABEL_MODE + str(len(ANNOTATIONS))).encode()
if lbl < 0:
    st["boundary_ignored"] += 1
# baru
+ CROP_VERSION + LABEL_MODE + ANNOT_HASH + CONFIG["label_policy"]).encode()
if lbl < 0:
    st["boundary_ignored" if lbl == -1 else "unannotated_yawn_dropped"] += 1
```
**Alasan.** Format CSV lama memakai `video_uid` internal sehingga `video,start_s,end_s` tidak terbaca; video Yawning tanpa anotasi diam-diam memakai label video; hash cache tidak berubah bila detik segmen diedit (crop/label basi dipakai ulang); tidak ada peringatan keras bila file hilang.
**Dampak validitas.** Frame berlabel Yawning kini benar-benar frame menguap; Accuracy/Macro-F1/Recall Yawning mengukur deteksi menguap, bukan kesesuaian dengan label video. Bukti noise di v2: median `jawOpen` Yawning 0.007 < Talking 0.014. Catatan: kelas Yawning menjadi minoritas, jadi bandingkan dengan v2 lewat Macro-F1/Recall Yawning, bukan Accuracy.

## Perubahan 2 — `event_metrics` / false alarm
**Cell diedit:** 30 (`fff9ecd2`; fungsi `event_metrics`, tambah `_merge_close` dan `_overlap`), 29 (markdown). `evaluate()` dan `summarize()` tidak diubah; kunci `fa_per_hour`, `event_f1`, `video_f1` tetap ada.

**Kode lama:**
```python
def event_metrics(df, probs, cfg=CONFIG, label_mode=None):
    label_mode = label_mode or LABEL_MODE
    d = df.reset_index(drop=True)
    sm = smooth_yawn_prob(d, probs, cfg["smooth_window_s"])
    tp = fp = fn = 0; fp_clean = 0; non_yawn_s = 0.0; vid_rows = []
    for vid, g in d.groupby("video_uid", sort=False):
        g = g.sort_values("t_s"); t = g["t_s"].to_numpy()
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0 / cfg["sample_fps"]
        pred = [s for s in _segments(t, sm[g.index] >= cfg["yawn_prob_threshold"], dt) if s[1] - s[0] >= cfg["min_event_s"]]
        gt = _segments(t, g["label"].to_numpy() == 2, dt)
        non_yawn_s += float((g["label"].to_numpy() != 2).sum()) * dt   # weak: hanya video non-yawn yang berkontribusi (label==2 ada di seluruh video yawn)
        used = set()
        for ps in pred:
            cands = [(j, _iou(ps, gs)) for j, gs in enumerate(gt) if j not in used]
            ok = [(j, v) for j, v in cands if (v >= cfg["event_iou"] if label_mode == "segment" else v > 0)]
            if ok:
                used.add(max(ok, key=lambda x: x[1])[0]); tp += 1
            elif label_mode == "weak" and any(_iou(ps, gs) > 0 for gs in gt):
                pass   # weak: satu span GT = seluruh video; prediksi tambahan yang tumpang-tindih bukan false alarm
            else:
                fp += 1
                if not gt:
                    fp_clean += 1
        fn += len(gt) - len(used)
        vid_rows.append({"video_uid": vid, "gt_yawn": len(gt) > 0, "pred_yawn": len(pred) > 0, "n_pred_events": len(pred)})
    P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
    v = pd.DataFrame(vid_rows)
    vtp = int((v.gt_yawn & v.pred_yawn).sum()); vfp = int((~v.gt_yawn & v.pred_yawn).sum()); vfn = int((v.gt_yawn & ~v.pred_yawn).sum())
    vF = 2 * vtp / max(1, 2 * vtp + vfp + vfn)
    return {"event_precision": P, "event_recall": R, "event_f1": 2 * P * R / (P + R) if P + R else 0.0,
            "event_tp": tp, "event_fp": fp, "event_fn": fn,
            "fa_per_hour": (fp_clean if label_mode == "weak" else fp) / (non_yawn_s / 3600) if non_yawn_s > 0 else np.nan,
            "video_f1": vF}
```
**Kode baru:**
```python
def _merge_close(segs, gap):
    out = []
    for s, e in sorted(segs):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def event_metrics(df, probs, cfg=CONFIG, label_mode=None):
    """
    Perbaikan: (1) event prediksi berdekatan digabung; (2) satu GT = satu TP, deteksi tambahan pada GT yang sama
    ('duplikat') atau yang menyentuh GT dengan lokalisasi buruk BUKAN false positive; (3) false alarm = event tanpa
    overlap sama sekali dengan GT (dilatasi margin); (4) FA/jam = false alarm / waktu di luar GT, dari himpunan waktu
    yang sama (pembilang & penyebut konsisten). Pada weak label GT = seluruh video Yawning, sehingga hanya video
    non-yawn yang menyumbang alarm maupun waktu negatif.
    """
    d = df.reset_index(drop=True)
    sm = smooth_yawn_prob(d, probs, cfg["smooth_window_s"])
    margin, gap = cfg["ignore_margin_s"], cfg.get("merge_gap_s", 1.0)
    tp = fp = fn = dup = 0; neg_s = 0.0; vid_rows = []
    for vid, g in d.groupby("video_uid", sort=False):
        g = g.sort_values("t_s"); t = g["t_s"].to_numpy()
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0 / cfg["sample_fps"]
        raw = _segments(t, sm[g.index] >= cfg["yawn_prob_threshold"], dt)
        pred = [s for s in _merge_close(raw, gap) if s[1] - s[0] >= cfg["min_event_s"]]
        gt = _segments(t, g["label"].to_numpy() == 2, dt)
        gt_d = [(s - margin, e + margin) for s, e in gt]
        in_gt = np.zeros(len(t), bool)
        for s, e in gt_d:
            in_gt |= (t >= s) & (t <= e)
        neg_s += float((~in_gt).sum()) * dt
        hit = set()
        for ps in pred:
            dur = ps[1] - ps[0]
            ov = [(j, _overlap(ps, gs), _iou(ps, gs)) for j, gs in enumerate(gt_d)]
            valid = [(j, i) for j, o, i in ov if o >= 0.5 * dur or i >= cfg["event_iou"]]
            if valid:
                j = max(valid, key=lambda x: x[1])[0]
                if j in hit: dup += 1
                else: hit.add(j)
            elif not any(o > 0 for _, o, _ in ov):
                fp += 1                                   # tanpa overlap dengan GT mana pun = false alarm
        tp += len(hit); fn += len(gt) - len(hit)
        vid_rows.append({"gt_yawn": len(gt) > 0, "pred_yawn": (len(hit) > 0) if gt else (len(pred) > 0)})
    P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
    v = pd.DataFrame(vid_rows)
    vtp = int((v.gt_yawn & v.pred_yawn).sum()); vfp = int((~v.gt_yawn & v.pred_yawn).sum()); vfn = int((v.gt_yawn & ~v.pred_yawn).sum())
    return {"event_precision": P, "event_recall": R, "event_f1": 2 * P * R / (P + R) if P + R else 0.0,
            "event_tp": tp, "event_fp": fp, "event_fn": fn, "event_dup": dup,
            "fa_per_hour": fp / (neg_s / 3600) if neg_s > 0 else np.nan, "neg_hours": neg_s / 3600,
            "video_f1": 2 * vtp / max(1, 2 * vtp + vfp + vfn)}
```
**Alasan (bug v2).** (a) Mode segment: setiap event dengan IoU<0.3 jadi FP, jadi satu menguap yang terpecah/terlalu panjang menghasilkan FP walau terjadi di video Yawning. (b) FA/jam: pembilang `fp` (semua video) vs penyebut waktu `label != 2` — himpunan berbeda; mode weak memakai pembilang lain (`fp_clean`). (c) Mode weak: overlap berapa pun = TP, jadi alarm sembarang di video Yawning menggelembungkan recall.
**Dampak validitas.** FA = event tanpa overlap dengan GT mana pun, dibagi waktu di luar GT dari video yang sama; duplikat tidak dihitung FP. Frame-level (Accuracy, Macro-F1) tidak berubah. `neg_hours` kini dikeluarkan: waktu negatif NITYMED di v2 hanya ±82 detik (0.023 jam), jadi FA/jam NITYMED tetap tidak stabil — baca bersama `neg_hours`.

## Perubahan 3 — Hapus QUICK_MODE
**Cell diedit:** 0 (markdown), 4, 35 (`04409e7f`), 42 (`93c72987`), 43 (markdown).

**Kode lama:**
```python
QUICK_MODE = False  # True = uji alur cepat; False = eksperimen penuh untuk skripsi
if QUICK_MODE:
    CONFIG.update({
        "seeds": [42], "max_videos_yawdd": 90, "max_videos_nitymed": 40,
        "max_frames_per_video": 60, "epochs": 6, "patience": 3,
        "samples_per_epoch": 4000, "n_bootstrap": 200,
    })
print(f"Device: {device} | ... | QUICK_MODE={QUICK_MODE}")
# cell 35
seeds=CONFIG["seeds"][:1] if QUICK_MODE else CONFIG["seeds"], group="ablation_imb")
# cell 42
print(f"LABEL_MODE = {LABEL_MODE} | QUICK_MODE = {QUICK_MODE} | seeds = {CONFIG['seeds']}")
```
**Kode baru:**
```python
# cell 4: variabel dan blok if QUICK_MODE dihapus; sebelum LABEL_NAMES ditambah guard:
assert CONFIG["epochs"] == 20 and CONFIG["seeds"] == [42, 1337, 2024] and CONFIG["max_frames_per_video"] is None, "CONFIG menyimpang dari konfigurasi final"
# cell 35
seeds=CONFIG["seeds"], group="ablation_imb")
# cell 42
print(f"LABEL_MODE = {LABEL_MODE} | seeds = {CONFIG['seeds']}")
```
CONFIG v2 sudah `epochs: 20`, `seeds: [42, 1337, 2024]`, `max_frames_per_video: None`, `max_videos_*: None`; tidak ada nilai lain yang diubah.
**Alasan.** Source v2 sudah `QUICK_MODE = False`, tetapi semua output tersimpan berasal dari QUICK_MODE=True (6 epoch, 1 seed, 90/40 video, 60 frame/video, 4000 sampel/epoch, 200 bootstrap), dan ablation imbalance masih bercabang pada `QUICK_MODE`.
**Dampak validitas.** Angka yang dilaporkan selalu dari eksperimen konvergen, 3 seed, seluruh durasi video; guard mencegah run parsial tak sengaja.

## Cara menjalankan
Buat `annotations/yawn_segments.csv` (`video,start_s,end_s`; template dibuat otomatis bila belum ada), lalu jalankan dari atas. Cakupan video Yawning harus penuh pada policy `strict`.

*Verifikasi:* validasi nbformat+ast lolos; loader, frame labeling, dan `event_metrics` diuji dengan data sintetis. Notebook belum dijalankan penuh (tanpa dataset/GPU di lingkungan ini).
