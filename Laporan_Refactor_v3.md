# Laporan Refactor `driver_yawning_detection_v2.ipynb` → `driver_yawning_detection_v3.ipynb`

Peran: Senior CV Researcher / Reviewer Q1 / PyTorch Engineer. Semua nomor cell mengikuti **indeks notebook v2 asli** (0–43); ID cell dicantumkan agar mudah dicari. Angka "bukti" diambil dari output yang tersimpan di v2 (run **QUICK_MODE=True, 1 seed, weak label**, 90 video YawDD + 40 video NITYMED) — bukan dari run penuh. Estimasi dampak adalah **hipotesis terarah, bukan hasil**; verifikasi dengan menjalankan v3.

**Batasan verifikasi:** dataset, GPU, dan `torch/timm` tidak tersedia di lingkungan kerja saya. Notebook v3 lolos validasi `nbformat` + `ast`; fungsi murni (loader anotasi, frame labeling, audit label, `event_metrics`, domain shift, keputusan balancing) diuji dengan data sintetis; `FusionLiteNet` hanya tervalidasi sintaks.

---

## 1. Weak labeling kelas Yawning (R1)

**Cell:** 10 (`b2032091`, `load_annotations`, `frame_label`) dan 11 (`576cc44b`, `extract_frames`, hash cache). Config: cell 4 (`8458f9bb`).

**Audit implementasi.** v2 sudah punya hook anotasi, tetapi: (a) format CSV `video_uid,start_s,end_s,label` — `video_uid` adalah slug internal (`yawdd__Female_1_FemaleNoGlasses_Yawning`) yang tidak mungkin diketik manual; format `video,start_s,end_s` Anda tidak terbaca; (b) video Yawning yang **tidak ada di CSV diam-diam kembali ke label video** (`return video_label`) → campuran label bersih + noise tanpa peringatan; (c) hash cache hanya memuat `len(ANNOTATIONS)` → mengubah detik segmen **tidak** meng-invalidasi crop/label lama (korupsi label diam-diam, mirip A7); (d) peringatan hanya `print` biasa; (e) tidak ada validasi nama video tak cocok/ambigu/segmen melebihi durasi.

**Dampak validitas.** Dengan weak label, Accuracy/Macro-F1/Recall Yawning mengukur kesesuaian dengan *label video*, bukan kemampuan mendeteksi menguap. Bukti: median `jawOpen` Yawning (0.007) hanya ≈3× Normal (0.002) dan **lebih kecil dari Talking (0.014)**; median `mar_inner` Yawning 0.064 < Talking 0.132.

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

**Kode baru (cell 10, siap pakai):**
```python
# ============================================================================
# [R1] STRONG LABELING — label frame dari TIMESTAMP anotasi segmen (bukan label video)
# Format CSV (kolom wajib):  video,start_s,end_s     (kolom opsional: label, mis. 2 = Yawning)
#   video1.mp4,10.5,13.8
#   video2.mp4,22.1,25.9
# `video` boleh berupa: nama file (video1.mp4), nama tanpa ekstensi, atau rel_path (Female/1-FemaleNoGlasses-Yawning.avi).
# Satu baris per kejadian menguap; video dengan 2 kali menguap -> 2 baris.
# ============================================================================
ANNOT_COLS = ["video", "start_s", "end_s"]
ALL_VIDEOS_INDEX = pd.concat([df_vid_yawdd, df_vid_nity], ignore_index=True)


def _video_keys(rel_path, video_uid):
    """Semua 'nama' yang sah untuk merujuk satu video di CSV (huruf kecil)."""
    rel = rel_path.replace("\\", "/").lower()
    base = os.path.basename(rel)
    return {rel, base, os.path.splitext(base)[0], str(video_uid).lower()}


def _merge_overlapping(segs, label_idx=2):
    out = []
    for s, e, l in sorted(segs):
        if out and out[-1][2] == l and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e), l)
        else:
            out.append((s, e, l))
    return out


def load_annotations(path, df_index=ALL_VIDEOS_INDEX):
    """
    Baca yawn_segments.csv -> (ANN, report).
      ANN    : {video_uid: [(start_s, end_s, label), ...]}
      report : dict kualitas anotasi (baris tak cocok, ambigu, tidak valid, cakupan video Yawning)
    """
    rep = {"path": path, "exists": os.path.exists(path), "n_rows": 0, "unmatched": [], "ambiguous": [],
           "invalid_rows": [], "n_videos_annotated": 0, "coverage": {}}
    if not rep["exists"]:
        return {}, rep
    a = pd.read_csv(path)
    a.columns = [c.strip().lower() for c in a.columns]
    if "video" not in a.columns and "video_uid" in a.columns:     # kompatibel dengan format lama v2
        a = a.rename(columns={"video_uid": "video"})
    miss = [c for c in ANNOT_COLS if c not in a.columns]
    if miss:
        raise ValueError(f"{path}: kolom wajib hilang {miss}. Format: video,start_s,end_s")
    a = a.dropna(subset=["video"]).copy()
    a["start_s"] = pd.to_numeric(a["start_s"], errors="coerce")
    a["end_s"] = pd.to_numeric(a["end_s"], errors="coerce")
    a = a.dropna(subset=["start_s", "end_s"])             # baris template yang belum diisi -> diabaikan
    rep["n_rows"] = len(a)

    lookup = {}
    for r in df_index.itertuples():
        for k in _video_keys(r.rel_path, r.video_uid):
            lookup.setdefault(k, set()).add(r.video_uid)
    dur = df_index.set_index("video_uid")["duration_s"].to_dict()

    ann = {}
    for r in a.itertuples():
        key = str(r.video).strip().replace("\\", "/").lower()
        cands = lookup.get(key) or lookup.get(os.path.basename(key)) or lookup.get(os.path.splitext(os.path.basename(key))[0])
        if not cands:
            rep["unmatched"].append(r.video); continue
        if len(cands) > 1:
            rep["ambiguous"].append(r.video); continue          # nama file kembar -> wajib pakai rel_path
        uid = next(iter(cands))
        s, e = float(r.start_s), float(r.end_s)
        d = dur.get(uid, np.nan)
        if not (0 <= s < e) or (np.isfinite(d) and e > d + 1.0):
            rep["invalid_rows"].append((r.video, s, e, d)); continue
        lbl = int(getattr(r, "label", 2)) if pd.notna(getattr(r, "label", np.nan)) else 2
        ann.setdefault(uid, []).append((s, e, lbl))
    ann = {k: _merge_overlapping(v) for k, v in ann.items()}
    rep["n_videos_annotated"] = len(ann)
    for ds, g in df_index[df_index.video_label == 2].groupby("dataset"):
        rep["coverage"][ds] = (int(g.video_uid.isin(ann).sum()), len(g))
    return ann, rep


def export_annotation_template(df_index, path):
    """Template: satu baris per video Yawning, isi start_s/end_s dengan pemutar video."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tpl = df_index[df_index["video_label"] == 2][["rel_path", "duration_s"]].copy()
    tpl.insert(0, "video", tpl["rel_path"].map(lambda p: p.replace("\\", "/")))
    tpl["start_s"], tpl["end_s"] = np.nan, np.nan
    tpl_path = path.replace(".csv", "_TEMPLATE.csv")
    tpl[["video", "start_s", "end_s", "duration_s"]].to_csv(tpl_path, index=False)
    return tpl_path


ANNOTATIONS, ANN_REPORT = load_annotations(CONFIG["annotation_csv"])
ANNOT_HASH = (hashlib.md5(open(CONFIG["annotation_csv"], "rb").read()).hexdigest()[:8]
              if ANN_REPORT["exists"] else "none")

if not ANN_REPORT["exists"]:
    LABEL_MODE = "weak"
    tpl = export_annotation_template(ALL_VIDEOS_INDEX, CONFIG["annotation_csv"])
    banner = ("PERINGATAN LABEL: file anotasi TIDAK DITEMUKAN -> " + CONFIG["annotation_csv"] + "\n"
              "  LABEL_MODE = 'weak': SEMUA frame video Yawning diberi label Yawning, termasuk frame mulut tertutup.\n"
              "  Konsekuensi: label noise masif; Accuracy/Macro-F1/Recall Yawning TIDAK valid secara ilmiah.\n"
              "  Isi template berikut (video,start_s,end_s) lalu simpan sebagai yawn_segments.csv:\n    " + tpl)
    warnings.warn(banner, stacklevel=2)
    display(HTML("<div style='border:2px solid #c62828;padding:8px;color:#b71c1c;font-weight:600'>"
                 + banner.replace("\n", "<br>").replace(" ", "&nbsp;") + "</div>"))
elif not ANNOTATIONS:
    LABEL_MODE = "weak"
    warnings.warn(f"File anotasi ada ({ANN_REPORT['n_rows']} baris terisi) tetapi TIDAK ADA baris yang cocok dengan video. "
                  f"Contoh tak cocok: {ANN_REPORT['unmatched'][:5]}. Kembali ke weak label!", stacklevel=2)
else:
    LABEL_MODE = "segment"
    print(f"LABEL_MODE = 'segment' | {ANN_REPORT['n_rows']} baris -> {ANN_REPORT['n_videos_annotated']} video | hash {ANNOT_HASH}")
    for ds, (k, n) in ANN_REPORT["coverage"].items():
        flag = "" if k == n else f"  <-- {n - k} video Yawning TANPA anotasi (policy='{CONFIG['label_policy']}')"
        print(f"  cakupan anotasi video Yawning [{ds}]: {k}/{n}{flag}")
    for key, msg in [("unmatched", "nama video tidak cocok"), ("ambiguous", "nama video ambigu (pakai rel_path)"),
                     ("invalid_rows", "baris tidak valid (start>=end / melebihi durasi)")]:
        if ANN_REPORT[key]:
            warnings.warn(f"{len(ANN_REPORT[key])} baris anotasi {msg}: {ANN_REPORT[key][:5]}", stacklevel=2)


def frame_label_from_timestamp(video_uid, video_label, t_s, annotations=None, cfg=CONFIG):
    """
    Label frame berdasarkan timestamp t_s (detik) = frame_idx / fps.
      return >= 0 : label valid
      return -1   : frame di sekitar batas segmen (ambigu) -> dibuang
      return -2   : video Yawning tanpa anotasi pada policy 'strict' -> dibuang (tidak ada label frame yang valid)
    """
    annotations = ANNOTATIONS if annotations is None else annotations
    segs = annotations.get(video_uid)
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
    return video_label          # Normal/Talking: label video valid; Yawning di mode weak: label video (TIDAK valid)
```

**Perubahan di cell 11 (ekstraksi):**
```python
# hash cache: konten CSV + policy ikut menentukan cache
CFG_HASH = hashlib.md5((json.dumps({k: CONFIG[k] for k in _hash_keys}, sort_keys=True)
                        + CROP_VERSION + LABEL_MODE + ANNOT_HASH + CONFIG["label_policy"] + str(CONFIG["ignore_margin_s"])
                        + str(CONFIG["outside_segment_label"])).encode()).hexdigest()[:8]
...
lbl = frame_label_from_timestamp(v.video_uid, v.video_label, t_s, ANNOTATIONS, cfg)
if lbl < 0:
    st["boundary_ignored" if lbl == -1 else "unannotated_yawn_dropped"] += 1
else:
    ...
```
Config baru (cell 4): `"label_policy": "strict"`.

**Alasan.** Timestamp `t_s = frame_idx / fps` dipetakan ke segmen; frame dalam `ignore_margin_s` dari batas dibuang (ambigu); di luar segmen = Normal; video Yawning tanpa anotasi dibuang pada policy `strict`. CSV hilang → banner merah + template `yawn_segments_TEMPLATE.csv` (format `video,start_s,end_s,duration_s`) dibuat otomatis.
Catatan: label "di luar segmen = Normal" mengasumsikan tidak ada bicara di video Yawning; bila ada, anotasi segmen Talking lewat kolom `label=1`.

**Estimasi dampak (hipotesis):** Accuracy frame — tidak bisa dibandingkan langsung (distribusi kelas berubah; Yawning menjadi minoritas); Macro-F1 YawDD-test: dari ≈0.59–0.62 (batas atas dibatasi noise) ke ≈0.70–0.85; Recall Yawning frame-level: dari ≈0.45–0.55 ke ≈0.60–0.85 pada frame menguap sungguhan, dengan precision lebih rendah; generalisasi YawDD→NITYMED: Macro-F1 (2 kelas) dari ≈0.43 ke ≈0.55–0.75 **hanya jika NITYMED juga dianotasi**; bila tidak, metrik NITYMED tetap weak.

---

## 2. Event metric dan False Alarm per jam (R2)

**Cell:** 30 (`fff9ecd2`, `event_metrics`); dipakai `evaluate()` (cell 30) dan `summarize()` (cell 32).

**Bug metodologis yang ditemukan di v2:**
1. **Mode segment:** FP dihitung untuk setiap event prediksi dengan IoU < 0.3 terhadap GT. Satu menguap yang dideteksi terpecah/terlalu panjang → event tambahan = **FP**, termasuk di video Yawning. Itu persis dugaan Anda.
2. **Pembilang ≠ penyebut:** `fa_per_hour = fp / (non_yawn_s/3600)`, dengan `non_yawn_s` = waktu frame berlabel ≠ 2 dari **semua** video, tetapi pembilang `fp` mencakup serpihan di video Yawning. Pada weak mode pembilang `fp_clean` hanya dari video non-yawn — dua definisi berbeda dalam satu fungsi.
3. **Mode weak:** `v > 0` (overlap berapa pun) dihitung TP, dan GT = seluruh video → alarm sembarang di video Yawning = TP → recall event inflasi; prediksi tambahan diam-diam diabaikan.
4. **Reliabilitas:** waktu negatif NITYMED = 409 frame ÷ 5 fps ≈ 82 detik (0.023 jam). FA/jam 281–329 pada tabel lama berarti hanya ≈6–7 alarm dari 7 video — angka tak stabil tanpa CI.

**Dampak validitas.** FA/jam dan Event-F1 tidak dapat dibandingkan antar model/mode; klaim "FA/jam rendah" tidak berdasar.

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

**Kode baru (final):**
```python
def _merge_close(segs, gap):
    """Gabungkan segmen prediksi yang terpisah <= gap detik (satu menguap = satu event, bukan beberapa serpihan)."""
    out = []
    for s, e in sorted(segs):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _poisson_rate_ci(k, hours, alpha=0.05):
    """CI eksak (Garwood) untuk laju kejadian Poisson k / hours."""
    if hours <= 0:
        return np.nan, np.nan
    lo = 0.0 if k == 0 else stats.chi2.ppf(alpha / 2, 2 * k) / 2
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * (k + 1)) / 2
    return lo / hours, hi / hours


def event_metrics(df, probs, cfg=CONFIG, label_mode=None):
    """
    Event-level berbasis waktu. Perbaikan metodologis [R2]:
      1. Prediksi berdekatan digabung (merge_gap_s) -> satu menguap tidak terpecah jadi banyak event.
      2. Satu GT hanya bisa menjadi 1 TP. Deteksi tambahan pada GT yang sama = 'duplikat' (dilaporkan, BUKAN false positive).
         Deteksi yang menyentuh GT tetapi lokalisasi buruk = 'mislocalized' (BUKAN false positive).
      3. FALSE ALARM = event prediksi dengan overlap NOL terhadap seluruh GT (GT dilatasi margin).
      4. FA/jam = (jumlah false alarm) / (waktu negatif), pembilang & penyebut dari himpunan video/waktu yang SAMA:
         waktu negatif = waktu di luar GT(+margin). Pada weak label GT = seluruh video Yawning -> hanya video non-yawn
         yang menyumbang waktu negatif maupun alarm.
      5. Dilaporkan juga durasi negatif (jam), CI Poisson eksak, dan flag reliabilitas (fa_reliable).
    """
    label_mode = label_mode or LABEL_MODE
    d = df.reset_index(drop=True)
    sm = smooth_yawn_prob(d, probs, cfg["smooth_window_s"])
    margin = cfg["ignore_margin_s"]
    tp = fn = fp = dup = misloc = fp_negvid = 0
    neg_s_all = neg_s_negvid = 0.0
    vid_rows = []
    for vid, g in d.groupby("video_uid", sort=False):
        g = g.sort_values("t_s"); t = g["t_s"].to_numpy()
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0 / cfg["sample_fps"]
        raw = _segments(t, sm[g.index] >= cfg["yawn_prob_threshold"], dt)
        pred = [s for s in _merge_close(raw, cfg["merge_gap_s"]) if s[1] - s[0] >= cfg["min_event_s"]]
        gt = _segments(t, g["label"].to_numpy() == 2, dt)
        gt_d = [(s - margin, e + margin) for s, e in gt]

        in_gt = np.zeros(len(t), bool)
        for s, e in gt_d:
            in_gt |= (t >= s) & (t <= e)
        neg_s = float((~in_gt).sum()) * dt
        neg_s_all += neg_s
        if not gt:
            neg_s_negvid += neg_s

        hit = set()
        for ps in pred:
            dur = ps[1] - ps[0]
            ov = [(j, _overlap(ps, gs), _iou(ps, gs)) for j, gs in enumerate(gt_d)]
            valid = [(j, o, i) for j, o, i in ov if o >= 0.5 * dur or i >= cfg["event_iou"]]
            if valid:
                j = max(valid, key=lambda x: x[2])[0]
                if j in hit:
                    dup += 1
                else:
                    hit.add(j)
            elif any(o > 0 for _, o, _ in ov):
                misloc += 1
            else:
                fp += 1
                if not gt:
                    fp_negvid += 1
        tp += len(hit); fn += len(gt) - len(hit)
        vid_rows.append({"video_uid": vid, "gt_yawn": len(gt) > 0,
                         "pred_yawn": (len(hit) > 0) if gt else (len(pred) > 0)})

    P = tp / (tp + fp) if tp + fp else 0.0; R = tp / (tp + fn) if tp + fn else 0.0
    v = pd.DataFrame(vid_rows)
    vtp = int((v.gt_yawn & v.pred_yawn).sum()); vfp = int((~v.gt_yawn & v.pred_yawn).sum()); vfn = int((v.gt_yawn & ~v.pred_yawn).sum())
    neg_h, neg_h_vid = neg_s_all / 3600, neg_s_negvid / 3600
    fa = fp / neg_h if neg_h > 0 else np.nan
    lo, hi = _poisson_rate_ci(fp, neg_h)
    n_negvid = int((~v.gt_yawn).sum())
    return {"event_precision": P, "event_recall": R, "event_f1": 2 * P * R / (P + R) if P + R else 0.0,
            "event_tp": tp, "event_fp": fp, "event_fn": fn, "event_dup": dup, "event_mislocalized": misloc,
            "fa_per_hour": fa, "fa_ci_lo": lo, "fa_ci_hi": hi, "neg_hours": neg_h,
            "fa_reliable": bool(neg_h >= cfg["min_neg_hours_warn"]),
            "fa_per_hour_nonyawn_videos": fp_negvid / neg_h_vid if neg_h_vid > 0 else np.nan,
            "video_fa_rate": vfp / n_negvid if n_negvid else np.nan,
            "video_f1": 2 * vtp / max(1, 2 * vtp + vfp + vfn)}
```
Config baru: `"merge_gap_s": 1.0, "min_neg_hours_warn": 0.1`. Di `frame_metrics` ditambahkan `recall_{kelas}`; `summarize()` menampilkan `Recall Yawning`, `FA/jam`, `waktu negatif (jam)`.

**Alasan.** Definisi tunggal: false alarm = event prediksi **tanpa overlap** dengan GT mana pun (dilatasi margin); duplikat dan mislokalisasi dilaporkan terpisah, bukan FP; pembilang dan penyebut dari himpunan waktu yang sama; CI Poisson eksak dan flag `fa_reliable`. `fa_per_hour_nonyawn_videos` = versi ketat (hanya video Normal/Talking).

**Estimasi dampak:** tidak mengubah Accuracy/Macro-F1 frame. FA/jam tidak lagi digelembungkan serpihan (turun pada mode segment); CI NITYMED akan **lebar** — itu informasi, bukan kegagalan. Recall Yawning event-level tidak lagi inflasi pada weak mode.

---

## 3. QUICK_MODE (R3)

**Cell:** 4 (`8458f9bb`, definisi + `if QUICK_MODE`), 35 (`04409e7f`, ablation imbalance), 42 (`93c72987`, print), 0 dan 43 (teks).

**Temuan penting:** sumber cell 4 di v2 sudah `QUICK_MODE = False`, **tetapi seluruh output tersimpan berasal dari QUICK_MODE=True** (`Device: cuda ... QUICK_MODE=True`, 6 epoch, early stopping patience 3, 90/40 video, 60 frame/video, 4000 sampel/epoch, `n_bootstrap=200`, 1 seed). Jadi semua tabel/figur di v2 non-final dan basi. Pembatasan yang melekat pada mode cepat: `seeds`, `max_videos_yawdd`, `max_videos_nitymed`, `max_frames_per_video`, `epochs`, `patience`, `samples_per_epoch`, `n_bootstrap`, serta `seeds[:1]` di ablation imbalance.

**Kode lama:**
```python
QUICK_MODE = False  # True = uji alur cepat; False = eksperimen penuh untuk skripsi
...
if QUICK_MODE:
    CONFIG.update({
        "seeds": [42], "max_videos_yawdd": 90, "max_videos_nitymed": 40,
        "max_frames_per_video": 60, "epochs": 6, "patience": 3,
        "samples_per_epoch": 4000, "n_bootstrap": 200,
    })
...
# cell ablation (Section 11B):
run_experiment(..., seeds=CONFIG["seeds"][:1] if QUICK_MODE else CONFIG["seeds"], group="ablation_imb")
```

**Kode baru:**
```python
# Cell konfigurasi (Section 1): QUICK_MODE dihapus total, diganti guard
CONFIG["epochs"] = 20; CONFIG["seeds"] = [42, 1337, 2024]
CONFIG["max_frames_per_video"] = None; CONFIG["max_videos_yawdd"] = None; CONFIG["max_videos_nitymed"] = None

FINAL_SPEC = {"epochs": 20, "seeds": [42, 1337, 2024], "max_frames_per_video": None,
              "max_videos_yawdd": None, "max_videos_nitymed": None}
for _k, _v in FINAL_SPEC.items():
    assert CONFIG[_k] == _v, f"CONFIG['{_k}']={CONFIG[_k]!r} menyimpang dari konfigurasi final {_v!r}"

# Cell ablation (Section 11B):
run_experiment(..., seeds=CONFIG["seeds"], group="ablation_imb")
```
Parameter lain yang diperiksa: `patience=5`, `samples_per_epoch=12000`, `n_bootstrap=1000` sudah final di CONFIG; `yawdd_view="mirror"` dan `nitymed_res_tag="720"` adalah keputusan desain (hindari subjek ganda), bukan batas mode cepat.

**Estimasi dampak:** training sebelumnya belum konvergen (val loss datar, train acc 0.8 vs val 0.6 pada epoch 6). 20 epoch + 3 seed: Macro-F1 +0.02–0.06 dan CI lebih sempit (lebih banyak video & 1000 bootstrap); NITYMED lebih stabil. Wajib dijalankan ulang dari awal (cache otomatis tidak terpakai karena hash berubah).

---

## 4. Strategi balancing (R4)

**Cell:** 4 (config), 16 (`d261b3f6`, laporan imbalance), 18 (`1711ecea`, split), 21 (`60850262`, sampler/loss), 35 (`04409e7f`, ablation).

**Distribusi (dari output v2, weak label, subset quick):** frame 34.5/32.4/33.1% (Normal/Talking/Yawning), IR frame 1.06, IR video 1.07; train split 1062/950/972 frame. NITYMED: Normal 17.4%, Yawning 82.6% (IR 4.74), tanpa Talking.
**Perbandingan ablation v2 (1 seed, YawDD-test Macro-F1):** CE 0.594, class_weight 0.607, sampler 0.611, focal 0.582, sampler+focal 0.590 — selisih ≤0.03 dengan CI bootstrap ±0.1 → tidak dapat dibedakan.

**Kesimpulan berbasis data.** Pada distribusi *weak* di atas, WeightedRandomSampler dan FocalLoss **tidak diperlukan** (IR≈1). Tetapi keseimbangan itu **artefak weak label**: setelah strong labeling, frame Yawning hanya bagian segmen menguap (perkiraan kasar 5–15% frame), jadi IR akan naik — keputusan harus dihitung ulang dari data baru, bukan diasumsikan. Selain itu `sampler+focal` bermasalah pada label noisy: Focal menaikkan bobot contoh sulit = contoh berlabel salah.

**Kode lama (cell 4 + 21):**
```python
"imbalance_strategy": "sampler+focal",   # default tetap
...
def build_criterion(strategy, train_labels, gamma):
    if strategy == "ce" or strategy == "sampler":
        return nn.CrossEntropyLoss()
    if strategy == "class_weight":
        return nn.CrossEntropyLoss(weight=torch.tensor(class_weights(train_labels), dtype=torch.float32, device=device))
    if strategy == "focal":
        return FocalLoss(gamma, alpha=class_weights(train_labels))
    if strategy == "sampler+focal":
        return FocalLoss(gamma, alpha=None)
    raise ValueError(strategy)
```

**Kode baru (sel baru setelah split, Section 5.1):**
```python
# ============================================================================
# [R4] AUDIT BALANCING — keputusan berbasis distribusi data TRAIN sebenarnya
# ============================================================================
def balance_audit(df_tr, name="YawDD-train"):
    frame_c = df_tr["label"].value_counts().reindex(range(NUM_CLASSES), fill_value=0)
    vid_c = df_tr.groupby("label")["video_uid"].nunique().reindex(range(NUM_CLASSES), fill_value=0)
    subj_c = df_tr.groupby("label")["subject_id"].nunique().reindex(range(NUM_CLASSES), fill_value=0)
    fpv = df_tr.groupby(["label", "video_uid"]).size().groupby("label").median().reindex(range(NUM_CLASSES))
    nz = frame_c[frame_c > 0]
    ir = float(nz.max() / nz.min()) if len(nz) > 1 else np.nan
    tab = pd.DataFrame({"Frame": frame_c, "Frame %": (100 * frame_c / frame_c.sum()).round(1),
                        "Video": vid_c, "Subjek": subj_c, "Frame/video (median)": fpv}).rename(index=LABEL_NAMES)
    print(f"=== Distribusi {name} (LABEL_MODE={LABEL_MODE}) ===")
    display(tab)
    print(f"Imbalance ratio (frame) = {ir:.2f} | kelas terkecil = {100 * nz.min() / nz.sum():.1f}% dari frame")
    return tab, ir


def resolve_imbalance_strategy(ir, noisy_labels):
    """
    Aturan keputusan (heuristik eksplisit, diverifikasi oleh ablation Section 11B):
      IR < 1.5          -> 'ce'            : data sudah seimbang; sampler & focal tidak diperlukan
      1.5 <= IR < 4     -> 'class_weight'  : koreksi ringan di loss, tanpa duplikasi frame
      IR >= 4           -> 'sampler'       : balanced kelas x video (minoritas sangat jarang)
      Focal Loss        -> tidak dipakai bila label noisy: (1-p_t)^gamma menaikkan bobot contoh 'sulit',
                           yang pada weak label justru contoh berlabel salah -> memperkuat label noise.
    """
    if not np.isfinite(ir) or ir < 1.5:
        s, why = "ce", f"IR={ir:.2f} < 1.5: kelas sudah seimbang"
    elif ir < 4:
        s, why = "class_weight", f"1.5 <= IR={ir:.2f} < 4: imbalance sedang"
    else:
        s, why = "sampler", f"IR={ir:.2f} >= 4: imbalance berat"
    if noisy_labels:
        why += " | label noisy -> Focal Loss dinonaktifkan"
    return s, why


BAL_TAB, BAL_IR = balance_audit(df_train)
BAL_STRATEGY, BAL_WHY = resolve_imbalance_strategy(BAL_IR, LABEL_NOISE_FLAG)
if CONFIG["imbalance_strategy"] == "auto":
    CONFIG["imbalance_strategy"] = BAL_STRATEGY
print(f"Strategi imbalance terpilih (data-driven): '{CONFIG['imbalance_strategy']}'  <- {BAL_WHY}")
print("  WeightedRandomSampler diperlukan? ", "YA" if CONFIG["imbalance_strategy"] == "sampler" else "TIDAK (IR rendah/sedang)")
print("  FocalLoss diperlukan?             ", "TIDAK (tidak dianjurkan pada label noisy / IR < 4)" if (LABEL_NOISE_FLAG or BAL_IR < 4) else "OPSIONAL: bandingkan di ablation")
```
```python
# Config: "imbalance_strategy": "auto"
```
**Keputusan ablation (sel baru setelah cell 35, Section 11B.3):**
```python
# ============================================================================
# [R4] Keputusan balancing berbasis DATA: bandingkan semua strategi terhadap CE biasa.
# Seleksi memakai val Macro-F1 (YawDD-val) — BUKAN NITYMED dan bukan test in-domain.
# Strategi non-CE dipertahankan hanya jika: (i) selisih val-F1 vs CE >= 0.01 DAN (ii) >= 2 dari 3 seed lebih baik.
# ============================================================================
def balancing_decision(min_gain=0.01):
    r = pd.DataFrame(RESULTS)
    r = r[(r.group == "ablation_imb") & (r.split == "YawDD-test")].copy()
    if r.empty:
        print("Belum ada hasil ablation_imb."); return None
    r["strategy_name"] = r["run"].str.extract(r"\[(.+)\]")[0]
    piv = r.pivot_table(index="seed", columns="strategy_name", values="val_f1")
    if "ce" not in piv:
        print("Baseline CE tidak ada."); return None
    allr = pd.DataFrame(RESULTS)
    allr = allr[allr.group == "ablation_imb"].copy()
    allr["strategy_name"] = allr["run"].str.extract(r"\[(.+)\]")[0]
    ny = allr[allr.split == "NITYMED"].groupby("strategy_name")["macro_f1"].mean()
    rows = []
    for s in piv.columns:
        diff = piv[s] - piv["ce"]
        te = r[r.strategy_name == s]
        rows.append({"strategi": s, "val F1 (mean)": piv[s].mean(), "val F1 (std)": piv[s].std(),
                     "Δ vs CE (mean)": diff.mean(), "seed lebih baik": f"{int((diff > 0).sum())}/{len(diff)}",
                     "test macro-F1": te.macro_f1.mean(), "test Recall Yawning": te["recall_Yawning"].mean(),
                     "NITYMED macro-F1 (deskriptif)": ny.get(s, np.nan),
                     "dipertahankan": s == "ce" or (diff.mean() >= min_gain and (diff > 0).sum() * 3 >= 2 * len(diff))})
    out = pd.DataFrame(rows).round(3)
    display(out)
    keep = out[out["dipertahankan"] & (out["strategi"] != "ce")]
    if keep.empty:
        print("KESIMPULAN: tidak ada strategi balancing yang lebih baik dari CE secara konsisten -> gunakan CE "
              "(WeightedRandomSampler dan FocalLoss TIDAK diperlukan).")
    else:
        best = keep.sort_values("Δ vs CE (mean)").iloc[-1]["strategi"]
        print(f"KESIMPULAN: '{best}' mengungguli CE pada val-F1 secara konsisten -> pertahankan; strategi lain dibuang.")
    return out


BAL_DECISION = balancing_decision()
```
**Alasan.** IR<1.5 → CE; 1.5–4 → class_weight; ≥4 → sampler; Focal hanya bila label bersih & IR≥4. Seleksi memakai **val-F1 YawDD** (kriteria: ≥+0.01 dan ≥2/3 seed), bukan NITYMED. `val_f1` kini disimpan di `RESULTS`.

**Estimasi dampak:** Accuracy/Macro-F1: ±0.02 (dalam noise); Recall Yawning meningkat 0.03–0.10 bila strong label membuat IR≥4 dan `sampler` terpilih; dampak ke NITYMED kecil/tak pasti.

---

## 5. Kualitas label (R5)

**Cell:** sel baru setelah cell 11 (Section 2.2); `describe_features` di cell 23 (`2ec21950`) sudah ada tetapi tidak memberi peringatan dan memakai `df_train_full` setelah split.

**Bukti dari v2 (weak):**

| Fitur | Normal (median) | Talking | Yawning |
|---|---|---|---|
| jawOpen | 0.002 | 0.014 | **0.007** |
| mar_inner | 0.009 | 0.132 | **0.064** |
| mar_outer | 0.346 | 0.440 | **0.420** |

Median Yawning < Talking di ketiga fitur → **indikasi label noise**. (Mean Yawning tinggi 0.138/0.230 karena minoritas frame benar-benar menguap.)

**Kode baru:**
```python
# ============================================================================
# [R5] AUDIT KUALITAS LABEL — jawOpen / mar_inner / mar_outer per kelas
# Hanya DIAGNOSTIK. Tidak dipakai untuk membuat/memperbaiki label (menghindari circular labeling).
# ============================================================================
LABEL_AUDIT_FEATURES = ["jawOpen", "mar_inner", "mar_outer"]


def label_quality_audit(df, name, feats=LABEL_AUDIT_FEATURES):
    present = sorted(df["label"].unique())
    agg = df.groupby("label")[feats].agg(["mean", "median", "std"])
    tab = agg.T.rename(columns=LABEL_NAMES)
    print(f"=== Audit kualitas label — {name} (LABEL_MODE={LABEL_MODE}) ===")
    display(tab.round(4))

    flags = []
    med = df.groupby("label")[feats].median()
    for f in feats:
        for other in (1, 0):                                  # Talking, Normal
            if 2 in med.index and other in med.index and med.loc[2, f] < med.loc[other, f]:
                flags.append(f"median {f}: Yawning ({med.loc[2, f]:.4f}) < {LABEL_NAMES[other]} ({med.loc[other, f]:.4f})")
    # proxy kebisingan: % frame berlabel Yawning dengan jawOpen <= P95 jawOpen frame Normal (mulut praktis tertutup)
    noise_frac = np.nan
    if 2 in present and 0 in present:
        thr = float(np.percentile(df.loc[df.label == 0, "jawOpen"], 95))
        y = df[df.label == 2]
        noise_frac = float((y["jawOpen"] <= thr).mean())
        per_vid = y.groupby("video_uid")["jawOpen"].apply(lambda s: float((s <= thr).mean()))
        print(f"Proxy label-noise: {100 * noise_frac:.1f}% frame berlabel Yawning punya jawOpen <= P95(Normal)={thr:.3f} "
              f"(median per video {100 * per_vid.median():.0f}%, max {100 * per_vid.max():.0f}%)")
    if flags or (np.isfinite(noise_frac) and noise_frac > 0.5):
        msg = (f"[{name}] INDIKASI LABEL NOISE: " + ("; ".join(flags) if flags else "median fitur Yawning tidak lebih rendah") +
               (f"; {100 * noise_frac:.0f}% frame Yawning tampak mulut tertutup" if np.isfinite(noise_frac) else ""))
        warnings.warn(msg, stacklevel=2)
        display(HTML("<div style='border:2px solid #ef6c00;padding:8px;color:#e65100'>⚠ " + msg + "</div>"))
    else:
        print(f"[{name}] OK: median Yawning >= Talking & Normal pada semua fitur audit.")
    return {"table": tab, "flags": flags, "noise_frac": noise_frac}


LABEL_AUDIT_YAWDD = label_quality_audit(df_yawdd, "YawDD")
LABEL_AUDIT_NITY = label_quality_audit(df_nity, "NITYMED")
LABEL_NOISE_FLAG = bool(LABEL_AUDIT_YAWDD["flags"]) or LABEL_MODE == "weak"
```
**Alasan.** Audit hanya diagnostik; tidak dipakai melabeli ulang (menghindari circular labeling). Proxy noise: % frame Yawning dengan `jawOpen ≤ P95(Normal)`. Hasil menentukan `LABEL_NOISE_FLAG` yang mematikan Focal (Section 4). Setelah strong labeling, warning seharusnya hilang — itu uji penerimaan anotasi Anda.

**Estimasi dampak:** tidak mengubah skor langsung; menjadi gerbang validitas. Target pasca strong label: median Yawning > Talking > Normal pada `jawOpen`/`mar_inner`.

---

## 6. Domain shift YawDD → NITYMED (R6)

**Cell:** 7 (`447423f0`, daftar fitur), 24 (`59526392`).

**Audit:** v2 membandingkan 7 fitur tetapi **tanpa `mouth_box_ratio`**, tanpa Cliff δ level-video, tanpa label otomatis stabil/shift, dan Yawning tetap weak di kedua domain.
**Hasil v2 (Cliff δ NITYMED vs YawDD, Normal / Yawning):** mar_inner 0.041/−0.004; mar_outer 0.043/−0.009 → **stabil**. jawOpen 0.395/0.126; mouthClose 0.437/0.160; mouthStretchLeft −0.609/−0.215; mouthStretchRight −0.365/−0.359 → **shift sedang–besar** (kecuali kelas Yawning weak). `mouth_box_ratio` belum pernah diukur — dihitung oleh sel baru.

**Kode baru (cell 24 diganti) dan fitur di cell 7:**
```python
ANALYSIS_FEATURES = [..., "mouth_box_ratio", ...]   # ditambahkan
DOMAIN_FEATURES = ["mar_inner", "mar_outer", "mouth_box_ratio", "jawOpen", "mouthClose", "mouthStretchLeft", "mouthStretchRight"]
FUSION_LITE_FEATURES = list(CONFIG["fusion_lite_features"])
```
```python
# ============================================================================
# [R6] DOMAIN SHIFT YawDD (siang) -> NITYMED (malam): KS + Cliff's delta, frame-level & video-level
# Ambang Cliff (Romano et al., 2006): |d| < 0.147 diabaikan | < 0.33 kecil | < 0.474 sedang | >= 0.474 besar
# ============================================================================
def cliffs_delta(a, b):
    """delta = P(b > a) - P(b < a), via statistik U Mann-Whitney."""
    U = stats.mannwhitneyu(b, a, alternative="two-sided")[0]
    return 2 * U / (len(a) * len(b)) - 1


def delta_label(d):
    d = abs(d)
    return "diabaikan" if d < 0.147 else "kecil" if d < 0.33 else "sedang" if d < 0.474 else "besar"


def domain_shift_features(df_a, df_b, feats, name="fig_geom_domain_shift"):
    rows = []
    shared = sorted(set(df_a.label) & set(df_b.label))
    va = df_a.groupby(["video_uid", "label"], as_index=False)[feats].median()
    vb = df_b.groupby(["video_uid", "label"], as_index=False)[feats].median()
    for f in feats:
        for c in shared:
            a = df_a.loc[df_a.label == c, f].dropna().to_numpy(); b = df_b.loc[df_b.label == c, f].dropna().to_numpy()
            ks, p = stats.ks_2samp(a, b)
            av, bv = va.loc[va.label == c, f].to_numpy(), vb.loc[vb.label == c, f].to_numpy()
            rows.append({"Fitur": f, "Kelas": LABEL_NAMES[c], "median YawDD": np.median(a), "median NITYMED": np.median(b),
                         "KS": ks, "KS p": p, "Cliff δ frame": cliffs_delta(a, b),
                         "Cliff δ video": cliffs_delta(av, bv) if min(len(av), len(bv)) >= 3 else np.nan,
                         "n vid (YawDD/NITY)": f"{len(av)}/{len(bv)}"})
    out = pd.DataFrame(rows)
    out["Efek"] = out["Cliff δ frame"].map(delta_label)
    out = out.round(3)

    fig, axes = plt.subplots(1, len(feats), figsize=(3.0 * len(feats), 3.4))
    for j, f in enumerate(feats):
        data, pos, cols = [], [], []
        for i, c in enumerate(shared):
            data += [df_a.loc[df_a.label == c, f].dropna(), df_b.loc[df_b.label == c, f].dropna()]
            pos += [3 * i + 1, 3 * i + 1.9]; cols += ["#90caf9", "#283593"]
        bp = axes[j].boxplot(data, positions=pos, patch_artist=True, showfliers=False, widths=0.75)
        for p_, col in zip(bp["boxes"], cols): p_.set_facecolor(col)
        axes[j].set_xticks([3 * i + 1.45 for i in range(len(shared))])
        axes[j].set_xticklabels([LABEL_NAMES[c] for c in shared], fontsize=8); axes[j].set_title(f, fontsize=9)
    axes[0].legend([mpatches.Patch(color="#90caf9"), mpatches.Patch(color="#283593")], ["YawDD (siang)", "NITYMED (malam)"], fontsize=7)
    fig.suptitle("Domain shift fitur geometris per kelas", y=1.03); fig.tight_layout(); savefig(fig, name); plt.show()
    return out


def summarize_shift(tab):
    """Per fitur: |delta| terbesar atas kelas yang dimiliki bersama -> stabil / waspada / shifted."""
    g = tab.groupby("Fitur", sort=False).agg(max_abs_delta_frame=("Cliff δ frame", lambda s: s.abs().max()),
                                              max_abs_delta_video=("Cliff δ video", lambda s: s.abs().max()))
    g["status"] = np.where(g.max_abs_delta_frame < 0.147, "STABIL",
                  np.where(g.max_abs_delta_frame < 0.33, "waspada", "SHIFTED"))
    return g.round(3)


shift_tab = domain_shift_features(df_yawdd, df_nity, DOMAIN_FEATURES)
display(shift_tab)
shift_summary = summarize_shift(shift_tab)
display(shift_summary)
STABLE_FEATURES = shift_summary.index[shift_summary.status == "STABIL"].tolist()
SHIFTED_FEATURES = shift_summary.index[shift_summary.status == "SHIFTED"].tolist()
print("Fitur STABIL  :", STABLE_FEATURES)
print("Fitur SHIFTED :", SHIFTED_FEATURES)

# Validasi daftar Fusion-Lite (ditetapkan a priori: rasio tak berdimensi -> invarian skala/resolusi)
_bad = [f for f in FUSION_LITE_FEATURES if f in SHIFTED_FEATURES]
if _bad:
    warnings.warn(f"Fusion-Lite memuat fitur yang bergeser antar domain: {_bad}. Pertimbangkan membuangnya.", stacklevel=2)
else:
    print(f"Validasi Fusion-Lite {FUSION_LITE_FEATURES}: tidak ada yang berstatus SHIFTED.")
print("Catatan metodologis: tabel ini memakai NITYMED hanya sebagai DIAGNOSIS. Daftar Fusion-Lite ditetapkan a priori; "
      "jika Anda mengubahnya berdasarkan tabel ini, laporkan sebagai analisis post-hoc (selection on target domain).")
if LABEL_MODE == "weak":
    print("PERINGATAN: kelas Yawning pada tabel ini memakai weak label -> pembanding kelas Yawning terkontaminasi frame Normal.")
```
**Alasan.** Ambang Cliff (Romano 2006): <0.147 diabaikan, <0.33 kecil, ≥0.33 sedang+. Status per fitur = |δ| terbesar atas kelas bersama. Catatan metodologis: memilih fitur berdasarkan NITYMED = seleksi pada domain target; karena itu daftar Fusion-Lite ditetapkan *a priori* (rasio tak berdimensi) dan tabel ini dipakai sebagai validasi/diagnosis; jika Anda mengubah daftar fitur dari tabel ini, laporkan sebagai post-hoc.

**Estimasi dampak:** tidak mengubah skor; mengubah klaim: fitur blendshape tidak boleh dianggap "invarian" lintas domain.

---

## 7. Fusion Model → Fusion-Lite (R7)

**Cell:** 26 (`ab54821f`, model), 35 (`04409e7f`, ablation).

**Audit.** Hasil v2 (NITYMED, 1 seed): Fusion − Image-only ΔF1 = **−0.054, CI [−0.075, −0.027] (signifikan)**; YawDD-test +0.012 (n.s.). Penyebab teknis: `FusionNet` memakai **13 fitur** (10 blendshape yang bergeser, Cliff δ hingga −0.61) lewat encoder 64→32 + BatchNorm, dengan head 1280+32→128 — model bisa bersandar pada fitur yang berubah makna di domain malam. v2 sebenarnya sudah punya `fusion_inv` (3 fitur), tetapi memakai encoder & head penuh yang sama dan hasilnya belum dijalankan.

**Kode lama:**
```python
# Fitur geometri yang stabil lintas domain siang->malam (|Cliff d| <= 0.043, Cell 24); blendshape bergeser di malam hari
INVARIANT_GEOM = ["mar_inner", "mar_outer", "mouth_box_ratio"]
class FusionNet(nn.Module): ...   # geom_enc: Linear(n,64)+BN+ReLU+Linear(64,32)+ReLU ; head: Linear(feat+32,128)+...
...
    if kind == "fusion_inv":
        return FusionNet(timm_id, pretrained, geom_features=INVARIANT_GEOM)
```
**Kode baru:**
```python


class FusionLiteNet(nn.Module):
    """
    [R7] Fusion-Lite: image + HANYA fitur rasio geometri domain-invarian (mar_inner, mar_outer, mouth_box_ratio).
      crop -> backbone -> Dropout -> Linear(feat_dim, 128) -> ReLU ----\
      3 fitur (standardized) -> Linear(3, 16) -> ReLU -> modality dropout --> concat -> Dropout -> Linear(144, 3)
    Cabang geometri sengaja kecil (3->16) dan di-'drop' acak saat latih agar model tidak bergantung pada geometri.
    """
    def __init__(self, timm_id, pretrained=True, geom_features=None, img_proj=128, geom_dim=16, dropout=0.3, geom_drop=0.2):
        super().__init__()
        idx = [GEOM_FEATURE_NAMES.index(n) for n in (geom_features or FUSION_LITE_FEATURES)]
        self.register_buffer("geom_idx", torch.tensor(idx, dtype=torch.long), persistent=False)
        self.geom_drop = geom_drop
        self.backbone = timm.create_model(timm_id, pretrained=pretrained, num_classes=0)
        self.feat_dim = _feat_dim(self.backbone, CONFIG["input_size"])
        self.img_proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.feat_dim, img_proj), nn.ReLU(inplace=True))
        self.geom_enc = nn.Sequential(nn.Linear(len(idx), geom_dim), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(img_proj + geom_dim, NUM_CLASSES))

    def forward(self, img, geom):
        f_img = self.img_proj(self.backbone(img))
        f_geo = self.geom_enc(geom[:, self.geom_idx])
        if self.training and self.geom_drop > 0:       # modality dropout
            keep = (torch.rand(f_geo.size(0), 1, device=f_geo.device) >= self.geom_drop).to(f_geo.dtype)
            f_geo = f_geo * keep
        return self.head(torch.cat([f_img, f_geo], dim=1))

def build_model(...):
    ...
    if kind in ("fusion_lite", "fusion_inv"):
        return FusionLiteNet(timm_id, pretrained, geom_features=FUSION_LITE_FEATURES)
```
Ablation (cell 35): `ABL_FUS_LITE = f"{MAIN_BACKBONE} + Fusion-Lite ({len(FUSION_LITE_FEATURES)} fitur rasio)"` menggantikan `ABL_FUS_INV`; paired bootstrap vs Image-only tetap dijalankan.

**Alasan.** 3 fitur rasio (tak berdimensi, stabil pada δ ≤ 0.043), cabang geometri kecil (3→16), proyeksi gambar 128-d, **modality dropout** 0.2 agar tidak bergantung pada geometri, tanpa BatchNorm pada 3 fitur yang sudah distandardisasi. Fusion hanya diklaim lebih baik bila CI paired bootstrap tidak memuat 0.

**Estimasi dampak:** ΔF1 NITYMED vs Image-only dari −0.05 menjadi ≈ −0.01…+0.02 (kemungkinan tidak signifikan); YawDD-test ≈ 0…+0.02; Recall Yawning +0…0.03. Jangan berharap Fusion-Lite jelas unggul; target realistis: **tidak lagi merugikan**.

---

## Perubahan kecil lain
* `torch.cuda.amp.GradScaler()` → `torch.amp.GradScaler("cuda")` (API lama deprecated; dicek di dokumentasi PyTorch via Context7).
* `run_id` checkpoint kini memuat `CFG_HASH` agar checkpoint antar konfigurasi/label tidak tertukar.
* Semua output cell lama dihapus (basi, berasal dari QUICK_MODE) — jalankan ulang dari atas.
* Cell 42 (simpan): mencetak peringatan bila `LABEL_MODE == "weak"`; ekspor Excel menambah `domain_shift_summary`, `label_audit_yawdd`, `balance_train`.

## Urutan menjalankan v3
1. Siapkan `annotations/yawn_segments.csv` (`video,start_s,end_s`) — template otomatis dibuat bila belum ada. Minimal semua video Yawning YawDD (cakupan harus 100% pada policy `strict`), dan NITYMED bila ingin metrik NITYMED valid.
2. Jalankan dari atas. Periksa: banner label, tabel Section 2.2 (tanpa warning), strategi balancing terpilih, status domain shift.
3. Klaim Fusion-Lite hanya jika paired-bootstrap signifikan.
