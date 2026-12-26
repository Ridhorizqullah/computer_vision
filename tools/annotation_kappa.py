"""
Hitung Cohen's Kappa per-frame (5 fps) antara dua anotator (A & B)
pada 20-30% video berlabel ganda, lalu ekspor yawn_segments.csv final.

Penggunaan:
  python tools/annotation_kappa.py --a annotator_A.csv --b annotator_B.csv --out yawn_segments.csv
"""
import argparse
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def _load_segments(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    required = {"video", "start_s", "end_s"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: kolom wajib hilang: {sorted(missing)}")
    df = df.dropna(subset=["video", "start_s", "end_s"]).copy()
    df["video_key"] = df["video"].astype(str).str.strip().str.replace("\\", "/", regex=False).str.lower()
    df["start_s"] = df["start_s"].astype(float)
    df["end_s"] = df["end_s"].astype(float)
    df["label"] = df["label"].fillna(2).astype(int) if "label" in df.columns else 2
    return df


def _frame_labels_for_video(segs: List[Tuple[float, float, int]], max_t: float, fps: float = 5.0) -> np.ndarray:
    n = max(1, int(np.ceil(max_t * fps)) + 1)
    labels = np.zeros(n, dtype=int)  # default 0 = Normal outside annotated segments
    ts = np.arange(n, dtype=float) / fps
    for s, e, lbl in segs:
        labels[(ts >= s) & (ts <= e)] = lbl
    return labels


def compute_kappa_and_merge(df_a: pd.DataFrame, df_b: pd.DataFrame, fps: float = 5.0) -> Tuple[float, np.ndarray, pd.DataFrame]:
    vids_a = set(df_a["video_key"])
    vids_b = set(df_b["video_key"])
    shared = sorted(vids_a & vids_b)
    if not shared:
        raise ValueError("Tidak ada video yang sama antara annotator A dan B.")

    y_a_all, y_b_all = [], []
    for vk in shared:
        sa = [(r.start_s, r.end_s, r.label) for r in df_a[df_a.video_key == vk].itertuples()]
        sb = [(r.start_s, r.end_s, r.label) for r in df_b[df_b.video_key == vk].itertuples()]
        max_t = max([e for _, e, _ in sa + sb] + [1.0])
        y_a_all.append(_frame_labels_for_video(sa, max_t, fps=fps))
        y_b_all.append(_frame_labels_for_video(sb, max_t, fps=fps))

    ya = np.concatenate(y_a_all)
    yb = np.concatenate(y_b_all)
    kappa = float(cohen_kappa_score(ya, yb))
    cm = confusion_matrix(ya, yb, labels=[0, 1, 2])

    # Gabungkan: video unik dari A & B + video bersama (pakai annotator A sebagai acuan utama atau irisan/union)
    merged_rows: List[Dict] = []
    for r in df_a.itertuples():
        merged_rows.append({"video": r.video, "start_s": r.start_s, "end_s": r.end_s, "label": r.label})
    for r in df_b[~df_b.video_key.isin(vids_a)].itertuples():
        merged_rows.append({"video": r.video, "start_s": r.start_s, "end_s": r.end_s, "label": r.label})

    merged = pd.DataFrame(merged_rows).sort_values(["video", "start_s"]).reset_index(drop=True)
    return kappa, cm, merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Hitung Cohen's Kappa 2 anotator & gabung yawn_segments.csv")
    parser.add_argument("--a", required=True, help="CSV anotator A (video,start_s,end_s,label)")
    parser.add_argument("--b", required=True, help="CSV anotator B (video,start_s,end_s,label)")
    parser.add_argument("--out", default="yawn_segments.csv", help="Output gabungan CSV")
    parser.add_argument("--fps", type=float, default=5.0, help="Sampling rate evaluasi frame (default: 5.0)")
    args = parser.parse_args()

    df_a = _load_segments(args.a)
    df_b = _load_segments(args.b)
    kappa, cm, merged = compute_kappa_and_merge(df_a, df_b, fps=args.fps)

    n_shared = len(set(df_a["video_key"]) & set(df_b["video_key"]))
    n_total = len(set(df_a["video_key"]) | set(df_b["video_key"]))
    print(f"Video berlabel ganda: {n_shared}/{n_total} ({100.0 * n_shared / max(1, n_total):.1f}%)")
    print(f"Cohen's Kappa (per-frame {args.fps} fps): {kappa:.4f}")
    print("Confusion Matrix [0=Normal, 1=Talking, 2=Yawning]:\n", cm)

    merged.to_csv(args.out, index=False)
    print(f"Tersimpan ke {args.out} ({len(merged)} baris)")


if __name__ == "__main__":
    main()
