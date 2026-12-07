import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, QuantileTransformer
from sklearn.cluster import KMeans
from hmmlearn.hmm import GaussianHMM

INPUT_PATH = "hakhathon_data.csv"
OUTPUT_PATH = "submission.csv"

RESAMPLE = "5s"
MAX_INTERP = 20
N_CLUSTERS = 9

NUM_COLS = ["Depth", "HL", "TravelingBlockPosition", "ManifoldPressure",
            "ROP", "InletFlow", "Load", "BitPosition", "WedgePosition", "Turn_rotor"]

DIFF_COLS = ["Depth", "BitPosition", "TravelingBlockPosition", "Load",
             "ManifoldPressure", "ROP", "InletFlow", "Turn_rotor", "HL"]

ROLL_COLS = ["ROP", "InletFlow", "ManifoldPressure", "Load", "Turn_rotor",
             "HL", "BitPosition", "TravelingBlockPosition", "Depth"]

ROLL_MINMAX_COLS = ["ROP", "ManifoldPressure"]

WINS_COLS = ["HL", "TravelingBlockPosition", "ManifoldPressure", "ROP",
             "InletFlow", "Load", "WedgePosition", "Turn_rotor"]

FLAGS = ["rotor_on", "flow_on", "bit_on_bottom", "wedge_open", "rop_high", "pressure_high"]

HMM_COLS = ["raw_ROP", "raw_InletFlow", "raw_ManifoldPressure", "raw_Load",
            "raw_Turn_rotor", "raw_BitPosition", "raw_Depth", "raw_HL",
            "raw_TravelingBlockPosition", "raw_WedgePosition"]

KEY_COLS = ["raw_ROP", "raw_InletFlow", "raw_ManifoldPressure",
            "raw_BitPosition", "raw_Turn_rotor", "raw_Load",
            "raw_TravelingBlockPosition"]

HIGH_RES_START = pd.Timestamp("2026-05-11 08:11:24")
HIGH_RES_END = pd.Timestamp("2026-05-11 12:00:00")

REFINE_K = 30
REFINE_W = 15
REFINE_MAX_SHIFT = 20
REFINE_MIN_SEG = 30
REFINE_MIN_GAIN = 0.05

MERGE_MIN_SEG = 30


def load_data(path):
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df["Time"] = pd.to_datetime(df["Time"], format="%d.%m.%Y %H:%M:%S", errors="raise")
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="raise")
    return df.sort_values("Time").reset_index(drop=True)


def preprocess_and_features(df):
    dt_sec = df["Time"].diff().dt.total_seconds()
    df["gap_id"] = (dt_sec > 60).cumsum().fillna(0).astype(int)

    parts = []
    for gid, g in df.groupby("gap_id", sort=True):
        gr = g.set_index("Time")[NUM_COLS].resample(RESAMPLE).mean()
        gr["gap_id"] = gid
        parts.append(gr)
    df5 = pd.concat(parts).reset_index()
    df5 = df5[["Time", "gap_id"] + NUM_COLS]

    for c in NUM_COLS:
        df5[c] = df5.groupby("gap_id")[c].transform(
            lambda x: x.interpolate(method="linear", limit=MAX_INTERP, limit_direction="both"))

    for c in WINS_COLS:
        lo, hi = df5[c].quantile(0.001), df5[c].quantile(0.999)
        df5[c] = df5[c].clip(lo, hi)

    feat = df5.copy()

    for c in NUM_COLS:
        feat[f"raw_{c}"] = feat[c]

    for c in DIFF_COLS:
        gg = feat.groupby("gap_id")[c]
        feat[f"d1_{c}"] = gg.diff(1)
        feat[f"d12_{c}"] = gg.diff(12)
        feat[f"d60_{c}"] = gg.diff(60)

    for c in ROLL_COLS:
        for w, tag in [(12, "1m"), (60, "5m")]:
            gg = feat.groupby("gap_id")[c]
            feat[f"rmean_{tag}_{c}"] = gg.transform(
                lambda x: x.rolling(w, min_periods=max(2, w // 2)).mean())
            feat[f"rstd_{tag}_{c}"] = gg.transform(
                lambda x: x.rolling(w, min_periods=max(2, w // 2)).std())

    for c in ROLL_MINMAX_COLS:
        for w, tag in [(12, "1m"), (60, "5m")]:
            gg = feat.groupby("gap_id")[c]
            feat[f"rmin_{tag}_{c}"] = gg.transform(
                lambda x: x.rolling(w, min_periods=max(2, w // 2)).min())
            feat[f"rmax_{tag}_{c}"] = gg.transform(
                lambda x: x.rolling(w, min_periods=max(2, w // 2)).max())

    eps = 1e-6
    feat["ratio_ROP_Flow"] = feat["ROP"] / (feat["InletFlow"] + eps)
    feat["ratio_Load_Depth"] = feat["Load"] / (feat["Depth"] + eps)
    feat["ratio_Pressure_Flow"] = feat["ManifoldPressure"] / (feat["InletFlow"] + eps)
    feat["bit_above_bottom"] = feat["BitPosition"] - feat["Depth"]

    feat["rotor_on"] = (feat["Turn_rotor"] > 5).astype(int)
    feat["flow_on"] = (feat["InletFlow"] > 1).astype(int)
    feat["bit_on_bottom"] = (feat["BitPosition"] < 100).astype(int)
    feat["wedge_open"] = (feat["WedgePosition"] > 0.5).astype(int)
    feat["rop_high"] = (feat["ROP"] > 5).astype(int)
    feat["pressure_high"] = (feat["ManifoldPressure"] > 5).astype(int)

    def tsc(s):
        return s.groupby((s != s.shift()).cumsum()).cumcount()

    for f in FLAGS:
        feat[f"tsc_{f}"] = feat.groupby("gap_id")[f].transform(tsc)

    t0 = feat["Time"].min()
    feat["time_from_start_h"] = (feat["Time"] - t0).dt.total_seconds() / 3600
    feat["is_high_res"] = ((feat["Time"] >= HIGH_RES_START)
                           & (feat["Time"] <= HIGH_RES_END)).astype(int)

    for gid in sorted(feat["gap_id"].unique()):
        feat[f"gap_{gid}"] = (feat["gap_id"] == gid).astype(int)

    META_SCALE = (["Time", "gap_id", "is_high_res"]
                  + [f"gap_{g}" for g in feat["gap_id"].unique()]
                  + FLAGS)
    scale_cols = [c for c in feat.columns
                  if c not in META_SCALE
                  and feat[c].dtype in ("float64", "float32", "int64", "int32")
                  and feat[c].nunique() > 2]
    feat[scale_cols] = feat[scale_cols].astype("float32")
    feat[scale_cols] = RobustScaler().fit_transform(feat[scale_cols]).astype("float32")
    feat = feat.replace([np.inf, -np.inf], np.nan)

    return feat


def get_cols_cont(feat):
    META = ["Time", "gap_id"] + [c for c in feat.columns if c.startswith("gap_")]
    TIME_COLS = (["time_from_start_h", "is_high_res"]
                 + [c for c in feat.columns if c.startswith("gap_")]
                 + [c for c in feat.columns if c.startswith("tsc_")])
    return [c for c in feat.columns if c not in META + TIME_COLS + FLAGS]


def cluster(feat, cols_cont):
    X = feat[cols_cont].fillna(0).values.astype(np.float32)
    qt = QuantileTransformer(output_distribution="uniform", n_quantiles=1000,
                             subsample=min(100000, len(X)), random_state=42)
    X_qt = qt.fit_transform(X).astype(np.float32)
    km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=20, max_iter=500)
    return km.fit_predict(X_qt)


def hmm_smooth(feat, gap_ids, raw_labels):
    X_hmm = feat[HMM_COLS].fillna(0).values.astype(np.float64)

    trans = np.zeros((N_CLUSTERS, N_CLUSTERS))
    for gid in np.unique(gap_ids):
        mask = gap_ids == gid
        lab_g = raw_labels[mask]
        for i, j in zip(lab_g[:-1], lab_g[1:]):
            trans[i, j] += 1
    trans = trans + 1e-3
    trans = trans / trans.sum(axis=1, keepdims=True)

    model = GaussianHMM(n_components=N_CLUSTERS, covariance_type="diag",
                        n_iter=20, tol=1e-3, random_state=42,
                        init_params="mc", params="mc")
    model.startprob_ = np.bincount(raw_labels, minlength=N_CLUSTERS) / len(raw_labels)
    model.transmat_ = trans

    means = np.zeros((N_CLUSTERS, X_hmm.shape[1]))
    covars = np.zeros((N_CLUSTERS, X_hmm.shape[1]))
    for k in range(N_CLUSTERS):
        mask = raw_labels == k
        if mask.sum() > 1:
            means[k] = X_hmm[mask].mean(axis=0)
            covars[k] = X_hmm[mask].var(axis=0) + 1e-3
        elif mask.sum() == 1:
            means[k] = X_hmm[mask][0]
            covars[k] = np.ones(X_hmm.shape[1])
        else:
            covars[k] = np.ones(X_hmm.shape[1])
    model.means_ = means
    model.covars_ = covars

    smoothed = raw_labels.copy()
    for gid in np.unique(gap_ids):
        mask = gap_ids == gid
        _, states = model.decode(X_hmm[mask], algorithm="viterbi")
        smoothed[mask] = states
    return smoothed


def merge_short(labels, gap_ids, min_len):
    result = labels.copy()
    for gid in np.unique(gap_ids):
        mask = gap_ids == gid
        lab = result[mask].copy()
        run_id = np.concatenate([[0], np.cumsum(np.diff(lab) != 0)])
        for seg in np.unique(run_id):
            seg_mask = run_id == seg
            if seg_mask.sum() >= min_len:
                continue
            nz = np.where(~seg_mask)[0]
            if len(nz) == 0:
                continue
            before = nz[nz < np.where(seg_mask)[0][0]]
            after = nz[nz > np.where(seg_mask)[0][-1]]
            left = lab[before[-1]] if len(before) > 0 else None
            right = lab[after[0]] if len(after) > 0 else None
            if left is not None and right is not None and left == right:
                lab[seg_mask] = left
            elif left is not None:
                lab[seg_mask] = left
            elif right is not None:
                lab[seg_mask] = right
        result[mask] = lab
    return result


def refine_boundaries(labels, gap_ids, feat):
    X = feat[KEY_COLS].fillna(0).values.astype(np.float64)
    K, W = REFINE_K, REFINE_W

    def change_score(X, t, w):
        if t < w or t + w > len(X):
            return 0.0
        return float(np.linalg.norm(X[t:t + w].mean(axis=0) - X[t - w:t].mean(axis=0)))

    def refine_gap(labels_g, X_g):
        n = len(labels_g)
        transitions = np.where(np.diff(labels_g) != 0)[0] + 1
        segments = []
        start, cur = 0, labels_g[0]
        for t in transitions:
            segments.append([start, t, cur])
            cur = labels_g[t]
            start = t
        segments.append([start, n, cur])

        shifts = []
        for t in transitions:
            sc0 = change_score(X_g, t, W)
            lo, hi = max(0, t - K), min(n, t + K + 1)
            best_t, best_s = t, sc0
            for cand in range(lo, hi):
                s = change_score(X_g, cand, W)
                if s > best_s:
                    best_s, best_t = s, cand
            if best_t == t or best_s < sc0 + REFINE_MIN_GAIN:
                continue
            if abs(best_t - t) > REFINE_MAX_SHIFT:
                continue
            prev_t = transitions[transitions < t]
            next_t = transitions[transitions > t]
            left_start = prev_t[-1] if len(prev_t) > 0 else 0
            right_end = next_t[0] if len(next_t) > 0 else n
            if (best_t - left_start) < REFINE_MIN_SEG or (right_end - best_t) < REFINE_MIN_SEG:
                continue
            shifts.append((t, best_t))

        if not shifts:
            return labels_g.copy()

        new_segs = [s.copy() for s in segments]
        for old_t, new_t in sorted(shifts, key=lambda x: -x[0]):
            for i in range(len(new_segs) - 1):
                if new_segs[i][1] == old_t:
                    new_segs[i][1] = new_t
                    new_segs[i + 1][0] = new_t
                    break
        for i in range(len(new_segs) - 1):
            if new_segs[i][1] > new_segs[i + 1][0]:
                return labels_g.copy()
        refined = np.empty(n, dtype=labels_g.dtype)
        for (s, e, lab) in new_segs:
            refined[s:e] = lab
        return refined

    refined = labels.copy()
    for gid in np.unique(gap_ids):
        mask = gap_ids == gid
        refined[mask] = refine_gap(labels[mask], X[mask])
    return refined


def to_submission(orig_df, feat, final_labels):
    feat_df = pd.DataFrame({
        "Time": feat["Time"].values,
        "gap_id": feat["gap_id"].values,
        "class": final_labels + 1,
    })

    orig_df = orig_df.copy()
    orig_df["orig_idx"] = np.arange(len(orig_df))
    orig_df["gap_id"] = (orig_df["Time"].diff().dt.total_seconds() > 60).cumsum().fillna(0).astype(int)

    parts = []
    for gid in sorted(orig_df["gap_id"].unique()):
        o = orig_df[orig_df["gap_id"] == gid][["orig_idx", "Time"]].sort_values("Time")
        f = feat_df[feat_df["gap_id"] == gid][["Time", "class"]].sort_values("Time")
        parts.append(pd.merge_asof(o, f, on="Time", direction="nearest"))
    merged = pd.concat(parts).sort_values("orig_idx").reset_index(drop=True)
    if merged["class"].isna().any():
        merged["class"] = merged["class"].ffill().bfill()

    sub = pd.DataFrame({
        "ID": orig_df["ID"].values,
        "class": merged["class"].astype(int).values,
    })
    return sub.sort_values("ID").reset_index(drop=True)


def main():
    print(f"[1/7] Загрузка: {INPUT_PATH}")
    df = load_data(INPUT_PATH)
    print(f"      строк: {len(df)}, диапазон: {df['Time'].min()} — {df['Time'].max()}")

    print("[2/7] Препроцессинг + feature engineering")
    feat = preprocess_and_features(df)
    print(f"      форма: {feat.shape}")

    print("[3/7] Определение признаков для кластеризации")
    cols_cont = get_cols_cont(feat)
    print(f"      признаков: {len(cols_cont)}")

    print("[4/7] QuantileTransformer + KMeans")
    raw_labels = cluster(feat, cols_cont)
    print(f"      размеры: {pd.Series(raw_labels).value_counts().sort_index().to_dict()}")

    print("[5/7] HMM-сглаживание")
    gap_ids = feat["gap_id"].values
    smoothed = hmm_smooth(feat, gap_ids, raw_labels)
    print(f"      изменено точек: {(smoothed != raw_labels).sum()}")

    print("[6/7] Merge коротких сегментов + boundary refinement")
    merged = merge_short(smoothed, gap_ids, MERGE_MIN_SEG)
    refined = refine_boundaries(merged, gap_ids, feat)
    print(f"      сдвинуто границ: {(np.diff(refined) != 0).sum() - (np.diff(merged) != 0).sum()}")

    print("[7/7] Сохранение submission")
    sub = to_submission(df, feat, refined)
    sub.to_csv(OUTPUT_PATH, index=False)
    print(f"      сохранено: {OUTPUT_PATH} ({len(sub)} строк)")
    print("      распределение классов:")
    print(sub["class"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()