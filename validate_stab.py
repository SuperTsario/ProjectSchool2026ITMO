"""
validate_stability.py — стабильность пайплайна относительно seed.

Обучаем полный пайплайн с 5 разными seed и считаем попарный ARI.
Если min ARI > 0.8 — пайплайн устойчив, разметка воспроизводима.
"""
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment

FEAT_PATH = "features_5s.parquet"
LABELS_PATH = "final_labels.parquet"
N_CLUSTERS = 9
SEEDS = [42, 1, 7, 123, 2024]

HMM_COLS = ["raw_ROP", "raw_InletFlow", "raw_ManifoldPressure", "raw_Load",
            "raw_Turn_rotor", "raw_BitPosition", "raw_Depth", "raw_HL",
            "raw_TravelingBlockPosition", "raw_WedgePosition"]


def sep(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def hungarian_match(true_labels, pred_labels, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        cm[t, p] += 1
    row_ind, col_ind = linear_sum_assignment(-cm)
    remap = {col: row for row, col in zip(row_ind, col_ind)}
    return np.array([remap.get(p, p) for p in pred_labels])


def run_pipeline(X_cont, X_hmm, gap_ids, seed, n_clusters=9, min_seg=30):
    qt = QuantileTransformer(output_distribution="uniform", n_quantiles=1000,
                             subsample=100000, random_state=seed)
    X_qt = qt.fit_transform(X_cont).astype(np.float32)

    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20, max_iter=500)
    raw_labels = km.fit_predict(X_qt)

    try:
        from hmmlearn.hmm import GaussianHMM
        trans_counts = np.zeros((n_clusters, n_clusters))
        for gid in np.unique(gap_ids):
            mask = gap_ids == gid
            lab_g = raw_labels[mask]
            for i, j in zip(lab_g[:-1], lab_g[1:]):
                trans_counts[i, j] += 1
        trans_mat = trans_counts + 1e-3
        trans_mat = trans_mat / trans_mat.sum(axis=1, keepdims=True)

        model = GaussianHMM(n_components=n_clusters, covariance_type="diag",
                            n_iter=20, tol=1e-3, random_state=seed,
                            init_params="mc", params="mc")
        model.startprob_ = np.bincount(raw_labels, minlength=n_clusters) / len(raw_labels)
        model.transmat_ = trans_mat
        means = np.zeros((n_clusters, X_hmm.shape[1]))
        covars = np.zeros((n_clusters, X_hmm.shape[1]))
        for k in range(n_clusters):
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
            try:
                _, states = model.decode(X_hmm[mask], algorithm="viterbi")
                smoothed[mask] = states
            except Exception:
                pass

        final = smoothed.copy()
        for gid in np.unique(gap_ids):
            mask = gap_ids == gid
            lab = smoothed[mask]
            run_id = np.concatenate([[0], np.cumsum(np.diff(lab) != 0)])
            for seg in np.unique(run_id):
                seg_mask = run_id == seg
                if seg_mask.sum() >= min_seg:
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
            final[mask] = lab
        return final
    except Exception as e:
        print(f"  HMM упал: {e}")
        return raw_labels


# ============ 1. Загрузка ============
sep("1. ЗАГРУЗКА")
feat = pd.read_parquet(FEAT_PATH)
labels_df = pd.read_parquet(LABELS_PATH)
labels_full = labels_df["final_label"].values.astype(int) - 1
gap_ids = feat["gap_id"].values
print(f"feat: {feat.shape}, labels_full: {labels_full.shape}")

META = ["Time", "gap_id"] + [c for c in feat.columns if c.startswith("gap_")]
TIME_COLS = (["time_from_start_h", "is_high_res"]
             + [c for c in feat.columns if c.startswith("gap_")]
             + [c for c in feat.columns if c.startswith("tsc_")])
FLAGS = ["rotor_on", "flow_on", "bit_on_bottom", "wedge_open", "rop_high", "pressure_high"]
COLS_CONT = [c for c in feat.columns if c not in META + TIME_COLS + FLAGS]

X_cont = feat[COLS_CONT].fillna(0).values.astype(np.float32)
X_hmm = feat[HMM_COLS].fillna(0).values.astype(np.float64)
print(f"X_cont: {X_cont.shape}, X_hmm: {X_hmm.shape}")


# ============ 2. Обучение по seed ============
sep("2. ОБУЧЕНИЕ ПО 5 SEED")
all_labels = {}
for seed in SEEDS:
    print(f"\n--- seed={seed} ---")
    t0 = time.time()
    labels_seed = run_pipeline(X_cont, X_hmm, gap_ids, seed)
    elapsed = time.time() - t0
    all_labels[seed] = labels_seed
    sizes = pd.Series(labels_seed).value_counts().sort_index().to_dict()
    print(f"  время: {elapsed:.1f}s, sizes={sizes}")


# ============ 3. Попарный ARI ============
sep("3. ПОПАРНЫЙ ARI")
seeds_list = list(SEEDS)
ari_matrix = np.zeros((len(seeds_list), len(seeds_list)))
for i, s1 in enumerate(seeds_list):
    for j, s2 in enumerate(seeds_list):
        if i >= j:
            continue
        matched = hungarian_match(all_labels[s1], all_labels[s2], N_CLUSTERS)
        ari = adjusted_rand_score(all_labels[s2], matched)
        ari_matrix[i, j] = ari
        ari_matrix[j, i] = ari
        print(f"  seed {s1} vs {s2}: {ari:.4f}")


# ============ 4. Сводка ============
sep("4. СВОДКА")
upper = ari_matrix[np.triu_indices(len(seeds_list), k=1)]
print(f"Попарных ARI: {len(upper)}")
print(f"  mean:   {upper.mean():.4f}")
print(f"  median: {np.median(upper):.4f}")
print(f"  min:    {upper.min():.4f}")
print(f"  max:    {upper.max():.4f}")

if upper.min() > 0.8:
    verdict = "Отличная стабильность (min ARI > 0.8)"
elif upper.mean() > 0.7:
    verdict = "Хорошая стабильность (mean ARI > 0.7)"
elif upper.mean() > 0.5:
    verdict = "Приемлемая стабильность"
else:
    verdict = "Низкая стабильность — пайплайн чувствителен к seed"
print(f"\nВердикт: {verdict}")

np.savetxt("stability_ari_matrix.csv", ari_matrix, delimiter=",", fmt="%.4f")
print("Сохранено: stability_ari_matrix.csv")


# ============ 5. Сравнение с финальной разметкой ============
sep("5. СРАВНЕНИЕ С FINAL")
for seed in seeds_list:
    matched = hungarian_match(labels_full, all_labels[seed], N_CLUSTERS)
    ari = adjusted_rand_score(labels_full, matched)
    print(f"  seed {seed}: ARI с final = {ari:.4f}")