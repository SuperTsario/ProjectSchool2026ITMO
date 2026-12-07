"""
validate_holdout.py v2 — исправленная версия.

Изменения:
  - Набираем >= 65000 точек (а не 53k).
  - Пропорционально из всех 4 gap_id (а не из 3).
  - Наращиваем окно блока, если gap короткий.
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
TARGET_SIZE = 65000   # с запасом > 60k

HMM_COLS = ["raw_ROP", "raw_InletFlow", "raw_ManifoldPressure", "raw_Load",
            "raw_Turn_rotor", "raw_BitPosition", "raw_Depth", "raw_HL",
            "raw_TravelingBlockPosition", "raw_WedgePosition"]


def sep(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def hungarian_ari(true_labels, pred_labels, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        cm[t, p] += 1
    row_ind, col_ind = linear_sum_assignment(-cm)
    remap = {col: row for row, col in zip(row_ind, col_ind)}
    pred_matched = np.array([remap.get(p, p) for p in pred_labels])
    return adjusted_rand_score(true_labels, pred_matched)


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

X_full = feat[COLS_CONT].fillna(0).values.astype(np.float32)
print(f"X_full: {X_full.shape}")


# ============ 2. Выбор >= 65000 точек пропорционально из всех gap_id ============
sep("2. ВЫБОР ПОДВЫБОРКИ >= %d" % TARGET_SIZE)

gap_sizes = pd.Series(gap_ids).value_counts().sort_index()
print(f"Размеры gap_id в полных данных:")
for gid, n in gap_sizes.items():
    print(f"  gap {gid}: {n}")

# Пропорционально с округлением вверх
shares = gap_sizes / gap_sizes.sum()
targets = (shares * TARGET_SIZE).round().astype(int).to_dict()

# Блоки: берём с середины каждого gap, чтобы не задеть «краевые» эффекты
indices = []
for gid in sorted(gap_sizes.index):
    gap_mask = np.where(gap_ids == gid)[0]
    take = min(targets[gid], len(gap_mask))
    if take == 0:
        continue
    center = len(gap_mask) // 2
    start = max(0, center - take // 2)
    end = min(len(gap_mask), start + take)
    if end - start < take:  # если уперлись в конец
        start = max(0, end - take)
    indices.extend(gap_mask[start:end].tolist())
    print(f"  gap {gid}: возьмём {end - start} из {len(gap_mask)} (позиции {start}..{end})")

holdout_idx = np.array(sorted(set(indices)))
print(f"\nВсего выбрано: {len(holdout_idx)} точек")
assert len(holdout_idx) >= 60000, f"Меньше 60k: {len(holdout_idx)}"
print(f"✅ Условие >= 60000 выполнено")

print(f"\nПо gap_id: {pd.Series(gap_ids[holdout_idx]).value_counts().sort_index().to_dict()}")
print(f"По классам (true): {pd.Series(labels_full[holdout_idx]).value_counts().sort_index().to_dict()}")


# ============ 3. Тест 1: KMeans на holdout в QT-пространстве full ============
sep("3. ТЕСТ 1: KMeans на holdout (QT от full)")
qt = QuantileTransformer(output_distribution="uniform", n_quantiles=1000,
                         subsample=100000, random_state=42)
X_full_qt = qt.fit_transform(X_full).astype(np.float32)
X_hold = X_full_qt[holdout_idx]
print(f"X_hold: {X_hold.shape}")

t0 = time.time()
km1 = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=20, max_iter=500)
labels_hold = km1.fit_predict(X_hold)
print(f"KMeans: {time.time() - t0:.1f}s")
print(f"sizes: {pd.Series(labels_hold).value_counts().sort_index().to_dict()}")

ari1 = hungarian_ari(labels_full[holdout_idx], labels_hold, N_CLUSTERS)
print(f"ARI с full: {ari1:.4f}")


# ============ 4. Тест 2: полный пайплайн на holdout с нуля ============
sep("4. ТЕСТ 2: Полный пайплайн на holdout с нуля")
qt_h = QuantileTransformer(output_distribution="uniform", n_quantiles=1000,
                           subsample=len(X_hold), random_state=42)
X_hold_qt = qt_h.fit_transform(X_hold).astype(np.float32)

km2 = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=20, max_iter=500)
labels_60 = km2.fit_predict(X_hold_qt)
print(f"KMeans на holdout: sizes={pd.Series(labels_60).value_counts().sort_index().to_dict()}")

try:
    from hmmlearn.hmm import GaussianHMM
    X_hmm_hold = feat.iloc[holdout_idx][HMM_COLS].fillna(0).values.astype(np.float64)
    gap_hold = gap_ids[holdout_idx]

    trans_counts = np.zeros((N_CLUSTERS, N_CLUSTERS))
    for gid in np.unique(gap_hold):
        mask = gap_hold == gid
        lab_g = labels_60[mask]
        for i, j in zip(lab_g[:-1], lab_g[1:]):
            trans_counts[i, j] += 1
    trans_mat = trans_counts + 1e-3
    trans_mat = trans_mat / trans_mat.sum(axis=1, keepdims=True)

    model = GaussianHMM(n_components=N_CLUSTERS, covariance_type="diag",
                        n_iter=20, tol=1e-3, random_state=42,
                        init_params="mc", params="mc")
    model.startprob_ = np.bincount(labels_60, minlength=N_CLUSTERS) / len(labels_60)
    model.transmat_ = trans_mat
    means = np.zeros((N_CLUSTERS, X_hmm_hold.shape[1]))
    covars = np.zeros((N_CLUSTERS, X_hmm_hold.shape[1]))
    for k in range(N_CLUSTERS):
        mask = labels_60 == k
        if mask.sum() > 1:
            means[k] = X_hmm_hold[mask].mean(axis=0)
            covars[k] = X_hmm_hold[mask].var(axis=0) + 1e-3
        elif mask.sum() == 1:
            means[k] = X_hmm_hold[mask][0]
            covars[k] = np.ones(X_hmm_hold.shape[1])
        else:
            covars[k] = np.ones(X_hmm_hold.shape[1])
    model.means_ = means
    model.covars_ = covars

    labels_sm = labels_60.copy()
    for gid in np.unique(gap_hold):
        mask = gap_hold == gid
        try:
            _, states = model.decode(X_hmm_hold[mask], algorithm="viterbi")
            labels_sm[mask] = states
        except Exception:
            pass

    labels_fin = labels_sm.copy()
    for gid in np.unique(gap_hold):
        mask = gap_hold == gid
        lab = labels_sm[mask]
        run_id = np.concatenate([[0], np.cumsum(np.diff(lab) != 0)])
        for seg in np.unique(run_id):
            seg_mask = run_id == seg
            if seg_mask.sum() >= 30:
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
        labels_fin[mask] = lab

    ari2 = hungarian_ari(labels_full[holdout_idx], labels_fin, N_CLUSTERS)
    print(f"ARI с full: {ari2:.4f}")
except Exception as e:
    print(f"HMM недоступен: {e}")
    ari2 = None


# ============ 5. Сводка ============
sep("СВОДКА")
print(f"Размер holdout: {len(holdout_idx)}")
print(f"Тест 1 (KMeans на holdout в QT от full): {ari1:.4f}")
if ari2 is not None:
    print(f"Тест 2 (полный пайплайн на holdout с нуля): {ari2:.4f}")