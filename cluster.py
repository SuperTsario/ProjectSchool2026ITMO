import os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import silhouette_score, adjusted_rand_score

FEAT_PATH = "features_5s.parquet"
OUT_LABELS = "cluster_v3_labels.parquet"
OUT_METRICS = "cluster_v3_metrics.csv"
OUT_DIR = "cluster_v3_plots"
os.makedirs(OUT_DIR, exist_ok=True)

FLAGS = ["rotor_on", "flow_on", "bit_on_bottom", "wedge_open", "rop_high", "pressure_high"]
N_CLUSTERS = 9


def sep(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


feat = pd.read_parquet(FEAT_PATH)
print(f"features: {feat.shape}")
print(f"NaN: {int(feat.isna().sum().sum())}")

# NaN
META = ["Time", "gap_id"] + [c for c in feat.columns if c.startswith("gap_")]
TIME_COLS = (["time_from_start_h", "is_high_res"] + [c for c in feat.columns if c.startswith("gap_")]
             + [c for c in feat.columns if c.startswith("tsc_")])

# Признаки без временных + без flags (они отдельно)
COLS_CONT = [c for c in feat.columns
             if c not in META + TIME_COLS + FLAGS]
feat[COLS_CONT] = feat[COLS_CONT].fillna(0)

print(f"COLS_CONT: {len(COLS_CONT)} признаков")

# ============================================================================
# МЕТОД A: Combo-hierarchical
# ============================================================================
sep("МЕТОД A: Combo-hierarchical")

# Восстановить combo из flags
combo = feat[FLAGS].astype(int).astype(str).agg("".join, axis=1)
combo_counts = combo.value_counts()
print(f"Топ-10 combo:")
print(combo_counts.head(10).to_string())

TOP_COMBOS = combo_counts.head(7).index.tolist()
print(f"\nTOP_COMBOS: {TOP_COMBOS}")
print(f"Покрытие топ-7: {combo_counts.head(7).sum() / len(combo) * 100:.1f}%")

# Начальное присвоение: топ-7 → macro 0..6; остальные → -1
macro = combo.map({c: i for i, c in enumerate(TOP_COMBOS)}).fillna(-1).astype(int).values

# Присвоить «other» ближайшему macro-centroid по непрерывным признакам
X_cont = feat[COLS_CONT].values.astype(np.float32)

centroids = np.zeros((7, X_cont.shape[1]), dtype=np.float32)
for i in range(7):
    mask = macro == i
    if mask.sum() > 0:
        centroids[i] = X_cont[mask].mean(axis=0)

unassigned = macro == -1
print(f"\nПрисваиваем 'other' ({(unassigned).sum()} точек) ближайшему macro:")
# chunks, чтобы не съесть память
chunk = 10000
for start in range(0, unassigned.sum(), chunk):
    idx = np.where(unassigned)[0][start:start+chunk]
    Xc = X_cont[idx]
    d = np.linalg.norm(Xc[:, None, :] - centroids[None, :, :], axis=2)
    macro[idx] = d.argmin(axis=1)

sizes_after_assign = pd.Series(macro).value_counts().sort_index()
print(f"Размеры после присвоения: {sizes_after_assign.to_dict()}")

# Sub-cluster 2 самых крупных macro-state
top_two = sizes_after_assign.head(2).index.tolist()
print(f"\nРазбиваем 2 крупнейших macro {top_two} на 2 sub-кластера каждый")

final_labels = macro.copy()
next_label = 7

for macro_id in top_two:
    mask = macro == macro_id
    X_sub = X_cont[mask]
    km = KMeans(n_clusters=2, random_state=42, n_init=20, max_iter=500)
    sub = km.fit_predict(X_sub)
    # Сохраняем sub=0 в исходный label, sub=1 → new label
    final_labels[mask] = np.where(sub == 0, macro_id, next_label)
    next_label += 1

sizes_final = pd.Series(final_labels).value_counts().sort_index()
print(f"\nФинальные размеры (метод A):")
for k, v in sizes_final.items():
    print(f"  cluster {k}: {v} ({v / len(feat) * 100:.1f}%)")

# Метрики
sil_A = float(silhouette_score(X_cont[::5], final_labels[::5]))  # на подвыборке
print(f"\nSilhouette (A): {sil_A:.4f}")

# Stability: полный запуск ещё раз с другим seed
macro_b = combo.map({c: i for i, c in enumerate(TOP_COMBOS)}).fillna(-1).astype(int).values
for i in range(7):
    mask_b = macro_b == i
    if mask_b.sum() > 0:
        centroids_b = centroids  # same
for start in range(0, (macro_b == -1).sum(), chunk):
    idx = np.where(macro_b == -1)[0][start:start+chunk]
    Xc = X_cont[idx]
    d = np.linalg.norm(Xc[:, None, :] - centroids[None, :, :], axis=2)
    macro_b[idx] = d.argmin(axis=1)

final_b = macro_b.copy()
next_b = 7
for macro_id in top_two:
    mask = macro_b == macro_id
    X_sub = X_cont[mask]
    km = KMeans(n_clusters=2, random_state=1, n_init=20, max_iter=500)
    sub = km.fit_predict(X_sub)
    final_b[mask] = np.where(sub == 0, macro_id, next_b)
    next_b += 1

stab_A = adjusted_rand_score(final_labels, final_b)
print(f"Stability (A, разные seed): {stab_A:.4f}")

# ============================================================================
# МЕТОД B: Rank-transform + KMeans (backup)
# ============================================================================
sep("МЕТОД B: Rank-transform + KMeans")

qt = QuantileTransformer(output_distribution="uniform", n_quantiles=1000,
                         subsample=100000, random_state=42)
X_qt = qt.fit_transform(X_cont).astype(np.float32)
print(f"После rank-transform: shape={X_qt.shape}")

t0 = time.time()
km_B = KMeans(n_clusters=9, random_state=42, n_init=20, max_iter=500)
labels_B = km_B.fit_predict(X_qt)
print(f"Обучение: {time.time() - t0:.1f}s")

sizes_B = pd.Series(labels_B).value_counts().sort_index()
print(f"Размеры (B):")
for k, v in sizes_B.items():
    print(f"  cluster {k}: {v} ({v / len(feat) * 100:.1f}%)")

sil_B = float(silhouette_score(X_qt[::5], labels_B[::5]))
print(f"Silhouette (B): {sil_B:.4f}")

# ============================================================================
# СВОДКА + СОХРАНЕНИЕ
# ============================================================================
sep("СВОДКА")
metrics = pd.DataFrame([
    {"method": "A_combo_hier", "silhouette": round(sil_A, 4),
     "stability": round(stab_A, 4),
     "min_cluster": int(sizes_final.min()),
     "max_cluster": int(sizes_final.max())},
    {"method": "B_rank_kmeans", "silhouette": round(sil_B, 4),
     "stability": None,
     "min_cluster": int(sizes_B.min()),
     "max_cluster": int(sizes_B.max())},
])
print(metrics.to_string(index=False))
metrics.to_csv(OUT_METRICS, index=False)

out = pd.DataFrame({"A_combo_hier": final_labels, "B_rank_kmeans": labels_B})
out["Time"] = feat["Time"].values
out["gap_id"] = feat["gap_id"].values
out.to_parquet(OUT_LABELS)
print(f"\nСохранено: {OUT_LABELS}")

# ============================================================================
# ГРАФИКИ: timeline по каждому методу
# ============================================================================
sep("ГРАФИКИ")
for name, labels in [("A_combo_hier", final_labels), ("B_rank_kmeans", labels_B)]:
    fig, ax = plt.subplots(figsize=(16, 4))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for c in sorted(np.unique(labels)):
        sub = feat["Time"].values[labels == c]
        # рисуем полосами
        ax.scatter(sub, np.full_like(sub, c, dtype=float),
                   s=0.3, alpha=0.6, color=colors[c % len(colors)])
    ax.set_yticks(range(9))
    ax.set_ylabel("cluster")
    ax.set_title(f"{name}: кластеры во времени")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{name}_timeline.png", dpi=100)
    plt.close(fig)
    print(f"  saved: {OUT_DIR}/{name}_timeline.png")

# Профили кластеров (метод A) — средние исходных признаков
RAW = [f"raw_{c}" for c in ["ROP", "InletFlow", "ManifoldPressure", "Load",
                              "Turn_rotor", "BitPosition", "Depth", "HL",
                              "TravelingBlockPosition", "WedgePosition"]]
profile = feat[RAW].copy()
profile["cluster"] = final_labels
profile_mean = profile.groupby("cluster").mean()
print("\nПрофили кластеров (A) — средние raw-признаки:")
print(profile_mean.round(2).to_string())

# Сохранить профили тоже
profile_mean.to_csv("cluster_profiles_A.csv")
print("\nСохранено: cluster_profiles_A.csv")