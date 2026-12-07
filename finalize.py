"""
finalize.py — финальный пайплайн:
  1. Берём labels_B (rank + KMeans, лучший метод).
  2. HMM-сглаживание (Viterbi) для устранения мерцания.
  3. Merge коротких сегментов (< 30 точек).
  4. Профили кластеров в исходном масштабе.
  5. Сабмит ID,class (классы 1-9).

ВХОД:  features_5s.parquet, cluster_v3_labels.parquet, original_meta.parquet
ВЫХОД: submission.csv, final_labels.parquet, final_metrics.csv, cluster_profiles.csv
"""
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score

FEAT_PATH = "features_5s.parquet"
LABELS_PATH = "cluster_v3_labels.parquet"
META_PATH = "original_meta.parquet"
OUT_DIR = "final_plots"
os.makedirs(OUT_DIR, exist_ok=True)

N_CLUSTERS = 9
MIN_SEG_LEN = 30         # 30 × 5 сек = 2.5 мин; короче — сливаем


def sep(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


# ============================================================================
# 1. ЗАГРУЗКА
# ============================================================================
sep("1. ЗАГРУЗКА")
feat = pd.read_parquet(FEAT_PATH)
labels_df = pd.read_parquet(LABELS_PATH)
meta = pd.read_parquet(META_PATH)
print(f"features: {feat.shape}")
print(f"labels: {labels_df.shape}, колонки: {list(labels_df.columns)}")
print(f"meta: {meta.shape}")

if "B_rank_kmeans" not in labels_df.columns:
    raise ValueError("В labels_df нет 'B_rank_kmeans'. Проверь cluster3.py.")

raw_labels = labels_df["B_rank_kmeans"].values.astype(int)
gap_ids = feat["gap_id"].values
times = feat["Time"].values
print(f"\nИсходные размеры (B):")
for k, v in pd.Series(raw_labels).value_counts().sort_index().items():
    print(f"  cluster {k}: {v} ({v/len(feat)*100:.1f}%)")

# ============================================================================
# 2. HMM-СГЛАЖИВАНИЕ
# ============================================================================
sep("2. HMM-СГЛАЖИВАНИЕ")
# HMM на признаках, инициализированный из labels_B.
# Если HMM долго/падает — fallback на mode filter.

# Признаки для HMM: не сырые все, а ключевые
HMM_COLS = ["raw_ROP", "raw_InletFlow", "raw_ManifoldPressure", "raw_Load",
            "raw_Turn_rotor", "raw_BitPosition", "raw_Depth", "raw_HL",
            "raw_TravelingBlockPosition", "raw_WedgePosition"]
X_hmm = feat[HMM_COLS].fillna(0).values.astype(np.float64)

smoothed = raw_labels.copy()

try:
    from hmmlearn.hmm import GaussianHMM

    # Обучаем по кускам (по gap_id), чтобы HMM знал переходы
    # Но для простоты — один общий HMM на всех данных,
    # инициализированный центроидами из labels_B.
    print("Обучаем GaussianHMM на ключевых признаках...")
    t0 = time.time()

    # Инициализация: матрица перехода из эмпирических частот
    trans_counts = np.zeros((N_CLUSTERS, N_CLUSTERS), dtype=float)
    for gid in np.unique(gap_ids):
        mask = gap_ids == gid
        lab_g = raw_labels[mask]
        for i, j in zip(lab_g[:-1], lab_g[1:]):
            trans_counts[i, j] += 1
    trans_mat = trans_counts + 1e-3
    trans_mat = trans_mat / trans_mat.sum(axis=1, keepdims=True)

    # Модель
    model = GaussianHMM(
        n_components=N_CLUSTERS,
        covariance_type="diag",
        n_iter=20,
        tol=1e-3,
        random_state=42,
        init_params="mc",   # m=means, c=covars; transitions/startprobs из данных
        params="mc",
    )
    model.startprob_ = np.bincount(raw_labels, minlength=N_CLUSTERS) / len(raw_labels)
    model.transmat_ = trans_mat
    # Средние по кластерам
    means = np.zeros((N_CLUSTERS, X_hmm.shape[1]))
    for k in range(N_CLUSTERS):
        mask = raw_labels == k
        if mask.sum() > 0:
            means[k] = X_hmm[mask].mean(axis=0)
    model.means_ = means
    # Дисперсии
    covars = np.zeros((N_CLUSTERS, X_hmm.shape[1]))
    for k in range(N_CLUSTERS):
        mask = raw_labels == k
        if mask.sum() > 1:
            covars[k] = X_hmm[mask].var(axis=0) + 1e-3
        else:
            covars[k] = np.ones(X_hmm.shape[1])
    model.covars_ = covars

    # Viterbi по каждому gap_id отдельно (чтобы не протекать через разрывы)
    for gid in np.unique(gap_ids):
        mask = gap_ids == gid
        X_g = X_hmm[mask]
        try:
            _, states = model.decode(X_g, algorithm="viterbi")
            smoothed[mask] = states
        except Exception as e:
            print(f"  HMM упал на gap {gid}: {e}, оставляем как было")
            pass

    print(f"  HMM обучение и decoding: {time.time() - t0:.1f}s")

except Exception as e:
    print(f"HMM недоступен или упал ({e}), применяем mode filter")
    from scipy.ndimage import median_filter
    for gid in np.unique(gap_ids):
        mask = gap_ids == gid
        smoothed[mask] = median_filter(raw_labels[mask], size=5)

# Стабильность: сколько точек изменилось
changed = (smoothed != raw_labels).sum()
print(f"Изменено HMM: {changed} точек ({changed/len(feat)*100:.1f}%)")

# ============================================================================
# 3. MERGE КОРОТКИХ СЕГМЕНТОВ
# ============================================================================
sep("3. MERGE КОРОТКИХ СЕГМЕНТОВ (< %d точек)" % MIN_SEG_LEN)

def merge_short_segments(labels, gap_ids, min_len):
    """Перекрашивает сегменты короче min_len в класс большинства соседей."""
    result = labels.copy()
    n_merged = 0
    for gid in np.unique(gap_ids):
        mask = gap_ids == gid
        lab = result[mask].copy()
        # Найти сегменты
        run_id = np.concatenate([[0], np.cumsum(np.diff(lab) != 0)])
        for seg in np.unique(run_id):
            seg_mask = run_id == seg
            if seg_mask.sum() >= min_len:
                continue
            # Соседи слева и справа
            left = None
            right = None
            prev_idx = np.where(~seg_mask)[0]
            if len(prev_idx) > 0:
                # левый сосед
                before = prev_idx[prev_idx < np.where(seg_mask)[0][0]]
                if len(before) > 0:
                    left = lab[before[-1]]
                # правый сосед
                after = prev_idx[prev_idx > np.where(seg_mask)[0][-1]]
                if len(after) > 0:
                    right = lab[after[0]]
            # Перекрашиваем
            if left is not None and right is not None and left == right:
                lab[seg_mask] = left
            elif left is not None:
                lab[seg_mask] = left
            elif right is not None:
                lab[seg_mask] = right
            n_merged += 1
        result[mask] = lab
    return result, n_merged

final_labels, n_merged = merge_short_segments(smoothed, gap_ids, MIN_SEG_LEN)
print(f"Слито сегментов: {n_merged}")

# Проверка: размеры после merge
print("\nФинальные размеры:")
for k, v in pd.Series(final_labels).value_counts().sort_index().items():
    print(f"  cluster {k}: {v} ({v/len(feat)*100:.1f}%)")

# ============================================================================
# 4. ПРОФИЛИ КЛАСТЕРОВ В ИСХОДНОМ МАСШТАБЕ
# ============================================================================
sep("4. ПРОФИЛИ КЛАСТЕРОВ (исходный масштаб)")

# Загружаем данные заново и восстанавливаем raw значения
df_orig = pd.read_csv("hakhathon_data.csv", sep=";", encoding="utf-8-sig")
df_orig["Time"] = pd.to_datetime(df_orig["Time"], format="%d.%m.%Y %H:%M:%S", errors="raise")
df_orig = df_orig.sort_values("Time").reset_index(drop=True)
orig_num = ["Depth", "HL", "TravelingBlockPosition", "ManifoldPressure",
            "ROP", "InletFlow", "Load", "BitPosition", "WedgePosition", "Turn_rotor"]

# Ресемпл на 5 сек (как в preprocess)
df_orig["gap_id"] = (df_orig["Time"].diff().dt.total_seconds() > 60).cumsum().fillna(0).astype(int)
parts = []
for gid, g in df_orig.groupby("gap_id"):
    gr = g.set_index("Time")[orig_num].resample("5s").mean()
    gr["gap_id"] = gid
    parts.append(gr)
df5 = pd.concat(parts).reset_index()
df5 = df5.sort_values(["gap_id", "Time"]).reset_index(drop=True)

print(f"df5: {df5.shape}, feat: {feat.shape}, labels: {len(final_labels)}")

# Профили: для каждого кластера средние/медианы/доли нулей по исходным признакам
profiles = []
for k in range(N_CLUSTERS):
    mask = final_labels == k
    row = {"cluster": k, "n": int(mask.sum()), "share": float(mask.mean())}
    for c in orig_num:
        vals = df5.loc[mask, c]
        row[f"{c}_mean"] = float(vals.mean())
        row[f"{c}_med"] = float(vals.median())
        row[f"{c}_zero"] = float((vals == 0).mean())
    profiles.append(row)

profiles_df = pd.DataFrame(profiles)
profiles_df.to_csv("cluster_profiles.csv", index=False)
print(f"Сохранено: cluster_profiles.csv")

# Компактная таблица mean
mean_cols = ["cluster"] + [f"{c}_mean" for c in orig_num]
print("\nСредние значения по кластерам (исходный масштаб):")
print(profiles_df[mean_cols].round(2).to_string(index=False))

# ============================================================================
# 5. РАСПРЕДЕЛЕНИЕ ДЛИН СЕГМЕНТОВ (до/после)
# ============================================================================
sep("5. ДЛИНЫ СЕГМЕНТОВ")
def seg_lengths(labels, gap_ids):
    lens = []
    for gid in np.unique(gap_ids):
        lab = labels[gap_ids == gid]
        run_id = np.concatenate([[0], np.cumsum(np.diff(lab) != 0)])
        for seg in np.unique(run_id):
            lens.append((run_id == seg).sum())
    return np.array(lens)

lens_raw = seg_lengths(raw_labels, gap_ids)
lens_final = seg_lengths(final_labels, gap_ids)
print(f"ДО:   сегментов={len(lens_raw)}, медиана={np.median(lens_raw):.0f}, max={lens_raw.max()}")
print(f"ПОСЛЕ: сегментов={len(lens_final)}, медиана={np.median(lens_final):.0f}, max={lens_final.max()}")

# ============================================================================
# 6. САБМИТ
# ============================================================================
sep("6. САБМИТ")

# Нам нужно сопоставить финальные метки (на 5-сек сетке) обратно исходным ID.
# Проще всего: для каждой исходной строки найти ближайшую по времени точку в df5
# внутри того же gap_id, и взять её метку.
#
# Через merge_asof: 170148 точек df5 → 180901 точек original.
# Внутри каждого gap_id.

df5["final_label"] = final_labels + 1  # 1-9
df_orig["orig_idx"] = np.arange(len(df_orig))

sub_parts = []
for gid in sorted(df_orig["gap_id"].unique()):
    orig_g = df_orig[df_orig["gap_id"] == gid][["orig_idx", "Time"]].sort_values("Time")
    sub_g = df5[df5["gap_id"] == gid][["Time", "final_label"]].sort_values("Time")
    merged = pd.merge_asof(orig_g, sub_g, on="Time", direction="nearest")
    sub_parts.append(merged)

merged_all = pd.concat(sub_parts).sort_values("orig_idx").reset_index(drop=True)
print(f"Merged: {merged_all.shape}, NaN в final_label: {merged_all['final_label'].isna().sum()}")

# Fallback на ближайший не-NaN, если что-то не нашлось
if merged_all["final_label"].isna().any():
    merged_all["final_label"] = merged_all["final_label"].ffill().bfill()

submission = pd.DataFrame({
    "ID": df_orig["ID"].values,
    "class": merged_all["final_label"].astype(int).values,
})
submission = submission.sort_values("ID").reset_index(drop=True)
submission.to_csv("submission.csv", index=False)

print(f"Сохранено: submission.csv ({len(submission)} строк)")
print(f"\nРаспределение классов в сабмите:")
print(submission["class"].value_counts().sort_index().to_string())
print(f"\nПервые 10 строк:")
print(submission.head(10).to_string(index=False))

# ============================================================================
# 7. МЕТРИКИ И ГРАФИКИ
# ============================================================================
sep("7. МЕТРИКИ")

# Silhouette на ключевых признаках
X_sil = feat[HMM_COLS].fillna(0).values.astype(np.float32)
sil_raw = float(silhouette_score(X_sil[::5], raw_labels[::5]))
sil_final = float(silhouette_score(X_sil[::5], final_labels[::5]))
stab = float(adjusted_rand_score(raw_labels, final_labels))
print(f"Silhouette raw:   {sil_raw:.4f}")
print(f"Silhouette final: {sil_final:.4f}")
print(f"ARI raw vs final: {stab:.4f}  (насколько сильно HMM изменил разметку)")

metrics_df = pd.DataFrame([{
    "silhouette_raw": round(sil_raw, 4),
    "silhouette_final": round(sil_final, 4),
    "ari_raw_vs_final": round(stab, 4),
    "n_segments_raw": int(len(lens_raw)),
    "n_segments_final": int(len(lens_final)),
    "med_seg_len_raw": int(np.median(lens_raw)),
    "med_seg_len_final": int(np.median(lens_final)),
    "min_class_size": int(submission["class"].value_counts().min()),
    "max_class_size": int(submission["class"].value_counts().max()),
}])
metrics_df.to_csv("final_metrics.csv", index=False)
print(f"\nСохранено: final_metrics.csv")
print(metrics_df.to_string(index=False))

# Графики
sep("ГРАФИКИ")
fig, ax = plt.subplots(figsize=(16, 4))
colors = plt.cm.tab10(np.linspace(0, 1, 10))
for c in range(N_CLUSTERS):
    sub = times[final_labels == c]
    ax.scatter(sub, np.full_like(sub, c, dtype=float),
               s=0.3, alpha=0.6, color=colors[c % len(colors)])
ax.set_yticks(range(N_CLUSTERS))
ax.set_ylabel("cluster")
ax.set_title("Финальная разметка во времени")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/final_timeline.png", dpi=100)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(lens_raw, bins=80, alpha=0.5, label="до merge", color="gray")
ax.hist(lens_final, bins=80, alpha=0.5, label="после merge", color="steelblue")
ax.set_yscale("log")
ax.set_xlabel("длина сегмента (точек по 5 сек)")
ax.set_ylabel("кол-во сегментов")
ax.legend()
ax.set_title("Распределение длин сегментов")
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/seg_lengths.png", dpi=100)
plt.close(fig)

print(f"  saved: {OUT_DIR}/final_timeline.png")
print(f"  saved: {OUT_DIR}/seg_lengths.png")

# ============================================================================
# 8. СОХРАНЕНИЕ
# ============================================================================
final_out = pd.DataFrame({
    "Time": times,
    "gap_id": gap_ids,
    "raw_label": raw_labels + 1,
    "final_label": final_labels + 1,
})
final_out.to_parquet("final_labels.parquet")
print(f"\nСохранено: final_labels.parquet")

sep("ГОТОВО")
print("Файлы:")
print("  submission.csv         — сабмит (ID, class 1-9)")
print("  cluster_profiles.csv   — профили кластеров (исходный масштаб)")
print("  final_metrics.csv      — метрики")
print("  final_labels.parquet   — метки на 5-сек сетке")
print("  final_plots/           — графики")