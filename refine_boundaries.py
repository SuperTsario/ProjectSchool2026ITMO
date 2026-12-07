import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FEAT_PATH = "features_5s.parquet"
LABELS_PATH = "final_labels.parquet"
OUT_DIR = "refine_plots"
os.makedirs(OUT_DIR, exist_ok=True)

# Параметры
K = 30          # окно поиска ±K точек (2.5 мин)
W = 15          # окно сравнения средних слева/справа
MAX_SHIFT = 20  # максимальный сдвиг границы
MIN_SEG = 30    # минимальная длина сегмента после сдвига (2.5 мин)
MIN_GAIN = 0.05 # минимальное усиление change_score для сдвига

# Ключевые признаки для change_score (в feat уже отскейлены RobustScaler)
KEY_COLS = ["raw_ROP", "raw_InletFlow", "raw_ManifoldPressure",
            "raw_BitPosition", "raw_Turn_rotor", "raw_Load",
            "raw_TravelingBlockPosition"]


def sep(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


# ============ 1. Загрузка ============
sep("1. ЗАГРУЗКА")
feat = pd.read_parquet(FEAT_PATH)
labels_df = pd.read_parquet(LABELS_PATH)
print(f"feat: {feat.shape}")
print(f"labels_df: {labels_df.shape}")

labels = labels_df["final_label"].values.astype(int)
gap_ids = feat["gap_id"].values
times = feat["Time"].values

X = feat[KEY_COLS].fillna(0).values.astype(np.float64)
print(f"X (ключевые признаки): {X.shape}")


# ============ 2. Уточнение ============
sep("2. УТОЧНЕНИЕ ГРАНИЦ")


def change_score(X, t, w):
    """score смены режима в точке t: || mean(X[t-w:t]) - mean(X[t:t+w]) ||."""
    if t < w or t + w > len(X):
        return 0.0
    left = X[t - w:t].mean(axis=0)
    right = X[t:t + w].mean(axis=0)
    return float(np.linalg.norm(right - left))


def refine_gap(labels_g, X_g):
    n = len(labels_g)
    transitions = np.where(np.diff(labels_g) != 0)[0] + 1

    # Восстанавливаем сегменты (start, end, label)
    segments = []
    start = 0
    cur = labels_g[0]
    for t in transitions:
        segments.append([start, t, cur])
        cur = labels_g[t]
        start = t
    segments.append([start, n, cur])

    shifts = []
    for t in transitions:
        score_center = change_score(X_g, t, W)
        lo = max(0, t - K)
        hi = min(n, t + K + 1)

        best_t = t
        best_score = score_center
        for cand in range(lo, hi):
            s = change_score(X_g, cand, W)
            if s > best_score:
                best_score = s
                best_t = cand

        if best_t == t:
            continue
        if best_score < score_center + MIN_GAIN:
            continue
        if abs(best_t - t) > MAX_SHIFT:
            continue

        # Проверка минимальной длины сегментов
        prev_trans = transitions[transitions < t]
        next_trans = transitions[transitions > t]
        left_start = prev_trans[-1] if len(prev_trans) > 0 else 0
        right_end = next_trans[0] if len(next_trans) > 0 else n
        if (best_t - left_start) < MIN_SEG or (right_end - best_t) < MIN_SEG:
            continue

        shifts.append((t, best_t))

    if not shifts:
        return labels_g.copy(), 0

    # Применяем сдвиги от конца к началу
    shifts_sorted = sorted(shifts, key=lambda x: -x[0])
    new_segments = [s.copy() for s in segments]
    for old_t, new_t in shifts_sorted:
        # Найти сегмент с end == old_t
        for i in range(len(new_segments) - 1):
            if new_segments[i][1] == old_t:
                new_segments[i][1] = new_t
                new_segments[i + 1][0] = new_t
                break

    # Проверка на пересечения
    for i in range(len(new_segments) - 1):
        if new_segments[i][1] > new_segments[i + 1][0]:
            return labels_g.copy(), 0

    refined = np.empty(n, dtype=labels_g.dtype)
    for (s, e, lab) in new_segments:
        refined[s:e] = lab
    return refined, len(shifts)


refined_labels = labels.copy()
total_shifts = 0
for gid in np.unique(gap_ids):
    mask = gap_ids == gid
    refined_g, n_sh = refine_gap(labels[mask], X[mask])
    refined_labels[mask] = refined_g
    total_shifts += n_sh
    n_trans = len(np.where(np.diff(labels[mask]) != 0)[0])
    print(f"  gap {gid}: сдвинуто {n_sh} из {n_trans} границ")

print(f"\nВсего сдвинуто: {total_shifts} границ")


# ============ 3. Сравнение ============
sep("3. СРАВНЕНИЕ")
changed = (refined_labels != labels).sum()
print(f"Изменилось точек: {changed} ({changed / len(labels) * 100:.2f}%)")

print("\nРазмеры классов (было → стало):")
for k in sorted(np.unique(labels)):
    old = (labels == k).sum()
    new = (refined_labels == k).sum()
    print(f"  class {k}: {old:>6} → {new:>6}  ({new - old:+d})")


def seg_lengths(labs, gids):
    lens = []
    for gid in np.unique(gids):
        lab = labs[gids == gid]
        run_id = np.concatenate([[0], np.cumsum(np.diff(lab) != 0)])
        for seg in np.unique(run_id):
            lens.append((run_id == seg).sum())
    return np.array(lens)


lens_before = seg_lengths(labels, gap_ids)
lens_after = seg_lengths(refined_labels, gap_ids)
print(f"\nДлины сегментов:")
print(f"  ДО:    n={len(lens_before)}, med={np.median(lens_before):.0f}, "
      f"min={lens_before.min()}, max={lens_before.max()}")
print(f"  ПОСЛЕ: n={len(lens_after)}, med={np.median(lens_after):.0f}, "
      f"min={lens_after.min()}, max={lens_after.max()}")


# ============ 4. Сохранение ============
sep("4. СОХРАНЕНИЕ МЕТОК")
out = pd.DataFrame({
    "Time": times,
    "gap_id": gap_ids,
    "label_before": labels,
    "label_after": refined_labels,
})
out.to_parquet("refined_labels.parquet")
print(f"Сохранено: refined_labels.parquet")


# ============ 5. Пересборка submission ============
sep("5. ПЕРЕСБОРКА SUBMISSION")
df_orig = pd.read_csv("hakhathon_data.csv", sep=";", encoding="utf-8-sig")
df_orig["Time"] = pd.to_datetime(df_orig["Time"], format="%d.%m.%Y %H:%M:%S", errors="raise")
df_orig = df_orig.sort_values("Time").reset_index(drop=True)
df_orig["gap_id"] = (df_orig["Time"].diff().dt.total_seconds() > 60).cumsum().fillna(0).astype(int)
df_orig["orig_idx"] = np.arange(len(df_orig))

ref_df = pd.DataFrame({"Time": times, "gap_id": gap_ids, "class": refined_labels})

sub_parts = []
for gid in sorted(df_orig["gap_id"].unique()):
    orig_g = df_orig[df_orig["gap_id"] == gid][["orig_idx", "Time"]].sort_values("Time")
    ref_g = ref_df[ref_df["gap_id"] == gid][["Time", "class"]].sort_values("Time")
    merged = pd.merge_asof(orig_g, ref_g, on="Time", direction="nearest")
    sub_parts.append(merged)

merged_all = pd.concat(sub_parts).sort_values("orig_idx").reset_index(drop=True)
if merged_all["class"].isna().any():
    merged_all["class"] = merged_all["class"].ffill().bfill()

submission = pd.DataFrame({
    "ID": df_orig["ID"].values,
    "class": merged_all["class"].astype(int).values,
})
submission = submission.sort_values("ID").reset_index(drop=True)
submission.to_csv("submission_refined.csv", index=False)
print(f"Сохранено: submission_refined.csv ({len(submission)} строк)")
print(submission["class"].value_counts().sort_index().to_string())


# ============ 6. Графики ============
sep("6. ГРАФИКИ")
fig, axes = plt.subplots(2, 1, figsize=(16, 6), sharex=True)
colors = plt.cm.tab10(np.linspace(0, 1, 10))
for ax, labs, title in [
    (axes[0], labels, "ДО уточнения"),
    (axes[1], refined_labels, "ПОСЛЕ уточнения"),
]:
    for c in sorted(np.unique(labs)):
        sub = times[labs == c]
        ax.scatter(sub, np.full_like(sub, c, dtype=float),
                   s=0.3, alpha=0.6, color=colors[c % len(colors)])
    ax.set_yticks(range(10))
    ax.set_ylabel("class")
    ax.set_title(title)
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/timeline_before_after.png", dpi=100)
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(lens_before, bins=80, alpha=0.5, label="до", color="gray")
ax.hist(lens_after, bins=80, alpha=0.5, label="после", color="steelblue")
ax.set_yscale("log")
ax.set_xlabel("длина сегмента (точек по 5 сек)")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT_DIR}/seg_lengths_before_after.png", dpi=100)
plt.close(fig)
print(f"  saved: {OUT_DIR}/*.png")

sep("ГОТОВО")