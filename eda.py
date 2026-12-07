import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

# ----------------------------------------------------------------------------
PATH = sys.argv[1] if len(sys.argv) > 1 else "data.csv"
OUT = "eda_plots"
os.makedirs(OUT, exist_ok=True)

NUM_COLS = ["Depth", "HL", "TravelingBlockPosition", "ManifoldPressure",
            "ROP", "InletFlow", "Load", "BitPosition", "WedgePosition", "Turn_rotor"]


def sep(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ============================================================================
# 1. ЗАГРУЗКА И БАЗОВЫЕ ПРОВЕРКИ
# ============================================================================
sep("1. ЗАГРУЗКА И БАЗОВЫЕ ПРОВЕРКИ")

df = pd.read_csv(PATH, sep=";", encoding="utf-8-sig")
print("Сырые колонки:", list(df.columns))
print("Сырая форма:", df.shape)

# Явный формат — критично, чтобы не перепутать DD.MM с MM.DD
df["Time"] = pd.to_datetime(df["Time"], format="%d.%m.%Y %H:%M:%S", errors="raise")
for c in NUM_COLS:
    df[c] = pd.to_numeric(df[c], errors="raise")

df = df.sort_values("Time").reset_index(drop=True)

print("\ndtypes после конверсии:")
print(df.dtypes.to_string())
print(f"\nСтрок: {len(df)}")
print(f"Полных дубликатов: {df.duplicated().sum()}")
print(f"Дубликатов ID: {df['ID'].duplicated().sum()}")
print(f"NaT в Time: {df['Time'].isna().sum()}")
print(f"Time монотонно возрастает: {df['Time'].is_monotonic_increasing}")
print(f"Диапазон: {df['Time'].min()} — {df['Time'].max()}")
print(f"Длительность: {df['Time'].max() - df['Time'].min()}")

# ============================================================================
# 2. ПРОПУСКИ
# ============================================================================
sep("2. ПРОПУСКИ")
na = df.isna().sum()
na = na[na > 0].sort_values(ascending=False)
if len(na) == 0:
    print("Пропусков нет.")
else:
    print(na)
    print("\nДоля:")
    print((na / len(df) * 100).round(3).astype(str) + " %")

# ============================================================================
# 3. ОПИСАТЕЛЬНЫЕ СТАТИСТИКИ
# ============================================================================
sep("3. ОПИСАТЕЛЬНЫЕ СТАТИСТИКИ")
desc = df[NUM_COLS].describe(
    percentiles=[0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]
).T
print(desc.round(4).to_string())

print("\nДоля нулей / отрицательных / уникальных:")
extra = pd.DataFrame({
    "n_unique": df[NUM_COLS].nunique(),
    "zero_share": (df[NUM_COLS] == 0).mean().round(4),
    "neg_share": (df[NUM_COLS] < 0).mean().round(4),
})
print(extra.to_string())

# ============================================================================
# 4. ВРЕМЕННАЯ СТРУКТУРА
# ============================================================================
sep("4. ВРЕМЕННАЯ СТРУКТУРА: ШАГ И РАЗРЫВЫ")

dt_sec = df["Time"].diff().dt.total_seconds()
print("Шаг (сек), описание:")
print(dt_sec.describe(percentiles=[0.01, 0.5, 0.95, 0.99, 0.999]).round(3).to_string())

print("\nТоп-10 шагов:")
print(dt_sec.value_counts().head(10).to_string())

# gap_id по разрывам > 60 сек
gap_breaks = dt_sec > 60
df["gap_id"] = gap_breaks.cumsum()

print(f"\nРазрывов > 60 сек: {gap_breaks.sum()}")
print(f"gap_id (число сегментов): {df['gap_id'].nunique()}")

if gap_breaks.sum() > 0:
    print("\nДетали разрывов:")
    for idx in df.index[gap_breaks]:
        t_before = df.loc[idx - 1, "Time"]
        t_after = df.loc[idx, "Time"]
        length = (t_after - t_before).total_seconds()
        print(f"  idx={idx}: {length:.0f} сек ({length / 3600:.2f} ч), "
              f"до {t_before}, после {t_after}")

print("\nСтрок по gap_id:")
for gid, g in df.groupby("gap_id"):
    print(f"  gap={gid}: {len(g):>6} строк, "
          f"{g['Time'].min()} — {g['Time'].max()}, "
          f"длит. {g['Time'].max() - g['Time'].min()}")

# ============================================================================
# 5. РАСПРЕДЕЛЕНИЕ ПО ДНЯМ И ЧАСАМ
# ============================================================================
sep("5. РАСПРЕДЕЛЕНИЕ ПО ДНЯМ И ЧАСАМ")
df["date"] = df["Time"].dt.date
df["hour"] = df["Time"].dt.hour

print("Строк по дням:")
print(df["date"].value_counts().sort_index().to_string())

print("\nСтрок по часам (суммарно по всем дням):")
print(df["hour"].value_counts().sort_index().to_string())

pivot = df.pivot_table(index="date", columns="hour", values="ID",
                       aggfunc="count", fill_value=0)
print("\nСтрок по (день × час):")
print(pivot.to_string())

# Heatmap
fig, ax = plt.subplots(figsize=(14, 4))
im = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels([str(x) for x in pivot.index])
ax.set_xticks(range(24))
ax.set_xlabel("hour")
ax.set_title("Плотность строк по (день × час)")
fig.colorbar(im, ax=ax, label="строк")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "heatmap_day_hour.png"), dpi=110)
plt.close(fig)
print("\n  saved: heatmap_day_hour.png")

# ============================================================================
# 6. СОБЫТИЯ С ШАГОМ 1 СЕК
# ============================================================================
sep("6. ШАГ 1 СЕК — ГДЕ ДЕТАЛЬНОЕ ЛОГИРОВАНИЕ")
one_sec = df[dt_sec == 1].copy()
print(f"Всего 1-сек шагов: {len(one_sec)}")
if len(one_sec) > 0:
    print("\nПо дням и часам:")
    print(one_sec.groupby(["date", "hour"]).size().to_string())

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.scatter(one_sec["Time"], np.ones(len(one_sec)), s=2, alpha=0.6)
    ax.set_yticks([])
    ax.set_title("Где встречаются 1-сек шаги")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "one_sec_events.png"), dpi=110)
    plt.close(fig)
    print("  saved: one_sec_events.png")

# ============================================================================
# 7. СНИМКИ ВОКРУГ РАЗРЫВОВ
# ============================================================================
sep("7. СНИМКИ ВОКРУГ РАЗРЫВОВ")
for idx in df.index[gap_breaks]:
    t_before = df.loc[idx - 1, "Time"]
    t_after = df.loc[idx, "Time"]
    length = (t_after - t_before).total_seconds()
    print(f"\n--- idx={idx}: разрыв {length:.0f} сек ({length / 3600:.2f} ч) ---")
    lo = max(0, idx - 3)
    hi = min(len(df), idx + 4)
    print(df.loc[lo:hi - 1, ["ID", "Time"] + NUM_COLS].to_string())

# ============================================================================
# 8. РАСПРЕДЕЛЕНИЯ И ГИСТОГРАММЫ
# ============================================================================
sep("8. РАСПРЕДЕЛЕНИЯ И ГИСТОГРАММЫ")
for c in NUM_COLS:
    fig, ax = plt.subplots(figsize=(9, 3))
    vals = df[c].dropna()
    if vals.nunique() <= 20:
        vc = vals.value_counts().sort_index()
        ax.bar(vc.index.astype(str), vc.values)
    else:
        ax.hist(vals, bins=100)
    ax.set_yscale("log")
    ax.set_title(f"{c} (log scale)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"hist_{c}.png"), dpi=100)
    plt.close(fig)
print("  saved: hist_*.png (10 файлов)")

# ============================================================================
# 9. КОРРЕЛЯЦИИ
# ============================================================================
sep("9. КОРРЕЛЯЦИИ (Spearman)")
corr = df[NUM_COLS].corr(method="spearman")
print(corr.round(3).to_string())

print("\nПары с |corr| > 0.7:")
for i, c1 in enumerate(NUM_COLS):
    for c2 in NUM_COLS[i + 1:]:
        v = corr.loc[c1, c2]
        if abs(v) > 0.7:
            print(f"  {c1} — {c2}: {v:.3f}")

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "corr_heatmap.png"), dpi=110)
plt.close(fig)
print("  saved: corr_heatmap.png")

# ============================================================================
# 10. БИНАРНЫЕ ФЛАГИ И КОМБИНАЦИИ
# ============================================================================
sep("10. БИНАРНЫЕ ФЛАГИ И КОМБИНАЦИИ")
# Сырые распределения ключевых признаков
for c in ["WedgePosition", "Turn_rotor", "InletFlow", "ROP", "BitPosition", "ManifoldPressure"]:
    vc = df[c].value_counts().head(5)
    print(f"\n{c} — топ-5 значений:")
    print(vc.to_string())

# Пороговые флаги
df["rotor_on"] = (df["Turn_rotor"] > 5).astype(int)
df["flow_on"] = (df["InletFlow"] > 1).astype(int)
df["bit_on_bottom"] = (df["BitPosition"] < 100).astype(int)
df["wedge_open"] = (df["WedgePosition"] > 0.5).astype(int)
df["rop_high"] = (df["ROP"] > 5).astype(int)
df["pressure_high"] = (df["ManifoldPressure"] > 5).astype(int)

FLAGS = ["rotor_on", "flow_on", "bit_on_bottom", "wedge_open",
         "rop_high", "pressure_high"]

print("\nДоля активных флагов:")
for f in FLAGS:
    print(f"  {f}: {df[f].mean():.3f}")

print("\nКомбинации флагов (топ-20):")
df["combo"] = df[FLAGS].astype(str).agg("".join, axis=1)
combo_counts = df["combo"].value_counts()
print(combo_counts.head(20).to_string())
print(f"\nВсего комбинаций: {len(combo_counts)}")

# ============================================================================
# 11. RUN-LENGTHS ПО gap_id
# ============================================================================
sep("11. RUN-LENGTHS (внутри gap_id, без пересечения разрывов)")


def run_lengths_within_gap(df, col):
    parts = []
    for gid, g in df.groupby("gap_id"):
        s = g[col].reset_index(drop=True)
        run_id = (s != s.shift()).cumsum()
        part = s.groupby(run_id).agg(val=("first"), length=("size"))
        part["gap_id"] = gid
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


print("\nДлины участков для каждого флага (в точках):")
for f in FLAGS:
    rl = run_lengths_within_gap(df, f)
    print(f"\n--- {f} ---")
    for val in sorted(rl["val"].unique()):
        sub = rl[rl["val"] == val]["length"]
        print(f"  val={val}: n={len(sub)}, med={sub.median():.0f}, "
              f"mean={sub.mean():.0f}, p90={sub.quantile(0.9):.0f}, max={sub.max()}")

print("\nДлины участков по комбинациям (только >0.5% точек):")
rl_combo = run_lengths_within_gap(df, "combo")
for combo_val, group in rl_combo.groupby("val"):
    n_points = group["length"].sum()
    share = n_points / len(df)
    if share > 0.005:
        print(f"  {combo_val}: точек={n_points} ({share * 100:.1f}%), "
              f"участков={len(group)}, med={group['length'].median():.0f}, "
              f"max={group['length'].max()}")

# Гистограмма длин всех участков
all_rl = run_lengths_within_gap(df, "combo")["length"]
fig, ax = plt.subplots(figsize=(9, 3))
ax.hist(all_rl, bins=100)
ax.set_yscale("log")
ax.set_xlabel("длина участка (точек по 5 сек)")
ax.set_title("Распределение длин непрерывных участков по combo")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "runlength_hist.png"), dpi=110)
plt.close(fig)
print("  saved: runlength_hist.png")

# ============================================================================
# 12. ЧАСТЫЕ ПЕРЕХОДЫ МЕЖДУ СОСТОЯНИЯМИ
# ============================================================================
sep("12. ЧАСТЫЕ ПЕРЕХОДЫ (from -> to) между combo")
df["combo_prev"] = df.groupby("gap_id")["combo"].shift(1)
trans = (df[df["combo"] != df["combo_prev"]]
         .groupby(["combo_prev", "combo"]).size()
         .sort_values(ascending=False))
print("Топ-20 переходов:")
print(trans.head(20).to_string())

# ============================================================================
# 13. СРЕДНИЕ ПРОФИЛИ ПО ЧАСАМ
# ============================================================================
sep("13. СРЕДНИЕ ПРОФИЛИ ПО ЧАСАМ")
hour_profile = df.groupby("hour")[NUM_COLS].mean()
print(hour_profile.round(3).to_string())

fig, axes = plt.subplots(5, 2, figsize=(14, 10))
for ax, c in zip(axes.flat, NUM_COLS):
    ax.plot(hour_profile.index, hour_profile[c], marker="o")
    ax.set_title(f"{c} (mean по часам)", fontsize=10)
    ax.set_xlabel("hour")
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "hour_profiles.png"), dpi=110)
plt.close(fig)
print("  saved: hour_profiles.png")

# ============================================================================
# 14. ГРАФИКИ ВРЕМЕННЫХ РЯДОВ
# ============================================================================
sep("14. ГРАФИКИ ВРЕМЕННЫХ РЯДОВ")

# Полные графики (с отметками разрывов)
for c in NUM_COLS:
    fig, ax = plt.subplots(figsize=(14, 2.5))
    ax.plot(df["Time"], df[c], linewidth=0.2, color="steelblue")
    for idx in df.index[gap_breaks]:
        ax.axvline(df.loc[idx, "Time"], color="red", linestyle="--", alpha=0.5)
    ax.set_title(c)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"ts_{c}.png"), dpi=100)
    plt.close(fig)
print("  saved: ts_*.png (10 файлов)")

# Графики по дням (один день = один PNG со всеми признаками)
for day, gdf in df.groupby("date"):
    fig, axes = plt.subplots(len(NUM_COLS), 1, figsize=(14, 2.0 * len(NUM_COLS)))
    for ax, c in zip(axes, NUM_COLS):
        ax.plot(gdf["Time"], gdf[c], linewidth=0.5, color="steelblue")
        ax.set_title(f"{c} — {day}", fontsize=9)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"day_{day}.png"), dpi=80)
    plt.close(fig)
print(f"  saved: day_*.png ({df['date'].nunique()} файлов)")

# ============================================================================
# 15. СВОДКА
# ============================================================================
sep("СВОДКА")
summary = {
    "Строк": len(df),
    "Диапазон": f"{df['Time'].min()} — {df['Time'].max()}",
    "Длительность": str(df["Time"].max() - df["Time"].min()),
    "Дней": df["date"].nunique(),
    "Медианный шаг, сек": float(dt_sec.median()),
    "gap_id (сегментов)": int(df["gap_id"].nunique()),
    "Разрывов > 60 сек": int(gap_breaks.sum()),
    "1-сек шагов": int((dt_sec == 1).sum()),
    "Комбинаций флагов": int(len(combo_counts)),
    "Пропусков": int(df[NUM_COLS].isna().sum().sum()),
    "Графиков сохранено": OUT + "/",
}
for k, v in summary.items():
    print(f"  {k}: {v}")
print()