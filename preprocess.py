"""
Предобработка и feature engineering для задачи сегментации буровой установки.

ВХОД: data.csv (разделитель ';', формат времени DD.MM.YYYY H:MM:SS)

ВЫХОД:
  1. features_5s.parquet    — 5-сек равномерная сетка + ~100 признаков.
                              На ней обучаем кластеризацию.
  2. original_meta.parquet  — исходные ID + Time + gap_id.
                              Нужен, чтобы после кластеризации
                              сопоставить метки с исходными ID.

ЛОГИКА:
  - Ресемпл на 5-сек сетку внутри каждого gap_id.
    (13 501 точек с 1-сек шагом сжимаются до ~2 700 строк,
     это потеря <1.5% данных, но окна rolling становятся однородными.)
  - Пропуски: линейная интерполяция коротких (≤20 точек = 100 сек).
  - Winsorize по 0.1/99.9% для непрерывных.
  - Feature engineering: диффы, rolling mean/std/min/max, отношения, флаги,
    time_since_change, one-hot gap_id, is_high_res.
  - RobustScaler для непрерывных, флаги (0/1) не масштабируются.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

# ============================================================================
# КОНСТАНТЫ
# ============================================================================
PATH = r"F:\GPNhackhaton\hakhathon_data.csv"
OUT_FEAT = "features_5s.parquet"
OUT_META = "original_meta.parquet"

RESAMPLE = "5S"           # целевая сетка
MAX_INTERP_POINTS = 20    # 20 × 5 сек = 100 сек
HIGH_RES_START = pd.Timestamp("2026-05-11 08:11:24")
HIGH_RES_END = pd.Timestamp("2026-05-11 12:00:00")

NUM_COLS = ["Depth", "HL", "TravelingBlockPosition", "ManifoldPressure",
            "ROP", "InletFlow", "Load", "BitPosition", "WedgePosition", "Turn_rotor"]

DIFF_COLS = ["Depth", "BitPosition", "TravelingBlockPosition", "Load",
             "ManifoldPressure", "ROP", "InletFlow", "Turn_rotor", "HL"]

ROLL_COLS = ["ROP", "InletFlow", "ManifoldPressure", "Load", "Turn_rotor",
             "HL", "BitPosition", "TravelingBlockPosition", "Depth"]

ROLL_MINMAX_COLS = ["ROP", "ManifoldPressure"]  # только для этих двух

WINS_COLS = ["HL", "TravelingBlockPosition", "ManifoldPressure", "ROP",
             "InletFlow", "Load", "WedgePosition", "Turn_rotor"]


def sep(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ============================================================================
# 1. ЗАГРУЗКА
# ============================================================================
sep("1. ЗАГРУЗКА И ПАРСИНГ")
df = pd.read_csv(PATH, sep=";", encoding="utf-8-sig")
df["Time"] = pd.to_datetime(df["Time"], format="%d.%m.%Y %H:%M:%S", errors="raise")
for c in NUM_COLS:
    df[c] = pd.to_numeric(df[c], errors="raise")
df = df.sort_values("Time").reset_index(drop=True)
print(f"Строк: {len(df)}, диапазон: {df['Time'].min()} — {df['Time'].max()}")

# ============================================================================
# 2. GAP_ID
# ============================================================================
sep("2. GAP_ID (разрывы > 60 сек)")
dt_sec = df["Time"].diff().dt.total_seconds()
df["gap_id"] = (dt_sec > 60).cumsum().fillna(0).astype(int)
print(f"Gap_id распределение: {df['gap_id'].value_counts().sort_index().to_dict()}")

# Сохраняем оригинальные метаданные для маппинга обратно
df[["ID", "Time", "gap_id"]].to_parquet(OUT_META)
print(f"Сохранено: {OUT_META}")

# ============================================================================
# 3. РЕСЕМПЛ НА 5-СЕК
# ============================================================================
sep("3. РЕСЕМПЛ НА 5-СЕК")
resampled_parts = []
for gid, g in df.groupby("gap_id", sort=True):
    gr = g.set_index("Time")[NUM_COLS].resample(RESAMPLE).mean()
    gr["gap_id"] = gid
    resampled_parts.append(gr)

df5 = pd.concat(resampled_parts).reset_index()
df5 = df5[["Time", "gap_id"] + NUM_COLS]
print(f"Было строк: {len(df)}, стало: {len(df5)} "
      f"(сжатие {len(df5) / len(df):.2f}x)")

# ============================================================================
# 4. ПРОПУСКИ ПОСЛЕ РЕСЕМПЛА
# ============================================================================
sep("4. ПРОПУСКИ ПОСЛЕ РЕСЕМПЛА")
na_before = df5[NUM_COLS].isna().sum()
print("NaN до интерполяции:")
print(na_before[na_before > 0].to_string() if na_before.sum() > 0 else "  нет")

# Интерполяция внутри gap_id
for c in NUM_COLS:
    df5[c] = df5.groupby("gap_id")[c].transform(
        lambda x: x.interpolate(method="linear", limit=MAX_INTERP_POINTS,
                                limit_direction="both")
    )

na_after = df5[NUM_COLS].isna().sum()
print("\nNaN после интерполяции:")
print(na_after[na_after > 0].to_string() if na_after.sum() > 0 else "  нет")

# ============================================================================
# 5. WINSORIZE
# ============================================================================
sep("5. WINSORIZE (0.1% / 99.9%)")
for c in WINS_COLS:
    lo, hi = df5[c].quantile(0.001), df5[c].quantile(0.999)
    n_clipped = ((df5[c] < lo) | (df5[c] > hi)).sum()
    df5[c] = df5[c].clip(lo, hi)
    print(f"  {c}: [{lo:.3f}, {hi:.3f}], клипнуто {n_clipped} точек")

# ============================================================================
# 6. FEATURE ENGINEERING
# ============================================================================
sep("6. FEATURE ENGINEERING")
feat = df5.copy()
g = feat.groupby("gap_id")

# --- 6.1 Сырые значения ---
for c in NUM_COLS:
    feat[f"raw_{c}"] = feat[c]
print(f"  raw_*: {len(NUM_COLS)}")

# --- 6.2 Диффы (1 шаг = 5 сек, 12 шагов = 1 мин, 60 шагов = 5 мин) ---
for c in DIFF_COLS:
    gg = feat.groupby("gap_id")[c]
    feat[f"d1_{c}"] = gg.diff(1)
    feat[f"d12_{c}"] = gg.diff(12)
    feat[f"d60_{c}"] = gg.diff(60)
print(f"  d1/d12/d60_*: {len(DIFF_COLS) * 3}")

# --- 6.3 Rolling mean/std ---
for c in ROLL_COLS:
    for w, tag in [(12, "1m"), (60, "5m")]:
        gg = feat.groupby("gap_id")[c]
        feat[f"rmean_{tag}_{c}"] = gg.transform(
            lambda x: x.rolling(w, min_periods=max(2, w // 2)).mean()
        )
        feat[f"rstd_{tag}_{c}"] = gg.transform(
            lambda x: x.rolling(w, min_periods=max(2, w // 2)).std()
        )
print(f"  rmean/rstd_*: {len(ROLL_COLS) * 2 * 2}")

# --- 6.4 Rolling min/max для пиковых признаков ---
for c in ROLL_MINMAX_COLS:
    for w, tag in [(12, "1m"), (60, "5m")]:
        gg = feat.groupby("gap_id")[c]
        feat[f"rmin_{tag}_{c}"] = gg.transform(
            lambda x: x.rolling(w, min_periods=max(2, w // 2)).min()
        )
        feat[f"rmax_{tag}_{c}"] = gg.transform(
            lambda x: x.rolling(w, min_periods=max(2, w // 2)).max()
        )
print(f"  rmin/rmax_*: {len(ROLL_MINMAX_COLS) * 2 * 2}")

# --- 6.5 Отношения ---
eps = 1e-6
feat["ratio_ROP_Flow"] = feat["ROP"] / (feat["InletFlow"] + eps)
feat["ratio_Load_Depth"] = feat["Load"] / (feat["Depth"] + eps)
feat["ratio_Pressure_Flow"] = feat["ManifoldPressure"] / (feat["InletFlow"] + eps)
feat["bit_above_bottom"] = feat["BitPosition"] - feat["Depth"]
print(f"  ratio_* + bit_above_bottom: 4")

# --- 6.6 Флаги (пороги по EDA) ---
feat["rotor_on"] = (feat["Turn_rotor"] > 5).astype(int)
feat["flow_on"] = (feat["InletFlow"] > 1).astype(int)
feat["bit_on_bottom"] = (feat["BitPosition"] < 100).astype(int)
feat["wedge_open"] = (feat["WedgePosition"] > 0.5).astype(int)
feat["rop_high"] = (feat["ROP"] > 5).astype(int)
feat["pressure_high"] = (feat["ManifoldPressure"] > 5).astype(int)
FLAGS = ["rotor_on", "flow_on", "bit_on_bottom", "wedge_open", "rop_high", "pressure_high"]
print(f"  flags: {len(FLAGS)}")

# --- 6.7 Time since change для флагов ---
def tsc(s):
    return s.groupby((s != s.shift()).cumsum()).cumcount()

for f in FLAGS:
    feat[f"tsc_{f}"] = feat.groupby("gap_id")[f].transform(tsc)
print(f"  tsc_*: {len(FLAGS)}")

# --- 6.8 Контекст ---
t0 = feat["Time"].min()
feat["time_from_start_h"] = (feat["Time"] - t0).dt.total_seconds() / 3600
feat["is_high_res"] = (
    (feat["Time"] >= HIGH_RES_START) & (feat["Time"] <= HIGH_RES_END)
).astype(int)
print(f"  time_from_start_h: 1, is_high_res: {feat['is_high_res'].sum()} точек = 1")

# --- 6.9 One-hot gap_id ---
for gid in sorted(feat["gap_id"].unique()):
    feat[f"gap_{gid}"] = (feat["gap_id"] == gid).astype(int)
print(f"  gap_* one-hot: {feat['gap_id'].nunique()}")

# ============================================================================
# 7. МАСШТАБИРОВАНИЕ
# ============================================================================
sep("7. МАСШТАБИРОВАНИЕ (RobustScaler)")
META = ["Time", "gap_id", "is_high_res"] + [f"gap_{g}" for g in feat["gap_id"].unique()] + FLAGS

SCALE_COLS = [c for c in feat.columns
              if c not in META
              and feat[c].dtype in ("float64", "float32", "int64", "int32")
              and feat[c].nunique() > 2]

print(f"К масштабированию: {len(SCALE_COLS)}")
print(f"Не масштабируем (флаги/one-hot/служебные): {len(META)}")

feat[SCALE_COLS] = feat[SCALE_COLS].astype("float32")
scaler = RobustScaler()
feat[SCALE_COLS] = scaler.fit_transform(feat[SCALE_COLS]).astype("float32")

# Чистим inf, которые могли появиться из отношений
feat = feat.replace([np.inf, -np.inf], np.nan)

# ============================================================================
# 8. ДИАГНОСТИКА
# ============================================================================
sep("8. ДИАГНОСТИКА")
print(f"Итоговая форма: {feat.shape}")
print(f"Всего NaN: {int(feat.isna().sum().sum())}")
print(f"Колонок с NaN: {int((feat.isna().sum() > 0).sum())}")
if feat.isna().sum().sum() > 0:
    print("\nТоп-10 колонок с NaN:")
    print(feat.isna().sum().sort_values(ascending=False).head(10).to_string())

print("\nФорма по gap_id:")
print(feat.groupby("gap_id").agg(
    n=("Time", "size"),
    t_start=("Time", "min"),
    t_end=("Time", "max"),
).to_string())

print("\nДоля активных флагов:")
for f in FLAGS:
    print(f"  {f}: {feat[f].mean():.3f}")

print(f"\nis_high_res: {feat['is_high_res'].sum()} точек "
      f"({feat['is_high_res'].mean() * 100:.2f}%)")

# ============================================================================
# 9. СОХРАНЕНИЕ
# ============================================================================
sep("9. СОХРАНЕНИЕ")
feat.to_parquet(OUT_FEAT)
print(f"Сохранено: {OUT_FEAT}")
print(f"  строк: {feat.shape[0]}, колонок: {feat.shape[1]}")
print(f"  размер файла: ~{feat.memory_usage(deep=True).sum() / 1e6:.1f} MB в памяти")

sep("ГОТОВО")
print(f"Следующий шаг: кластеризация на {OUT_FEAT}")
print(f"После получения меток — маппинг обратно на исходные ID через {OUT_META}")