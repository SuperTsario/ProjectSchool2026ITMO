"""Сегментация без разметки. Запуск: python solution.py --help."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import QuantileTransformer
from threadpoolctl import threadpool_limits

NUM_COLS = ["Depth", "HL", "TravelingBlockPosition", "ManifoldPressure",
            "ROP", "InletFlow", "Load", "BitPosition", "WedgePosition", "Turn_rotor"]
DYNAMIC = ["Depth", "BitPosition", "TravelingBlockPosition", "Load",
           "ManifoldPressure", "InletFlow", "Turn_rotor", "ROP"]
ROLL = ["ROP", "InletFlow", "ManifoldPressure", "Load", "Turn_rotor"]
GAP_SECONDS = 60
STEP_SECONDS = 5
N_CLUSTERS = 9
MERGE_MAX_POINTS = 6  # только короткие вставки A-B-A, до 30 секунд
VAR_FLOOR = 0.01  # в квантильном пространстве [0, 1]


def load_data(path):
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df["Time"] = pd.to_datetime(df["Time"], format="%d.%m.%Y %H:%M:%S", errors="raise")
    df[NUM_COLS] = df[NUM_COLS].apply(pd.to_numeric, errors="raise")
    if df.ID.isna().any() or not df.ID.is_unique:
        raise ValueError("ID должны быть уникальными и непустыми")
    if df.Time.isna().any() or not np.isfinite(df[NUM_COLS]).all().all():
        raise ValueError("Во входных данных есть пропуски или бесконечные значения")
    return df.sort_values(["Time", "ID"]).reset_index(drop=True)


def with_gaps(df):
    out = df.copy()
    out["gap_id"] = out.Time.diff().dt.total_seconds().gt(GAP_SECONDS).cumsum()
    return out


def preprocess(df):
    """Сетка 5 секунд; каждый интервал [t, t+5с) получает одну метку."""
    parts = []
    for gid, g in with_gaps(df).groupby("gap_id", sort=True):
        grid = g.set_index("Time")[NUM_COLS].resample("5s").mean()
        # Разрывы >60 с уже отделены; заполняем только внутренние пустые корзины.
        grid = grid.interpolate(method="linear", limit_area="inside")
        if grid.isna().any().any():
            raise ValueError("Не удалось заполнить внутренние пропуски")
        grid["gap_id"] = gid
        parts.append(grid.reset_index())
    return pd.concat(parts, ignore_index=True)


def features(grid):
    """Признаки строятся только внутри участка, без календарных идентификаторов."""
    signals = grid[NUM_COLS].copy()
    # Ограничиваем крайние хвосты, не объявляя экстремумы ошибками датчиков.
    signals = signals.clip(signals.quantile(.001), signals.quantile(.999), axis=1)
    columns = {c: signals[c] for c in NUM_COLS}
    for c in DYNAMIC:
        g = signals[c].groupby(grid.gap_id)
        for lag in (1, 12):
            # В начале участка доступного прошлого нет: нулевая разность.
            columns[f"d{lag}_{c}"] = g.diff(lag).fillna(0)
    for c in ROLL:
        g = signals[c].groupby(grid.gap_id)
        for w in (12, 60):
            columns[f"mean{w}_{c}"] = g.transform(lambda x: x.rolling(w, min_periods=1).mean())
            columns[f"std{w}_{c}"] = g.transform(lambda x: x.rolling(w, min_periods=1).std(ddof=0))
    return pd.DataFrame(columns, dtype=np.float32)


def slices(gaps):
    edges = np.r_[0, np.flatnonzero(gaps[1:] != gaps[:-1]) + 1, len(gaps)]
    return [slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def runs(labels):
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return [(int(a), int(b), int(labels[a])) for a, b in zip(edges[:-1], edges[1:])]


def viterbi(log_emission, log_start, log_trans):
    """Наиболее вероятный путь для фиксированных параметров HMM."""
    n, k = log_emission.shape
    back = np.empty((n, k), dtype=np.int16)
    score = log_start + log_emission[0]
    idx = np.arange(k)
    for t in range(1, n):
        cand = score[:, None] + log_trans
        back[t] = cand.argmax(axis=0)
        score = cand[back[t], idx] + log_emission[t]
    path = np.empty(n, dtype=np.int32)
    path[-1] = score.argmax()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def hmm_smooth(x, gaps, labels):
    """Оценка параметров по KMeans, затем Витерби. EM-обучения здесь нет."""
    trans = np.full((N_CLUSTERS, N_CLUSTERS), .001)
    start = np.full(N_CLUSTERS, .001)
    for sl in slices(gaps):
        lab = labels[sl]
        start[lab[0]] += 1
        np.add.at(trans, (lab[:-1], lab[1:]), 1)
    log_trans = np.log(trans / trans.sum(axis=1, keepdims=True))
    log_start = np.log(start / start.sum())
    log_emit = np.empty((len(x), N_CLUSTERS))
    for k in range(N_CLUSTERS):
        members = x[labels == k].astype(np.float64)
        if not len(members):
            raise ValueError("KMeans не выделил девять непустых классов")
        mu = members.mean(axis=0)
        var = np.maximum(members.var(axis=0), VAR_FLOOR)
        log_emit[:, k] = -.5 * (np.log(2 * np.pi * var) + (x - mu)**2 / var).sum(axis=1)
    out = labels.copy()
    for sl in slices(gaps):
        out[sl] = viterbi(log_emit[sl], log_start, log_trans)
    return out


def merge_short(labels, gaps, max_points=MERGE_MAX_POINTS):
    """Удаляем только короткую вставку между одинаковыми состояниями A-B-A.
    Не смешиваем участки и не назначаем произвольно левого соседа.
    """
    result = labels.copy()
    for sl in slices(gaps):
        lab = labels[sl]
        seg = runs(lab)
        for i in range(1, len(seg) - 1):
            a, b, _ = seg[i]
            if (b - a <= max_points and seg[i - 1][2] == seg[i + 1][2]
                    and seg[i - 1][1] - seg[i - 1][0] > max_points
                    and seg[i + 1][1] - seg[i + 1][0] > max_points):
                result[sl.start + a:sl.start + b] = seg[i - 1][2]
    return result


def map_labels(df, grid, labels):
    original = with_gaps(df)
    original["bin"] = original.Time.dt.floor("5s")
    mapping = grid[["gap_id", "Time"]].rename(columns={"Time": "bin"}).copy()
    mapping["class"] = labels + 1
    out = original[["ID", "gap_id", "bin"]].merge(
        mapping, on=["gap_id", "bin"], how="left", validate="many_to_one")
    if out["class"].isna().any() or len(out) != len(df):
        raise ValueError("Не удалось сопоставить метки всем исходным ID")
    return out[["ID", "class"]].astype({"class": int}).sort_values("ID").reset_index(drop=True)


def run_pipeline(df, seed=42):
    grid = preprocess(df)
    feat = features(grid)
    qt = QuantileTransformer(output_distribution="uniform", n_quantiles=min(1000, len(feat)),
                             subsample=min(100000, len(feat)), random_state=seed)
    gaps = grid.gap_id.to_numpy()
    with threadpool_limits(limits=2):
        x = qt.fit_transform(feat).astype(np.float32)
        raw = KMeans(n_clusters=N_CLUSTERS, n_init=20, max_iter=500,
                     random_state=seed).fit_predict(x)
    hmm = hmm_smooth(x, gaps, raw)
    final = merge_short(hmm, gaps)
    # Не подделываем отсутствующие классы: прекращаем выполнение с объяснением.
    for name, lab in [("KMeans", raw), ("HMM", hmm), ("final", final)]:
        if len(np.unique(lab)) != N_CLUSTERS:
            raise ValueError(f"{name}: найдено {len(np.unique(lab))} классов вместо 9")
    sub = map_labels(df, grid, final)
    if sub["class"].nunique() != N_CLUSTERS:
        raise ValueError("После возврата меток исходным ID осталось меньше 9 классов")
    return grid, x, raw, hmm, final, sub


def metrics(grid, x, stages):
    # Одна и та же воспроизводимая выборка для всех стадий.
    rng = np.random.default_rng(42)
    idx = rng.choice(len(x), min(5000, len(x)), replace=False)
    rows = []
    for name, labels in stages.items():
        length = np.array([b-a for sl in slices(grid.gap_id.to_numpy())
                           for a,b,_ in runs(labels[sl])])
        with threadpool_limits(limits=2):
            sil = silhouette_score(x[idx], labels[idx])
        rows.append(dict(stage=name, silhouette=sil, segments=len(length),
                         median_points=np.median(length), median_seconds=5*np.median(length),
                         classes=len(np.unique(labels))))
    return pd.DataFrame(rows)


def profiles(df, sub):
    joined = with_gaps(df).merge(sub, on="ID", validate="one_to_one")
    gr = joined.groupby("class")
    med = gr[NUM_COLS].median()
    med.insert(0, "share_rows_pct", 100*gr.size()/len(joined))
    med.insert(0, "rows", gr.size())
    return med


def plot_results(grid, stages, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    # Никакой линии через разрывы: каждый участок отрисовывается отдельно.
    fig, ax = plt.subplots(len(stages), 1, figsize=(13, 6), sharex=True)
    for a, (name, lab) in zip(ax, stages.items()):
        for sl in slices(grid.gap_id.to_numpy()):
            a.scatter(grid.Time.iloc[sl], lab[sl]+1, c=lab[sl], cmap="tab10",
                      vmin=0, vmax=9, s=2, rasterized=True)
        a.set_ylabel(name)
        a.set_yticks(range(1,10))
        a.grid(alpha=.15)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(folder/"final_timeline.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, lab in stages.items():
        lengths = [5*(b-a) for sl in slices(grid.gap_id.to_numpy()) for a,b,_ in runs(lab[sl])]
        ax.hist(lengths, bins=np.geomspace(5, max(10, max(lengths)), 35),
                histtype="step", label=name, linewidth=1.6)
    ax.set_xscale("log")
    ax.set_xlabel("Segment length, seconds (log scale)")
    ax.set_ylabel("Number of segments")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder/"seg_lengths.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="?", default="hakhathon_data.csv")
    p.add_argument("output", nargs="?", default="submission.csv")
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    df = load_data(args.input)
    grid, x, raw, hmm, final, sub = run_pipeline(df, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.output, index=False)
    stages = {"KMeans": raw, "HMM": hmm, "final": final}
    m = metrics(grid, x, stages)
    m.to_csv(args.out_dir/"final_metrics.csv", index=False)
    profiles(df, sub).to_csv(args.out_dir/"cluster_profiles.csv")
    plot_results(grid, stages, args.out_dir)
    print(f"{len(df)} исходных строк; {len(grid)} точек сетки; {len(slices(grid.gap_id.to_numpy()))} участков")
    print(f"{x.shape[1]} признаков; {len(sub)} меток; {sub['class'].nunique()} классов")
    print(m.to_string(index=False))


if __name__ == "__main__":
    main()
