"""Проверка устойчивости к объёму данных (не независимый тест качества)."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from solution import load_data, with_gaps, run_pipeline, map_labels

def subset_blocks(df, target=65000):
    if not 60000 <= target <= len(df):
        raise ValueError("Для этого эксперимента нужно 60 000+ исходных строк")
    blocks = []
    for _, g in with_gaps(df).groupby("gap_id"):
        count = min(len(g), max(1, round(target * len(g)/len(df))))
        start = (len(g)-count)//2
        blocks.append(g.iloc[start:start+count].drop(columns="gap_id"))
    out = pd.concat(blocks, ignore_index=True)
    if len(out) < 60000:
        raise ValueError("Подвыборка меньше 60 000 строк")
    return out

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="?", default="hakhathon_data.csv")
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    args = p.parse_args()
    df = load_data(args.input)
    part = subset_blocks(df)
    full = run_pipeline(df)
    small = run_pipeline(part)
    rows = []
    for name, position in [("KMeans", 2), ("final", 4)]:
        a = map_labels(df, full[0], full[position])
        b = map_labels(part, small[0], small[position])
        common = a.merge(b, on="ID", validate="one_to_one", suffixes=("_full","_subset"))
        rows.append(dict(stage=name, rows=len(common),
                         ari=adjusted_rand_score(common.class_full, common.class_subset)))
    result = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out_dir/"subset_stability.csv", index=False)
    print(result.to_string(index=False))

if __name__ == "__main__":
    main()
