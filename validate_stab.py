"""Устойчивость полного алгоритма к seed, без эталонных меток."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from solution import load_data, run_pipeline

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="?", default="hakhathon_data.csv")
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    args = p.parse_args()
    df = load_data(args.input)
    seeds = [42, 1, 7, 123, 2024]
    labels = [run_pipeline(df, seed)[-1]["class"].to_numpy() for seed in seeds]
    matrix = np.array([[adjusted_rand_score(a,b) for b in labels] for a in labels])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(matrix, index=seeds, columns=seeds).to_csv(args.out_dir/"stability_ari_matrix.csv")
    pairs = matrix[np.triu_indices(len(seeds), k=1)]
    print(f"ARI между запусками: min={pairs.min():.4f}, mean={pairs.mean():.4f}")

if __name__ == "__main__":
    main()
