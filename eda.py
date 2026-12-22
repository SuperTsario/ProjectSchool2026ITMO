"""Короткий воспроизводимый EDA исходных данных."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from solution import load_data, with_gaps, NUM_COLS

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", nargs="?", default="hakhathon_data.csv")
    p.add_argument("--out-dir", type=Path, default=Path("results/eda"))
    args = p.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    df = with_gaps(load_data(args.input))
    dt = df.Time.diff().dt.total_seconds()
    print(f"Строк: {len(df)}; уникальных ID: {df.ID.nunique()}; повторных Time: {df.Time.duplicated().sum()}")
    print(f"Период: {df.Time.min()} — {df.Time.max()}; пропусков: {df[NUM_COLS].isna().sum().sum()}")
    print(f"Медианный шаг: {dt.median()} с; интервалы 1 с: {(dt==1).sum()}; разрывы >60 с: {(dt>60).sum()}, максимум: {dt.max()/3600:.2f} ч")
    print(df[NUM_COLS].describe().T.to_string())
    print("Доля нулей:", (df[NUM_COLS]==0).mean().to_dict())
    print("Модальное ROP:", df.ROP.value_counts(normalize=True).head(1).to_dict())

    fig, ax = plt.subplots(figsize=(10,4))
    for gid,g in df.groupby("gap_id"):
        ax.plot([g.Time.min(), g.Time.max()], [gid+1,gid+1], lw=6, solid_capstyle="butt")
    ax.set_yticks(range(1,df.gap_id.nunique()+1))
    ax.set_ylabel("Участок")
    ax.set_title("Участки записи (разрывы > 60 с)")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out/"time_series_overview.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2,5, figsize=(15,6))
    for c, ax in zip(NUM_COLS,axes.flat):
        ax.hist(df[c], bins=70, color="#4285f4")
        ax.set_title(c, fontsize=10)
        ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(out/"feature_distributions.png", dpi=160)
    plt.close(fig)

    corr = df[NUM_COLS].corr(method="spearman")
    corr.to_csv(out/"spearman.csv")
    fig, ax = plt.subplots(figsize=(9,8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1,vmax=1)
    ax.set_xticks(range(len(NUM_COLS)), NUM_COLS, rotation=65, ha="right", fontsize=9)
    ax.set_yticks(range(len(NUM_COLS)), NUM_COLS, fontsize=9)
    for i in range(len(NUM_COLS)):
        for j in range(len(NUM_COLS)):
            v = corr.iloc[i,j]
            ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=8,
                    color="white" if abs(v)>.7 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out/"corr_heatmap.png", dpi=160)
    plt.close(fig)

    counts = df.groupby([df.Time.dt.date,df.Time.dt.hour]).size().unstack(fill_value=0).reindex(columns=range(24),fill_value=0)
    fig, ax = plt.subplots(figsize=(10,4))
    im = ax.imshow(counts,aspect="auto",cmap="viridis")
    ax.set_xticks(range(24))
    ax.set_yticks(range(len(counts)), [str(x) for x in counts.index])
    ax.set_xlabel("Час суток")
    fig.colorbar(im,ax=ax,label="Число записей")
    fig.tight_layout()
    fig.savefig(out/"heatmap_day_hour.png",dpi=160)
    plt.close(fig)

if __name__ == "__main__":
    main()
