# -*- coding: utf-8 -*-
"""
对每个「交易日 × 到期月」的截面拟合 SVI

流程：
    1. 读 panel_iv.parquet（已含 IV）
    2. 只取虚值期权（K<F 用认沽，K>F 用认购）
    3. 每个截面用 src.svi.fit 拟合 5 个参数
    4. 检查 butterfly 无套利
    5. 保存参数，并画最后一天的拟合效果

运行：python scripts/fit_surface.py
"""

import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src import svi

PANEL_IV = os.path.join(ROOT, "data", "processed", "panel_iv.parquet")
OUT = os.path.join(ROOT, "data", "processed", "svi_params.parquet")

K_RANGE = 0.10       # 拟合窗口：只用 |k| <= 0.10 的流动性区间
                     # 实测 |k| 到 0.15 时，远端点（陈旧报价、IV 噪声）
                     # 会把曲线拽出无套利区域；收到 0.10 后违例大幅下降
IV_RANGE = (0.01, 1.5)
MIN_PTS = 6          # 少于 6 个点的截面不拟合


def otm_mask(kind, k):
    """虚值掩码：K<F 用认沽，K>F 用认购。"""
    return ((kind == "认沽") & (k < 0)) | ((kind == "认购") & (k > 0))


def main():
    if not os.path.exists(PANEL_IV):
        print(f"找不到 {PANEL_IV}")
        sys.exit(1)

    df = pd.read_parquet(PANEL_IV)

    # 清洗
    df = df[df["IV"].notna()
            & df["IV"].between(*IV_RANGE)
            & df["k"].abs().lt(K_RANGE)
            & (df["成交量"] >= 1)].copy()
    df = df[otm_mask(df["类型"].values, df["k"].values)]
    print(f"可用于拟合的点：{len(df):,}  "
          f"（{df['日期'].nunique()} 天 × {df['到期日'].nunique()} 个到期月）")

    # ---- 逐截面拟合 ----
    rows = []
    groups = list(df.groupby(["日期", "到期日"], sort=True))
    for (date, expiry), g in groups:
        if len(g) < MIN_PTS:
            continue
        T = float(g["T"].iloc[0])
        params, rmse, status = svi.fit(g["k"].values, g["IV"].values, T)
        if params is None:
            continue

        k_grid = np.linspace(-K_RANGE, K_RANGE, 101)
        g_min = float(svi.butterfly_g(k_grid, params).min())

        rows.append({
            "日期": date, "到期日": expiry, "T": T,
            "n_points": len(g), "F": float(g["F"].iloc[0]),
            "a": params[0], "b": params[1], "rho": params[2],
            "m": params[3], "sigma": params[4],
            "rmse_vol_point": rmse,
            "butterfly_min": g_min,
            "status": status,
        })

    res = pd.DataFrame(rows)
    res.to_parquet(OUT, index=False)

    # ---- 诊断 ----
    print(f"\n拟合成功 {len(res)} / {len(groups)} 个截面")
    print(f"\n拟合误差（波动率点）:")
    print(f"  中位数 {res['rmse_vol_point'].median():.4f}")
    print(f"  均值   {res['rmse_vol_point'].mean():.4f}")
    print(f"  90 分位 {res['rmse_vol_point'].quantile(0.9):.4f}")
    print(f"  最大   {res['rmse_vol_point'].max():.4f}")

    print("\n截面状态分布（clean / constrained 都是可用的）:")
    for k_, v_ in res["status"].value_counts().items():
        print(f"  {k_:<12} {v_:>4}  ({v_ / len(res):.1%})")
    n_ok = int(res["status"].isin(["clean", "constrained"]).sum())
    print(f"  可用合计     {n_ok:>4}  ({n_ok / len(res):.1%})")

    print(f"\n按到期月的拟合误差中位数:")
    t = res.groupby("到期日").agg(
        截面数=("T", "count"),
        误差中位=("rmse_vol_point", "median"),
        有违例=("butterfly_min", lambda s: int((s < 0).sum())),
        可用数=("status", lambda s: int(s.isin(["clean", "constrained"]).sum())),
    )
    print(t.to_string())

    # ---- 画最后一天的拟合效果 ----
    last = res["日期"].max()
    day = res[res["日期"] == last]
    expiries = sorted(day["到期日"].unique())
    if len(expiries):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        axes = axes.ravel()
        mkt = df[df["日期"] == last]

        for i, exp in enumerate(expiries[:4]):
            ax = axes[i]
            row = day[day["到期日"] == exp].iloc[0]
            params = row[["a", "b", "rho", "m", "sigma"]].values.astype(float)
            g = mkt[mkt["到期日"] == exp]

            ax.plot(g["k"], g["IV"] * 100, "o", ms=5, color="tab:blue",
                    label=f"市场（{len(g)} 点）")
            kg = np.linspace(g["k"].min(), g["k"].max(), 200)
            ax.plot(kg, svi.iv_from_params(kg, params, row["T"]) * 100,
                    "-", lw=2, color="tab:red", label="SVI 拟合")
            ax.set_xlabel("k = ln(K/F)")
            ax.set_ylabel("IV (%)")
            ax.set_title(f"{pd.Timestamp(exp).date()}  T={row['T']*365:.0f}天  "
                         f"RMSE={row['rmse_vol_point']:.2f}点", fontsize=10)
            ax.legend(fontsize=9)
            ax.grid(alpha=0.3)

        for j in range(len(expiries), 4):
            axes[j].axis("off")

        fig.suptitle(f"SVI 拟合效果  {pd.Timestamp(last).date()}", fontsize=13)
        fig.tight_layout()
        out = os.path.join(ROOT, "figures", f"svi_fit_{str(last)[:10].replace('-', '')}.png")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"\n拟合效果图: {out}")

    print(f"参数已存: {OUT}")


if __name__ == "__main__":
    main()
