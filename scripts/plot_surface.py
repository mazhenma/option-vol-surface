# -*- coding: utf-8 -*-
"""
三维波动率曲面

做法：
    1. 取某一天所有通过无套利检验的 SVI 切片（clean / constrained）
    2. 在「总方差 w = σ²T」上沿期限做线性插值
       —— 不能直接插 IV，因为总方差在时间上可加，IV 不可加
    3. 由 w(k,T) 反算 IV，画成曲面

为什么不直接画 4 条曲线：
    曲面图能一眼看出「短期陡、长期平」的期限结构，
    这是二维图看不出来的。

运行：python scripts/plot_surface.py [日期，默认最后一个交易日]
"""

import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from src import svi

PARAMS = os.path.join(ROOT, "data", "processed", "svi_params.parquet")
PANEL_IV = os.path.join(ROOT, "data", "processed", "panel_iv.parquet")

K_MIN, K_MAX = -0.10, 0.10
USABLE = ("clean", "constrained")


def build_surface(day, n_k=61, n_t=40):
    """由当天若干 SVI 切片，在总方差上插值出 (k, T) 网格。"""
    ks = np.linspace(K_MIN, K_MAX, n_k)
    Ts = np.sort(day["T"].values)
    W = np.array([svi.total_variance(ks, p)
                  for p in day[["a", "b", "rho", "m", "sigma"]].values])

    # 沿期限线性插值（在总方差上）
    T_grid = np.linspace(Ts.min(), Ts.max(), n_t)
    W_grid = np.empty((n_t, n_k))
    for j in range(n_k):
        W_grid[:, j] = np.interp(T_grid, Ts, W[:, j])

    iv = np.sqrt(np.maximum(W_grid, 1e-12) / T_grid[:, None])
    return ks, T_grid, iv


def main():
    if not os.path.exists(PARAMS):
        print(f"找不到 {PARAMS}，先跑 scripts/fit_surface.py")
        sys.exit(1)

    res = pd.read_parquet(PARAMS)
    panel = pd.read_parquet(PANEL_IV)

    date = sys.argv[1] if len(sys.argv) > 1 else str(res["日期"].max())[:10]
    day = res[(res["日期"].astype(str).str.startswith(date))
              & (res["status"].isin(USABLE))].copy()

    if len(day) < 2:
        print(f"{date} 可用的 SVI 切片不足（{len(day)} 个），换一天试试")
        sys.exit(1)

    day = day.sort_values("T")
    print(f"{date}：用 {len(day)} 个切片 "
          f"(T = {day['T'].min()*365:.0f} ~ {day['T'].max()*365:.0f} 天) "
          f"插值成曲面")

    ks, Ts, iv = build_surface(day)
    K, T = np.meshgrid(ks, Ts)

    # 市场散点（只保留落在曲面期限范围内的，否则会悬在图下方）
    mkt = panel[(panel["日期"].astype(str).str.startswith(date))
                & panel["IV"].notna()
                & panel["IV"].between(0.01, 1.5)
                & panel["k"].abs().le(K_MAX)
                & (panel["成交量"] >= 1)
                & panel["T"].between(day["T"].min() * 0.999,
                                     day["T"].max() * 1.001)]

    # ---------------- 画图 ----------------
    fig = plt.figure(figsize=(15, 6.5))

    # 左：三维曲面
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    surf = ax.plot_surface(K, T * 365, iv * 100, cmap=cm.viridis,
                           alpha=0.85, linewidth=0, antialiased=True)
    ax.scatter(mkt["k"], mkt["T"] * 365, mkt["IV"] * 100,
               c="crimson", s=12, depthshade=False, label="市场观测")
    ax.set_xlabel("k = ln(K/F)")
    ax.set_ylabel("剩余期限（天）")
    ax.set_zlabel("隐含波动率 (%)")
    ax.set_title("波动率曲面  IV(k, T)", pad=12)
    ax.view_init(elev=22, azim=-58)
    ax.legend(loc="upper left", fontsize=9)
    fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.08, label="IV (%)")

    # 右：等高线
    ax2 = fig.add_subplot(1, 2, 2)
    cs = ax2.contourf(K, T * 365, iv * 100, levels=18, cmap=cm.viridis)
    cl = ax2.contour(K, T * 365, iv * 100, levels=8, colors="white",
                     linewidths=0.6, alpha=0.7)
    ax2.clabel(cl, inline=True, fontsize=7, fmt="%.0f")
    ax2.scatter(mkt["k"], mkt["T"] * 365, c="crimson", s=10, alpha=0.6)
    ax2.set_xlabel("k = ln(K/F)")
    ax2.set_ylabel("剩余期限（天）")
    ax2.set_title("俯视图：等高线 + 市场观测点")
    fig.colorbar(cs, ax=ax2, label="IV (%)")

    fig.suptitle(f"50ETF 期权波动率曲面   {date}", fontsize=15)
    fig.tight_layout()

    out = os.path.join(ROOT, "figures", f"surface_{date.replace('-', '')}.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"图已保存: {out}")

    # 打印几个关键位置的 IV，方便检查曲面是否合理
    print("\n曲面抽样（IV %）:")
    print(f"{'T(天)':>8}" + "".join(f"{k:>9.2f}" for k in [-0.10, -0.05, 0.0, 0.05, 0.10]))
    for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
        i = int(frac * (len(Ts) - 1))
        j = [np.argmin(np.abs(ks - x)) for x in [-0.10, -0.05, 0.0, 0.05, 0.10]]
        print(f"{Ts[i]*365:>8.0f}" + "".join(f"{iv[i, jj]*100:>9.2f}" for jj in j))

    span = iv[:, 0] - iv[:, -1]
    print(f"\n左翼减右翼（偏斜）: {span[0]*100:.2f} 点（近月）"
          f" → {span[-1]*100:.2f} 点（远月）")
    print(f"期限越长偏斜越{'平' if abs(span[-1]) < abs(span[0]) else '陡'}")


if __name__ == "__main__":
    main()