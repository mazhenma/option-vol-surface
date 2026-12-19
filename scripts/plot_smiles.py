# -*- coding: utf-8 -*-
"""
画波动率微笑：每个到期月一个子图

数据来自 data/processed/panel_iv.parquet（scripts/build_iv_panel.py 的产物）

只画虚值期权：K<F 用认沽，K>F 用认购。这是行业标准做法——
虚值期权流动性更好，且其 IV 对模型误设更不敏感。

运行：python scripts/plot_smiles.py [日期，默认最后一个交易日]
"""

import os
import sys

os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PANEL_IV = os.path.join(ROOT, "data", "processed", "panel_iv.parquet")

K_RANGE = 0.15
IV_RANGE = (0.01, 1.5)


def otm_smile(g):
    """从截面里取出虚值微笑。K<F 用认沽，K>F 用认购。"""
    d = g[g["IV"].between(*IV_RANGE) & g["k"].abs().lt(K_RANGE)]
    d = d[((d["类型"] == "认沽") & (d["k"] < 0)) |
          ((d["类型"] == "认购") & (d["k"] > 0))]
    return d.sort_values("k")


def main():
    if not os.path.exists(PANEL_IV):
        print(f"找不到 {PANEL_IV}，先跑 scripts/build_iv_panel.py")
        sys.exit(1)

    df = pd.read_parquet(PANEL_IV)
    date = sys.argv[1] if len(sys.argv) > 1 else str(df["日期"].max())[:10]
    day = df[df["日期"].astype(str).str.startswith(date)]
    if len(day) == 0:
        print(f"{date} 没有数据")
        sys.exit(1)

    expiries = sorted(day["到期日"].unique())
    n = len(expiries)
    cols = 2
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(13, 4.2 * rows), squeeze=False)

    for i, exp in enumerate(expiries):
        ax = axes[i // cols][i % cols]
        g = day[day["到期日"] == exp]
        s = otm_smile(g)
        T_days = int(round(g["T"].iloc[0] * 365))
        F = g["F"].iloc[0]

        if len(s):
            ax.plot(s["k"], s["IV"] * 100, "o-", ms=5, lw=1.4, color="tab:blue")
            ax.axhline(s["IV"].median() * 100, color="gray", ls=":", lw=0.8)
        ax.axvline(0, color="gray", ls=":", lw=0.8)
        ax.set_xlabel("k = ln(K/F)")
        ax.set_ylabel("隐含波动率 (%)")
        ax.set_title(f"{pd.Timestamp(exp).date()}   T={T_days}天   "
                     f"F={F:.4f}   {len(s)} 个点", fontsize=10)
        ax.grid(alpha=0.3)

    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")

    fig.suptitle(f"50ETF 期权波动率微笑   {date}   （虚值口径，自己反解）",
                 fontsize=13)
    fig.tight_layout()

    out = os.path.join(ROOT, "figures", f"smiles_{date.replace('-', '')}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"图已保存: {out}")

    # 打印每个到期月的关键数字
    print(f"\n{'到期日':<12}{'T(天)':>7}{'F':>10}{'点数':>6}{'IV中位':>9}{'IV最小':>9}{'IV最大':>9}")
    for exp in expiries:
        g = day[day["到期日"] == exp]
        s = otm_smile(g)
        if len(s) == 0:
            continue
        print(f"{str(pd.Timestamp(exp).date()):<12}"
              f"{int(g['T'].iloc[0]*365):>7}"
              f"{g['F'].iloc[0]:>10.4f}"
              f"{len(s):>6}"
              f"{s['IV'].median()*100:>8.2f}%"
              f"{s['IV'].min()*100:>8.2f}%"
              f"{s['IV'].max()*100:>8.2f}%")


if __name__ == "__main__":
    main()