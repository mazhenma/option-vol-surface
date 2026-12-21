# -*- coding: utf-8 -*-
"""
Delta 对冲回测：卖出期权，比较三种做法的 PnL

    1. 裸卖          卖出后完全不管，承受全部方向性风险
    2. delta 对冲     每天按合约自己的 IV 算 delta 调仓
    3. 错误模型对冲   用当天平值 IV 算所有行权价的 delta（忽略偏斜）

为什么用「一天期 PnL」而不是持有到期：
    现有合约都是 2026-12-23 及以后到期，数据只到 12-18，
    没有任何一张期权走完生命周期。逐日滚动分析离散对冲误差
    （discrete hedging error）是标准做法。

结论会告诉你两件事：
    · delta 对冲到底有没有用（看标准差降了多少）
    · 波动率模型用错，对一日期对冲影响多大

运行：python scripts/hedge_backtest.py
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

from src.hedge import delta_spot, hedge_pnl

PANEL = os.path.join(ROOT, "data", "processed", "panel_iv.parquet")
OUT = os.path.join(ROOT, "data", "processed", "hedge_pnl.parquet")

R = 0.020
MULT = 10000
T_BUCKETS = ["<20天", "20-60天", "60-120天", ">120天"]
M_BUCKETS = ["左翼", "平值附近", "右翼"]


def stats(s):
    return {
        "样本数": len(s),
        "均值": round(float(s.mean()), 2),
        "标准差": round(float(s.std()), 2),
        "5%分位": round(float(s.quantile(0.05)), 2),
        "95%分位": round(float(s.quantile(0.95)), 2),
        "胜率": round(float((s > 0).mean()), 3),
    }


def main():
    df = pd.read_parquet(PANEL)
    df = df[df["IV"].notna() & df["IV"].between(0.01, 1.5) & (df["成交量"] >= 1)]
    df = df.sort_values(["合约编码", "日期"]).copy()

    # 当天的平值 IV（「错误模型」用它给所有行权价算 delta）
    atm = (df[df["k"].abs() < 0.03]
           .groupby(["日期", "到期日"])["IV"].median()
           .rename("atm_iv").reset_index())
    df = df.merge(atm, on=["日期", "到期日"], how="left")
    df["atm_iv"] = df["atm_iv"].fillna(df["IV"])

    g = df.groupby("合约编码", sort=False)
    df["next_收盘"] = g["收盘"].shift(-1)
    df["next_S"] = g["S"].shift(-1)

    d = df.dropna(subset=["next_收盘", "next_S"]).copy()
    print(f"回测样本：{len(d):,} 条（{d['合约编码'].nunique()} 个合约，"
          f"{d['日期'].nunique()} 个交易日，"
          f"{d['日期'].min().date()} ~ {d['日期'].max().date()}）")

    kind = np.where(d["类型"].values == "认购", "C", "P")
    d["delta"] = [delta_spot(r.F, r.S, r.行权价, r.T, R, r.IV, k_)
                  for r, k_ in zip(d.itertuples(index=False), kind)]
    d["delta_wrong"] = [delta_spot(r.F, r.S, r.行权价, r.T, R, r.atm_iv, k_)
                        for r, k_ in zip(d.itertuples(index=False), kind)]

    args = (d["S"].values, d["next_S"].values, d["收盘"].values, d["next_收盘"].values)
    d["pnl_hedged"] = [hedge_pnl(dl, s0, s1, c0, c1, MULT)
                       for dl, s0, s1, c0, c1 in zip(d["delta"], *args)]
    d["pnl_wrong"] = [hedge_pnl(dl, s0, s1, c0, c1, MULT)
                      for dl, s0, s1, c0, c1 in zip(d["delta_wrong"], *args)]
    d["pnl_naked"] = [hedge_pnl(0.0, s0, s1, c0, c1, MULT)
                      for s0, s1, c0, c1 in zip(*args)]

    d["T_bucket"] = pd.cut(d["T"] * 365, [0, 20, 60, 120, 400], labels=T_BUCKETS)
    d["m_bucket"] = pd.cut(d["k"], [-0.3, -0.05, 0.05, 0.3], labels=M_BUCKETS)
    d.to_parquet(OUT, index=False)

    # ---------------- 统计 ----------------
    print("\n" + "=" * 80)
    print("一天期 PnL（元/张）")
    print("=" * 80)
    table = pd.DataFrame({
        "裸卖（不对冲）": stats(d["pnl_naked"]),
        "delta 对冲": stats(d["pnl_hedged"]),
        "对冲（用错模型）": stats(d["pnl_wrong"]),
    }).T
    print(table.to_string())

    sd = d["pnl_hedged"].std()
    print(f"\n【结论 1】delta 对冲把 PnL 标准差从 "
          f"{d['pnl_naked'].std():.0f} 降到 {sd:.0f} "
          f"（降低 {1 - sd / d['pnl_naked'].std():.1%}）")
    print(f"【结论 2】波动率模型用错，标准差变成 {d['pnl_wrong'].std():.0f} "
          f"（{d['pnl_wrong'].std() / sd - 1:+.1%}）")

    print("\n按剩余期限（delta 对冲）:")
    print(d.groupby("T_bucket", observed=True)["pnl_hedged"]
          .agg(["count", "mean", "std"]).round(2).to_string())

    print("\n按 Moneyness（delta 对冲）:")
    print(d.groupby("m_bucket", observed=True)["pnl_hedged"]
          .agg(["count", "mean", "std"]).round(2).to_string())

    # ---------------- 画图 ----------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0][0]
    ax.hist(d["pnl_naked"], bins=80, alpha=0.6, color="tab:red", label="裸卖")
    ax.hist(d["pnl_hedged"], bins=80, alpha=0.75, color="tab:blue", label="delta 对冲")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("一天 PnL（元/张）")
    ax.set_ylabel("频数")
    ax.set_title("对冲前后：分布明显收窄")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[0][1]
    data = [d.loc[d["T_bucket"] == b, "pnl_hedged"].dropna() for b in T_BUCKETS]
    ax.boxplot(data, tick_labels=T_BUCKETS, showfliers=False)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("一天 PnL（元/张）")
    ax.set_title("按剩余期限分组")
    ax.grid(alpha=0.3)

    ax = axes[1][0]
    data = [d.loc[d["m_bucket"] == b, "pnl_hedged"].dropna() for b in M_BUCKETS]
    ax.boxplot(data, tick_labels=M_BUCKETS, showfliers=False)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("一天 PnL（元/张）")
    ax.set_title("按 Moneyness 分组")
    ax.grid(alpha=0.3)

    ax = axes[1][1]
    labels = ["裸卖", "delta 对冲", "对冲+错误模型"]
    vals = [d["pnl_naked"].std(), d["pnl_hedged"].std(), d["pnl_wrong"].std()]
    bars = ax.bar(labels, vals, color=["tab:red", "tab:blue", "tab:orange"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}",
                ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("PnL 标准差（元/张）")
    ax.set_title("三个方案的风险对比")
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle("50ETF 期权 Delta 对冲回测", fontsize=14)
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", "hedge_pnl.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\n图已保存: {out}")
    print(f"数据已存: {OUT}")


if __name__ == "__main__":
    main()