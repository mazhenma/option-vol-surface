# -*- coding: utf-8 -*-
"""
把面板里的「收盘价」变成「隐含波动率」

流程（对每个 日期 × 到期月 的截面）：
    1. 从同到期月的认购/认沽收盘价，用 put-call parity 反推 F
    2. 若没有成对期权，退回 F = S·e^(rT)
    3. 对每个合约用 Black-76 反解 IV
    4. 顺便算 delta（第 4 阶段做对冲要用）

输入：data/processed/panel.parquet
输出：data/processed/panel_iv.parquet

运行：python scripts/build_iv_panel.py
"""

import os
import sys
import time

os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)          # 让脚本能 import src

from src import black76
from src.iv import forward_from_parity, implied_vol

PROC = os.path.join(ROOT, "data", "processed")
PANEL = os.path.join(PROC, "panel.parquet")
OUT = os.path.join(PROC, "panel_iv.parquet")

R = 0.020          # 无风险利率（简化，后续换成 Shibor 曲线）


def main():
    if not os.path.exists(PANEL):
        print(f"找不到 {PANEL}，先跑 scripts/fetch_panel.py")
        sys.exit(1)

    panel = pd.read_parquet(PANEL)
    print("=" * 76)
    print(f"输入面板：{len(panel):,} 行，{panel['日期'].nunique()} 个交易日，"
          f"{panel['合约编码'].nunique()} 个合约")
    print("=" * 76)

    t0 = time.time()
    rows = []
    groups = list(panel.groupby(["日期", "到期日"], sort=True))
    n_fallback = 0

    for i, ((date, expiry), g) in enumerate(groups, 1):
        T = float(g["T"].iloc[0])
        S = float(g["S"].iloc[0])

        # ---- 1. 用 put-call parity 反推 F ----
        piv = g.pivot_table(index="行权价", columns="类型",
                            values="收盘", aggfunc="first")
        F = np.nan
        if "认购" in piv.columns and "认沽" in piv.columns:
            both = piv.dropna(subset=["认购", "认沽"])
            if len(both):
                F = forward_from_parity(both.index.values,
                                        both["认购"].values,
                                        both["认沽"].values, T, R)
        if not np.isfinite(F):
            F = S * np.exp(R * T)
            n_fallback += 1

        # ---- 2. 逐个合约反解 IV ----
        for r in g.itertuples(index=False):
            kind = "C" if r.类型 == "认购" else "P"
            iv, method, it = implied_vol(r.收盘, F, r.行权价, T, R, kind)
            dl = black76.delta(F, r.行权价, T, R, iv, kind) if np.isfinite(iv) else np.nan
            rows.append({
                "日期": r.日期, "到期日": r.到期日, "T": T,
                "合约编码": r.合约编码, "类型": r.类型,
                "行权价": r.行权价, "收盘": r.收盘, "成交量": r.成交量,
                "S": S, "F": F, "k": np.log(r.行权价 / F),
                "IV": iv, "delta": dl, "解法": method, "迭代": it,
            })

        if i % 50 == 0 or i == len(groups):
            print(f"  [{i}/{len(groups)}] 截面处理中，已生成 {len(rows):,} 行")

    df = pd.DataFrame(rows)
    ok = df["IV"].notna()
    df.to_parquet(OUT, index=False)

    # ---------- 诊断 ----------
    print(f"\n耗时 {time.time() - t0:.1f}s")
    print("\n" + "=" * 76)
    print("反解结果")
    print("=" * 76)
    print(f"  总行数          : {len(df):,}")
    print(f"  反解成功        : {ok.sum():,} ({ok.mean():.1%})")
    print(f"  失败原因        : {df.loc[~ok, '解法'].value_counts().to_dict()}")
    print(f"  解法分布        : {df.loc[ok, '解法'].value_counts().to_dict()}")
    print(f"  F 退回 S·e^(rT) : {n_fallback} / {len(groups)} 个截面")

    iv = df.loc[ok, "IV"]
    print(f"\n  IV 范围         : {iv.min():.2%} ~ {iv.max():.2%}  中位 {iv.median():.2%}")
    print(f"  可疑值 (IV>1.5) : {(iv > 1.5).sum()}")
    print(f"  可疑值 (IV<1%)  : {(iv < 0.01).sum()}")

    print("\n  按到期月:")
    g = df.groupby("到期日").agg(
        行数=("IV", "count"),
        成功率=("IV", lambda s: f"{s.notna().mean():.0%}"),
        IV中位=("IV", lambda s: f"{s.median():.1%}"),
        交易日=("日期", "nunique"),
    )
    print(g.to_string())

    # ---------- 抽一天看截面 ----------
    last = df["日期"].max()
    d = df[(df["日期"] == last) & df["IV"].notna()]
    print(f"\n  最后一个交易日 {pd.Timestamp(last).date()}：{len(d)} 个有效 IV")
    for expiry, gg in d.groupby("到期日"):
        print(f"    {pd.Timestamp(expiry).date()}  T={gg['T'].iloc[0]*365:5.0f}天  "
              f"F={gg['F'].iloc[0]:8.4f}  有效点={len(gg):3d}  "
              f"IV {gg['IV'].min():.1%}~{gg['IV'].max():.1%}")

    print(f"\n  已存: {OUT}")


if __name__ == "__main__":
    main()