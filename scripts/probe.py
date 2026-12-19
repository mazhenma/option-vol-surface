# -*- coding: utf-8 -*-
"""
数据探针 v3：从原始期权链到一条干净的波动率微笑

v2 拿到的原始数据里，IV 最大 230%、还有 104 个 IV<=0 的合约。
这个脚本演示「为什么必须清洗」以及「怎么清洗」。

三条清洗规则（每条都有原因，不是拍脑袋）：
    1. 合约单位 == 10000     —— 只保留标准合约，剔除除权除息后调整过的
    2. 0 < IV < 1.5          —— 剔除无效值（SSE 对深度虚值给 0）和爆炸值
    3. |k| < 0.15            —— 只保留平值附近的流动区间

运行：python scripts/probe.py
"""

import os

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

TRADE_DATE = "20261218"
SYMBOL_INFO = "华夏上证50ETF期权"
ETF_CODE = "510050"


def get_underlying_close(date_str):
    """取 50ETF 当日收盘价。

    用新浪接口而不是东财：东财 push2 行情服务器对同 IP 的短时间请求有严格限流，
    调试时会反复触发（Push2RateLimitError，5~40 分钟才恢复）。
    新浪这个接口稳定，且直接返回「最近成交价」和「行情日期」。
    """
    import akshare as ak

    df = ak.option_sse_underlying_realtime_sina(symbol="sh510050")
    d = dict(zip(df["字段"], df["值"]))

    price = float(d["最近成交价"])
    quote_date = str(d.get("行情日期", "")).replace("-", "")
    if quote_date and quote_date != date_str:
        print(f"      ⚠️ 新浪返回的行情日期是 {quote_date}，与请求的 {date_str} 不一致")
    return price


def main():
    import akshare as ak

    print("=" * 74)
    print(f"akshare {ak.__version__}   交易日 {TRADE_DATE}")
    print("=" * 74)

    # ---------- 1. 标的价格 ----------
    S = get_underlying_close(TRADE_DATE)
    print(f"\n[1/4] 50ETF 收盘价 S = {S:.4f}")

    # ---------- 2. 合约信息 + 官方 IV ----------
    print("\n[2/4] 拉合约信息与官方风险指标 ...")
    info = ak.option_current_day_sse()
    risk = ak.option_risk_indicator_sse(date=TRADE_DATE)

    info["行权价"] = pd.to_numeric(info["行权价"], errors="coerce")
    info["合约单位"] = pd.to_numeric(info["合约单位"], errors="coerce")
    for c in ["Delta", "Gamma", "Vega", "Theta", "隐含波动率"]:
        risk[c] = pd.to_numeric(risk[c], errors="coerce")

    df = risk.merge(
        info[["合约交易代码", "类型", "行权价", "合约单位", "到期日"]],
        on="合约交易代码", how="inner",
    )

    # ⚠️ 关键一步：option_current_day_sse() 返回的是「上交所全部标的」的期权
    #    （510050/510300/510500/588000/588080... 混在一起，共 700+ 个合约）。
    #    不按标的过滤，就会把科创50 的行权价当成 50ETF 的，算出来的 IV 全是垃圾。
    n_all = len(df)
    df = df[df["合约交易代码"].str.startswith(ETF_CODE)].copy()
    print(f"      全市场 {n_all} 个合约 → 50ETF({ETF_CODE}) 的 {len(df)} 个")

    df["到期日"] = pd.to_datetime(df["到期日"], format="%Y%m%d", errors="coerce")
    # 0 = 最近到期（5 天），1 = 次近（40 天）
    expiries = sorted(df["到期日"].dropna().unique())
    nearest = expiries[1]
    df = df[df["到期日"] == nearest].copy()
    df["T"] = (nearest - pd.Timestamp(TRADE_DATE)).days / 365.0
    print(f"      最近到期月 {nearest.date()}，剩余 {df['T'].iloc[0]*365:.0f} 天，共 {len(df)} 个合约")

    # ---------- 3. 清洗 ----------
    print("\n[3/4] 清洗")
    raw = df.copy()
    n0 = len(df)

    # 规则 1：标准合约
    df = df[df["合约单位"] == 10000]
    n1 = len(df)
    print(f"      ① 合约单位==10000:      {n0} → {n1}  (剔除 {n0-n1} 个调整后合约)")

    # 规则 2：有效 IV
    df = df[df["隐含波动率"].between(0.01, 1.5)]
    n2 = len(df)
    print(f"      ② 0.01 < IV < 1.5:     {n1} → {n2}  (剔除 {n1-n2} 个无效/爆炸值)")

    # 规则 3：平值附近
    df["k"] = np.log(df["行权价"] / S)
    df = df[df["k"].abs() < 0.15]
    n3 = len(df)
    print(f"      ③ |k| < 0.15:           {n2} → {n3}  (剔除 {n2-n3} 个远端合约)")

    print(f"\n      最终保留 {n3} / {n0}  ({n3/n0:.1%})")

    # ---------- 4. 画图：清洗前 vs 清洗后 ----------
    print("\n[4/4] 画图")

    raw["k"] = np.log(raw["行权价"] / S)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=False)

    for ax, data, title in [
        (axes[0], raw, f"清洗前：{len(raw)} 个合约"),
        (axes[1], df, f"清洗后：{len(df)} 个合约"),
    ]:
        for t, color in [("认购", "tab:blue"), ("认沽", "tab:red")]:
            d = data[data["类型"] == t].sort_values("k")
            if len(d):
                ax.plot(d["k"], d["隐含波动率"] * 100, "o-", ms=4, lw=1.1,
                        color=color, label=f"{t}")
        ax.set_xlabel("对数行权价  k = ln(K/S)")
        ax.set_ylabel("隐含波动率 (%)")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)

    axes[0].set_ylim(-10, 250)
    axes[1].set_ylim(-10, 250)
    fig.suptitle(f"50ETF 期权波动率微笑  {nearest.date()}   S={S:.3f}   "
                 f"（上交所官方 IV）", fontsize=13)
    fig.tight_layout()

    out = os.path.join(ROOT, "figures", "probe_smile.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"      图已保存: {out}")

    # ---------- 存数据 ----------
    raw_out = os.path.join(ROOT, "data", "raw", f"option_chain_{TRADE_DATE}.parquet")
    clean_out = os.path.join(ROOT, "data", "processed", f"smile_{TRADE_DATE}.parquet")
    os.makedirs(os.path.dirname(raw_out), exist_ok=True)
    os.makedirs(os.path.dirname(clean_out), exist_ok=True)
    raw.to_parquet(raw_out, index=False)
    df.to_parquet(clean_out, index=False)
    print(f"      原始数据: {raw_out}")
    print(f"      清洗后:   {clean_out}")

    # ---------- 打印清洗后的微笑 ----------
    print("\n清洗后的微笑（认购，按行权价排序）")
    show = df[df["类型"] == "认购"].sort_values("行权价")[
        ["行权价", "k", "隐含波动率", "Delta", "Vega"]
    ]
    show["隐含波动率"] = (show["隐含波动率"] * 100).round(2)
    show["k"] = show["k"].round(4)
    print(show.to_string(index=False))

    print("\n" + "=" * 74)
    print("阶段 1 到这里的数据结论")
    print("=" * 74)
    print(f"  · 标的价格 S = {S:.4f}")
    print(f"  · 最近到期 {nearest.date()}，剩余 {df['T'].iloc[0]*365:.0f} 天")
    print(f"  · 原始 {n0} 个合约 → 可用 {n3} 个（{n3/n0:.0%}）")
    print("  · 数据源：上交所官方 IV + 东财 ETF 收盘价，均为免费接口")


if __name__ == "__main__":
    main()