# -*- coding: utf-8 -*-
"""
铜期权波动率微笑：从原始行情到自己反解 IV

这是阶段 1 的核心脚本，第一次把「真实数据 → 自己反解 → 画图」跑通。

关键设计：
    1. 用 Black-76（期货期权），不用 BS
           C = e^(-rT)·[F·N(d1) - K·N(d2)]
           d1 = [ln(F/K) + σ²T/2] / (σ√T)
       好处：F 是远期价格，不用估股息率。

    2. F 不外部取，用 put-call parity 从数据反推（更准、少一个依赖）
           C - P = e^(-rT)·(F - K)  →  F = K + e^(rT)·(C - P)

    3. T 用交易日历算（上期所铜期权到期日 = 标的期货交割月前一个月的倒数第 5 个交易日）

    4. 只取虚值期权建微笑（K<F 用认沽，K>F 用认购）—— 行业标准做法

运行：python scripts/copper_probe.py [日期，默认 20261215]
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

R = 0.020          # 无风险利率（简化：固定 2%，后续用 Shibor 曲线）
MIN_VOLUME = 1     # 流动性门槛：成交量 >= 1


# ==================================================================
# Black-76 定价与希腊字母
# ==================================================================
def norm_cdf(x):
    from math import erf, sqrt
    x = np.asarray(x, dtype=float)
    erf_vec = np.vectorize(erf, otypes=[float])
    return 0.5 * (1.0 + erf_vec(x / sqrt(2.0)))


def norm_pdf(x):
    from math import pi, sqrt
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x * x) / sqrt(2.0 * pi)


def black76(F, K, T, r, sigma, kind="C"):
    """期货期权定价（Black-76）。F 远期/期货价，K 行权价，T 年，r 无风险利率。"""
    F = float(F)
    K = np.asarray(K, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    from math import exp, log, sqrt
    sqT = sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * sqT)
        d2 = d1 - sigma * sqT
        disc = exp(-r * T)
        if kind == "C":
            price = disc * (F * norm_cdf(d1) - K * norm_cdf(d2))
            intrinsic = disc * np.maximum(F - K, 0.0)
        else:
            price = disc * (K * norm_cdf(-d2) - F * norm_cdf(-d1))
            intrinsic = disc * np.maximum(K - F, 0.0)
    return np.where(sigma > 1e-12, price, intrinsic)


def black76_vega(F, K, T, r, sigma):
    """vega = ∂C/∂σ，单位是「σ 变动 1.0」。"""
    F = float(F)
    K = np.asarray(K, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    from math import exp, log, sqrt
    d1 = (np.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * sqrt(T))
    v = exp(-r * T) * F * sqrt(T) * norm_pdf(d1)
    return np.where(sigma > 1e-12, v, 0.0)


def implied_vol(price, F, K, T, r, kind="C", tol=1e-10):
    """由价格反解隐含波动率（Newton + 二分兜底）。"""
    from math import log, sqrt
    price, F, K, T = float(price), float(F), float(K), float(T)

    disc = np.exp(-r * T)
    if kind == "C":
        intrinsic, upper = max(disc * (F - K), 0.0), disc * F
    else:
        intrinsic, upper = max(disc * (K - F), 0.0), disc * K

    if price < intrinsic - 1e-8 or price > upper + 1e-8:
        return np.nan, "越界", 0
    if price - intrinsic < 1e-10:
        return 0.0, "内在价值", 0

    # Newton
    sigma = 0.3
    for i in range(100):
        diff = float(black76(F, K, T, r, sigma, kind)) - price
        if abs(diff) < tol:
            return float(sigma), "Newton", i + 1
        v = float(black76_vega(F, K, T, r, sigma))
        if v < 1e-10:
            break
        new = sigma - diff / v
        if not (1e-6 < new < 5.0):
            break
        sigma = new

    # 二分兜底
    a, b = 1e-6, 5.0
    fa = float(black76(F, K, T, r, a, kind)) - price
    fb = float(black76(F, K, T, r, b, kind)) - price
    if fa * fb > 0:
        return np.nan, "无法夹住", 0
    for i in range(200):
        m = 0.5 * (a + b)
        fm = float(black76(F, K, T, r, m, kind)) - price
        if abs(fm) < tol or (b - a) < 1e-12:
            return float(m), "二分", i + 1
        if fa * fm <= 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return 0.5 * (a + b), "二分(未收敛)", 200


# ==================================================================
# 到期日：标的期货交割月前一个月的倒数第 5 个交易日
# ==================================================================
def build_trade_calendar():
    """交易日历。

    注意：akshare 在 1.20.45 把 tool_trade_date_hist_sina 改名为
    calendar_trade_date_hist_sina。这类改名很常见，报错信息会直接给新名字。
    """
    import akshare as ak

    fn = getattr(ak, "calendar_trade_date_hist_sina", None) or \
         getattr(ak, "tool_trade_date_hist_sina")
    cal = fn()

    col = "trade_date" if "trade_date" in cal.columns else cal.columns[0]
    cal = cal.copy()
    cal[col] = pd.to_datetime(cal[col])
    dates = cal[col].sort_values().values

    # 官方日历只到 2026-12-31，往后用「工作日」近似补齐。
    # 这会漏掉元旦、春节等假期（让到期日估早几天），但只影响 1~2 月到期
    # 的合约，对 T 的相对误差在 1% 以内。够用，且在 README 里注明。
    last = pd.Timestamp(dates[-1])
    future = pd.bdate_range(last + pd.Timedelta(days=1), "2028-12-31").values
    return np.concatenate([dates, future])


def option_expiry(month_str, calendar):
    """month_str 形如 '2703' → 交割月 2027-03，到期日 = 2027-02 的倒数第 5 个交易日。"""
    yy, mm = 2000 + int(month_str[:2]), int(month_str[2:])
    # 交割月
    delivery = pd.Timestamp(year=yy, month=mm, day=1)
    prev = delivery - pd.offsets.MonthBegin(1)          # 前一个月
    days = calendar[(calendar >= prev.to_datetime64()) &
                    (calendar < delivery.to_datetime64())]
    if len(days) < 5:
        return pd.NaT
    return pd.Timestamp(days[-5])


# ==================================================================
# 主流程
# ==================================================================
def main():
    import akshare as ak

    date = sys.argv[1] if len(sys.argv) > 1 else "20261215"
    print("=" * 76)
    print(f"铜期权波动率微笑   交易日 {date}")
    print("=" * 76)

    # ---------- 1. 原始数据 ----------
    raw = ak.option_hist_shfe(symbol="铜期权", date=date)
    if len(raw) == 0:
        print(f"{date} 没有数据（非交易日，或上期所尚未发布，通常延迟约 4 天）")
        sys.exit(1)

    raw = raw.copy()
    for c in ["开盘价", "最高价", "最低价", "收盘价", "结算价", "成交量", "持仓量", "德尔塔"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")

    m = raw["合约代码"].str.extract(r"^(cu)(\d{4})([CP])(\d+)$")
    raw["月份"] = m[1]
    raw["类型"] = m[2]
    raw["行权价"] = pd.to_numeric(m[3])
    raw = raw.dropna(subset=["月份", "行权价"])
    print(f"\n[1] 原始 {len(raw)} 个合约，{raw['月份'].nunique()} 个到期月")

    # ---------- 2. 交易日历与 T ----------
    cal = build_trade_calendar()
    today = pd.Timestamp(date)
    raw["到期日"] = raw["月份"].apply(lambda s: option_expiry(s, cal))
    raw = raw.dropna(subset=["到期日"])
    raw["T"] = (raw["到期日"] - today).dt.days / 365.0
    raw = raw[raw["T"] > 0]

    summary = raw.groupby("月份").agg(
        到期日=("到期日", "first"),
        剩余天=("T", lambda s: int(round(s.iloc[0] * 365))),
        合约数=("合约代码", "count"),
        有成交=("成交量", lambda s: int((s >= MIN_VOLUME).sum())),
    ).sort_values("到期日")
    print("\n[2] 各到期月")
    print(summary.to_string())

    # ---------- 3. 选一个主力月份（有成交最多的）----------
    month = summary["有成交"].idxmax()
    d = raw[raw["月份"] == month].copy()
    T = float(d["T"].iloc[0])
    expiry = d["到期日"].iloc[0]
    print(f"\n[3] 选主力月份 cu{month}：到期 {expiry.date()}，剩余 {T*365:.0f} 天，"
          f"{len(d)} 个合约")

    # ---------- 4. put-call parity 反推 F ----------
    piv = d.pivot_table(index="行权价", columns="类型",
                        values=["结算价", "成交量"], aggfunc="first")
    both = piv.dropna(subset=[("结算价", "C"), ("结算价", "P")])
    if len(both) == 0:
        print("没有成对的认购/认沽，无法反推 F")
        sys.exit(1)

    K_arr = both.index.values.astype(float)
    C_arr = both[("结算价", "C")].values.astype(float)
    P_arr = both[("结算价", "P")].values.astype(float)
    F_est = K_arr + np.exp(R * T) * (C_arr - P_arr)

    # 只用平值附近（成交最活跃）的估计，取中位数
    vol_c = both[("成交量", "C")].fillna(0).values
    vol_p = both[("成交量", "P")].fillna(0).values
    liquid = (vol_c + vol_p) > 0
    F = float(np.median(F_est[liquid])) if liquid.any() else float(np.median(F_est))
    print(f"\n[4] put-call parity 反推 F = {F:.2f}  "
          f"(估计值范围 {F_est.min():.0f} ~ {F_est.max():.0f})")

    # ---------- 5. 自己反解 IV ----------
    rows = []
    for _, row in d.iterrows():
        px = row["结算价"]
        if not np.isfinite(px) or px <= 0:
            continue
        iv, method, it = implied_vol(px, F, row["行权价"], T, R, row["类型"])
        rows.append({
            "行权价": row["行权价"], "类型": row["类型"], "结算价": px,
            "成交量": row["成交量"], "IV": iv, "解法": method,
            "k": np.log(row["行权价"] / F),
        })

    res = pd.DataFrame(rows)
    ok = res["IV"].notna()
    print(f"\n[5] 反解 IV：{ok.sum()} / {len(res)} 成功 "
          f"({ok.mean():.1%})")
    print("    解法分布:", res.loc[ok, "解法"].value_counts().to_dict())

    # ---------- 6. 虚值微笑 ----------
    otm = res[ok & (res["成交量"] >= MIN_VOLUME)].copy()
    otm = otm[((otm["类型"] == "P") & (otm["k"] < 0)) |
              ((otm["类型"] == "C") & (otm["k"] > 0))]
    otm = otm[(otm["IV"] > 0.01) & (otm["IV"] < 1.5)]
    otm = otm[otm["k"].abs() < 0.25].sort_values("k")

    print(f"\n[6] 虚值微笑：{len(otm)} 个点，"
          f"k ∈ [{otm['k'].min():.3f}, {otm['k'].max():.3f}]")

    # ---------- 7. 画图 ----------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax = axes[0]
    for t, color in [("C", "tab:blue"), ("P", "tab:red")]:
        s = res[ok & (res["类型"] == t)].sort_values("k")
        ax.plot(s["k"], s["IV"] * 100, "o", ms=4, color=color,
                label="认购" if t == "C" else "认沽")
    ax.axvline(0, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("k = ln(K/F)")
    ax.set_ylabel("隐含波动率 (%)")
    ax.set_title("反解 IV（全部合约，未过滤流动性）")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(otm["k"], otm["IV"] * 100, "o-", ms=5, lw=1.2, color="tab:green")
    ax.axvline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel("k = ln(K/F)")
    ax.set_ylabel("隐含波动率 (%)")
    ax.set_title(f"虚值微笑（K<F 用认沽，K>F 用认购）\n{len(otm)} 个点")
    ax.grid(alpha=0.3)

    fig.suptitle(f"铜期权 cu{month}  F={F:.0f}  T={T*365:.0f}天  {expiry.date()}  "
                 f"（自己反解，非官方数据）", fontsize=12)
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", f"copper_smile_{date}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\n[7] 图已保存: {out}")

    # ---------- 8. 存数据 ----------
    os.makedirs(os.path.join(ROOT, "data", "processed"), exist_ok=True)
    p = os.path.join(ROOT, "data", "processed", f"copper_iv_{date}.parquet")
    res.to_parquet(p, index=False)
    print(f"    数据已存: {p}")

    print("\n" + "=" * 76)
    print("虚值微笑明细")
    print("=" * 76)
    show = otm[["行权价", "类型", "k", "IV", "成交量"]].copy()
    show["IV"] = (show["IV"] * 100).round(2)
    show["k"] = show["k"].round(4)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()