# -*- coding: utf-8 -*-
"""
隐含波动率反解，以及从 put-call parity 反推远期价格 F

两个函数是这个项目的核心：

    forward_from_parity(K, C, P, T, r)
        C - P = e^(-rT)·(F - K)   →   F = K + e^(rT)·(C - P)
        对每个行权价都能估一个 F，取中位数。

    implied_vol(price, F, K, T, r, kind)
        Newton-Raphson 主算法 + 二分法兜底，处理 vega 塌陷。
"""

from math import exp, sqrt

import numpy as np

from .black76 import price as b76_price
from .black76 import vega as b76_vega


def forward_from_parity(strikes, calls, puts, T, r):
    """用 put-call parity 反推远期价格 F。

    F_hat = K + e^(rT)·(C - P)

    返回中位数。若输入为空返回 nan。
    """
    K = np.asarray(strikes, dtype=float)
    C = np.asarray(calls, dtype=float)
    P = np.asarray(puts, dtype=float)
    mask = np.isfinite(K) & np.isfinite(C) & np.isfinite(P)
    if not mask.any():
        return float("nan")
    f_est = K[mask] + exp(r * T) * (C[mask] - P[mask])
    f_est = f_est[np.isfinite(f_est)]
    if len(f_est) == 0:
        return float("nan")
    return float(np.median(f_est))


def implied_vol(price, F, K, T, r, kind="C",
                tol=1e-10, lo=1e-6, hi=5.0, max_iter=100):
    """由市场价格反解隐含波动率。

    返回 (iv, method, iters)
        iv     : 波动率；无解时 nan
        method : "Newton" / "二分" / 失败原因
        iters  : 迭代次数

    为什么需要二分兜底：
        Newton 的更新式是 σ_new = σ - (模型价 - 市场价) / vega，
        vega 在分母上。深度虚值时 vega → 0，一步就飞出区间。
        二分法不依赖导数，只要价格对 σ 单调递增（vega>0 保证了这一点）。
    """
    price = float(price)
    F, K, T = float(F), float(K), float(T)

    if not (np.isfinite(price) and np.isfinite(F) and np.isfinite(K)) or T <= 0:
        return np.nan, "输入无效", 0

    # ---- 第 0 步：无套利边界 ----
    disc = exp(-r * T)
    if kind == "C":
        intrinsic, upper = max(disc * (F - K), 0.0), disc * F
    else:
        intrinsic, upper = max(disc * (K - F), 0.0), disc * K

    if price < intrinsic - 1e-8 or price > upper + 1e-8:
        return np.nan, "越界", 0
    if price - intrinsic < 1e-12:
        return 0.0, "内在价值", 0

    # ---- 第 1 步：Newton ----
    sigma = 0.3
    for i in range(max_iter):
        diff = b76_price(F, K, T, r, sigma, kind) - price
        if abs(diff) < tol:
            return float(sigma), "Newton", i + 1
        v = b76_vega(F, K, T, r, sigma)
        if v < 1e-10:                       # vega 塌陷
            break
        new = sigma - diff / v
        if not (lo < new < hi):             # 跑出区间
            break
        sigma = new

    # ---- 第 2 步：二分法兜底 ----
    a, b = lo, hi
    fa = b76_price(F, K, T, r, a, kind) - price
    fb = b76_price(F, K, T, r, b, kind) - price
    if fa * fb > 0:
        return np.nan, "无法夹住", 0

    for i in range(200):
        m = 0.5 * (a + b)
        fm = b76_price(F, K, T, r, m, kind) - price
        if abs(fm) < tol or (b - a) < 1e-12:
            return float(m), "二分", i + 1
        if fa * fm <= 0:
            b = m
        else:
            a, fa = m, fm

    return float(0.5 * (a + b)), "二分(未收敛)", 200