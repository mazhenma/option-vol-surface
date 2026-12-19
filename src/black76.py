# -*- coding: utf-8 -*-
"""
Black-76 期货期权定价与希腊字母

为什么用 Black-76 而不是 Black-Scholes：
    50ETF 期权的标的虽然是最新价 S，但期权定价本质上是对「远期 F」定价。
    F = S·e^((r-q)T)，其中股息率 q 难以准确估计。
    所以实务上更常用：从 put-call parity 反推 F，再用 Black-76 定价。
    这样只需要 F 和 r 两个输入，不需要猜 q。

公式（看涨）：
    C = e^(-rT) · [ F·N(d1) - K·N(d2) ]
    d1 = [ ln(F/K) + σ²T/2 ] / (σ√T)
    d2 = d1 - σ√T
"""

from math import erf, exp, log, pi, sqrt

import numpy as np

SQRT2 = sqrt(2.0)
INV_SQRT_2PI = 1.0 / sqrt(2.0 * pi)

_erf_vec = np.vectorize(erf, otypes=[float])


def norm_cdf(x):
    """标准正态累积分布函数。标量走 math.erf（快），数组走向量化。"""
    if np.isscalar(x) or (isinstance(x, np.ndarray) and x.ndim == 0):
        return 0.5 * (1.0 + erf(float(x) / SQRT2))
    return 0.5 * (1.0 + _erf_vec(np.asarray(x, dtype=float) / SQRT2))


def norm_pdf(x):
    """标准正态密度函数。"""
    if np.isscalar(x) or (isinstance(x, np.ndarray) and x.ndim == 0):
        return INV_SQRT_2PI * exp(-0.5 * float(x) ** 2)
    arr = np.asarray(x, dtype=float)
    return INV_SQRT_2PI * np.exp(-0.5 * arr * arr)


def d1_d2(F, K, T, sigma):
    if sigma <= 0 or T <= 0:
        return np.inf, np.inf
    sqT = sqrt(T)
    d1 = (log(F / K) + 0.5 * sigma * sigma * T) / (sigma * sqT)
    return d1, d1 - sigma * sqT


def price(F, K, T, r, sigma, kind="C"):
    """Black-76 期权价格。σ=0 时退化为贴现后的内在价值。"""
    disc = exp(-r * T)
    if sigma <= 1e-12 or T <= 0:
        if kind == "C":
            return disc * max(F - K, 0.0)
        return disc * max(K - F, 0.0)

    d1, d2 = d1_d2(F, K, T, sigma)
    if kind == "C":
        return disc * (F * norm_cdf(d1) - K * norm_cdf(d2))
    return disc * (K * norm_cdf(-d2) - F * norm_cdf(-d1))


def vega(F, K, T, r, sigma):
    """∂price/∂σ，单位是「σ 变动 1.0」。实务口径（每 1 个波动率点）要除以 100。"""
    if sigma <= 1e-12 or T <= 0:
        return 0.0
    d1, _ = d1_d2(F, K, T, sigma)
    return exp(-r * T) * F * sqrt(T) * norm_pdf(d1)


def delta(F, K, T, r, sigma, kind="C"):
    """∂price/∂F。看涨在 (0,1)，看跌在 (-1,0)。"""
    if sigma <= 1e-12 or T <= 0:
        if kind == "C":
            return exp(-r * T) if F > K else 0.0
        return -exp(-r * T) if F < K else 0.0
    d1, _ = d1_d2(F, K, T, sigma)
    disc = exp(-r * T)
    return disc * norm_cdf(d1) if kind == "C" else -disc * norm_cdf(-d1)


def gamma(F, K, T, r, sigma):
    """∂²price/∂F²，衡量 delta 的变化速度。"""
    if sigma <= 1e-12 or T <= 0:
        return 0.0
    d1, _ = d1_d2(F, K, T, sigma)
    return exp(-r * T) * norm_pdf(d1) / (F * sigma * sqrt(T))