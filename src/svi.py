# -*- coding: utf-8 -*-
"""
SVI 参数化波动率微笑（Gatheral 2004）

SVI 不直接拟合波动率，而是拟合「总方差」w = sigma^2 * T：

    w(k) = a + b * ( rho*(k-m) + sqrt((k-m)^2 + sigma^2) )

为什么拟合总方差而不是波动率：
    1. 总方差在时间上可加
    2. butterfly 无套利约束等价于「w 对 k 是凸函数」，好检查
    3. 量纲统一

5 个参数的含义：
    a     整体水平
    b     两翼张开幅度
    rho   偏斜方向（股票为负 → 左高右低）
    m     最低点位置
    sigma 平值附近的平滑度
"""

import numpy as np
from scipy.optimize import least_squares, minimize

# 参数顺序固定为 (a, b, rho, m, sigma)
LO = np.array([-2.0, 1e-6, -0.999, -2.0, 1e-4])
HI = np.array([2.0, 5.0, 0.999, 2.0, 2.0])


def total_variance(k, params):
    """SVI 总方差 w(k)。"""
    a, b, rho, m, sigma = params
    k = np.asarray(k, dtype=float)
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def iv_from_params(k, params, T):
    """由 SVI 参数得到隐含波动率。"""
    w = total_variance(k, params)
    return np.sqrt(np.maximum(w, 1e-12) / T)


def _rmse(k, market_iv, T, p):
    """拟合误差，单位「波动率点」（1 = 1%）。"""
    return float(np.sqrt(np.mean((iv_from_params(k, p, T) - market_iv) ** 2)) * 100)


def _fit_unconstrained(k, market_iv, T, n_starts, seed):
    """多起点最小二乘（无约束）。"""
    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    starts = [np.array([0.0, 0.1, -0.5, 0.0, 0.1])]
    for _ in range(max(n_starts - 1, 0)):
        starts.append(LO + rng.random(5) * (HI - LO))

    for x0 in starts:
        try:
            r = least_squares(lambda p: iv_from_params(k, p, T) - market_iv,
                              np.clip(x0, LO, HI), bounds=(LO, HI),
                              method="trf", max_nfev=2000)
        except Exception:
            continue
        if r.cost < best_cost:
            best_cost, best = r.cost, r

    return None if best is None else best.x


def _fit_constrained(k, market_iv, T, p0, k_grid, maxiter=200):
    """硬约束拟合：min ||IV(p) - IV_mkt||^2   s.t.   g(k) >= 0。

    为什么不用惩罚法（这是实测出来的教训）：
        惩罚项只能让 g_min 无限逼近 0，永远过不去。
        实测 lam=0.1 时 g_min = -1e-8，lam=0.5 时又反弹到 -0.01，
        而 RMSE 从 0.62 飙到 6.6~21。惩罚法在这个问题上不可用。
        硬约束（SLSQP）才能保证真正可行。
    """
    def obj(p):
        r = iv_from_params(k, p, T) - market_iv
        return float(np.dot(r, r))

    def cons(p):
        return butterfly_g(k_grid, p)          # 需要 >= 0

    try:
        r = minimize(obj, np.asarray(p0, dtype=float), method="SLSQP",
                     bounds=list(zip(LO, HI)),
                     constraints=[{"type": "ineq", "fun": cons}],
                     options={"maxiter": maxiter, "ftol": 1e-12})
    except Exception:
        return None
    if r.x is None or not np.all(np.isfinite(r.x)):
        return None
    return r.x


def fit(k, market_iv, T, n_starts=6, seed=0, k_grid=None,
        max_rmse=5.0, degrade_limit=3.0, g_ok=1e-8, g_accept=1e-4):
    """拟合 SVI：先无约束，违例了再用硬约束。

    返回 (params, rmse, status)
        "clean"        无约束就无违例
        "constrained"  硬约束后无违例，且拟合没崩
        "violating"    约束后拟合崩了，保留无约束版本（拟合优先，标记出来）
        "failed"       无法拟合

    质量闸门：
        allowed = max(无约束 RMSE × degrade_limit, 0.5)
        约束版超过这个上限就拒绝 —— 否则会出现「无套利但完全不拟合」的平线。
    """
    k = np.asarray(k, dtype=float)
    market_iv = np.asarray(market_iv, dtype=float)
    if len(k) < 6:
        return None, np.nan, "failed"

    if k_grid is None:
        k_grid = np.linspace(max(k.min() - 0.02, -0.5),
                             min(k.max() + 0.02, 0.5), 21)

    # ---- 1. 无约束 ----
    p0 = _fit_unconstrained(k, market_iv, T, n_starts, seed)
    if p0 is None:
        p0 = _fit_unconstrained(k, market_iv, T, n_starts, seed + 99)
    if p0 is None:
        return None, np.nan, "failed"

    rmse0 = _rmse(k, market_iv, T, p0)
    if float(butterfly_g(k_grid, p0).min()) >= -g_ok:
        return p0, rmse0, "clean"

    # ---- 2. 硬约束 ----
    p1 = _fit_constrained(k, market_iv, T, p0, k_grid)
    if p1 is not None:
        rmse1 = _rmse(k, market_iv, T, p1)
        allowed = max(rmse0 * degrade_limit, 0.5)
        if (float(butterfly_g(k_grid, p1).min()) >= -g_accept
                and rmse1 <= allowed and rmse1 <= max_rmse):
            return p1, rmse1, "constrained"

    # ---- 3. 约束后拟合崩了：保留无约束版本，标记 violating ----
    return p0, rmse0, "violating"


def butterfly_g(k, params):
    """Gatheral 的 butterfly 无套利判据。

    g(k) >= 0 对所有 k 成立，等价于「风险中性密度非负」，
    即不存在蝶式套利。

    g(k) = (1 - k*w'/(2w))^2 - (w'/4)*(1/w + 1/4) + w''/2

    这里用数值微分求 w' 和 w''。
    """
    k = np.asarray(k, dtype=float)
    h = 1e-4
    w = total_variance(k, params)
    w_up = total_variance(k + h, params)
    w_dn = total_variance(k - h, params)

    w1 = (w_up - w_dn) / (2 * h)          # 一阶导
    w2 = (w_up - 2 * w + w_dn) / h ** 2   # 二阶导

    g = ((1 - k * w1 / (2 * w)) ** 2
         - (w1 / 4) * (1 / w + 0.25)
         + w2 / 2)
    return g