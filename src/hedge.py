# -*- coding: utf-8 -*-
"""
Delta 对冲相关的计算

关键区分：
    black76.delta()  算的是 ∂C/∂F —— 对「远期价格」的敏感度
    delta_spot()     算的是 ∂C/∂S —— 对「标的价格」的敏感度

对冲实盘时买的是 ETF（S），不是远期（F），所以要用后者。

两者关系：
    F = S·e^((r-q)T)
    ∂C/∂S = ∂C/∂F · ∂F/∂S = e^(-rT)·N(d1) · e^((r-q)T) = e^(-qT)·N(d1)
    又因为 e^(-qT) = (F/S)·e^(-rT)，所以：
    ∂C/∂S = (F/S)·e^(-rT)·N(d1)
"""

from math import exp

from .black76 import d1_d2, norm_cdf


def delta_spot(F, S, K, T, r, sigma, kind="C"):
    """期权对标的价格 S 的 delta：∂C/∂S。"""
    if sigma <= 1e-12 or T <= 0 or S <= 0:
        return 0.0
    d1, _ = d1_d2(F, K, T, sigma)
    factor = (F / S) * exp(-r * T)
    return factor * norm_cdf(d1) if kind == "C" else -factor * norm_cdf(-d1)


def hedge_pnl(delta, S_prev, S_next, C_prev, C_next, multiplier=10000.0, short=True):
    """一天的对冲 PnL。

    头寸：卖出 1 张期权（short）+ 买入 delta 份标的

        期权腿：short 时 = -(C_next - C_prev)
        标的腿：delta * (S_next - S_prev)

    multiplier: 50ETF 期权 1 张 = 10000 份。
    返回单位：元/张。
    """
    opt = -(C_next - C_prev) if short else (C_next - C_prev)
    stk = delta * (S_next - S_prev)
    return (opt + stk) * multiplier


def gamma_scalp_pnl(delta, S_prev, S_next, C_prev, C_next,
                    multiplier=10000.0):
    """gamma 部分的理论近似：0.5 * Gamma * (dS)^2。

    仅用于对照，不是回测值。
    """
    return 0.5 * delta * (S_next - S_prev) ** 2 * multiplier