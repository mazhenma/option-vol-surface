# -*- coding: utf-8 -*-
"""
批量抓取 50ETF 期权日频数据，拼成面板

为什么要单独一个脚本：
    50ETF 期权没有「一次拿全链」的接口，必须逐合约拉。
    176 个合约 × 0.8 秒 ≈ 2.3 分钟，所以必须做缓存——
    第二次运行只补新增的合约，不重拉已下载的。

三级缓存：
    data/raw/sse_contract_info.parquet   合约元数据（行权价/类型/到期日/编码）
    data/raw/sse_option_daily.parquet    所有合约的日线（长表）
    data/processed/panel.parquet         最终面板（含 T 和标的价格 S）

用法：
    python scripts/fetch_panel.py            # 增量更新
    python scripts/fetch_panel.py --force    # 强制重拉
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
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")
os.makedirs(RAW, exist_ok=True)
os.makedirs(PROC, exist_ok=True)

UNDERLYING = "510050"
ETF_SINA_CODE = "sh510050"
INFO_PATH = os.path.join(RAW, "sse_contract_info.parquet")
DAILY_PATH = os.path.join(RAW, "sse_option_daily.parquet")
ETF_PATH = os.path.join(RAW, "etf_510050_daily.parquet")
PANEL_PATH = os.path.join(PROC, "panel.parquet")

RETRY = 3
SLEEP = 1.0


def fetch_with_retry(fn, **kwargs):
    last = None
    for i in range(RETRY):
        try:
            return fn(**kwargs)
        except Exception as e:
            last = e
            time.sleep(SLEEP * (i + 1))
    raise last


# ==================================================================
# 1. 合约元数据
# ==================================================================
def load_contract_info(force=False):
    import akshare as ak

    if os.path.exists(INFO_PATH) and not force:
        info = pd.read_parquet(INFO_PATH)
        # 如果今天的合约编码还在，直接用缓存（编码是永久的，不会变）
        if len(info) > 0:
            print(f"[1] 合约元数据：缓存命中 {len(info)} 个")
            return info

    print("[1] 拉合约元数据 ...")
    raw = fetch_with_retry(ak.option_current_day_sse)
    raw = raw[raw["合约交易代码"].astype(str).str.startswith(UNDERLYING)].copy()
    raw["合约编码"] = raw["合约编码"].astype(str)
    raw["行权价"] = pd.to_numeric(raw["行权价"], errors="coerce")
    raw["到期日"] = pd.to_datetime(raw["到期日"], format="%Y%m%d", errors="coerce")
    keep = ["合约编码", "合约交易代码", "合约简称", "类型", "行权价", "到期日", "合约单位"]
    info = raw[keep].dropna(subset=["行权价", "到期日"]).reset_index(drop=True)
    info.to_parquet(INFO_PATH, index=False)
    print(f"    50ETF 合约 {len(info)} 个，已缓存")
    return info


# ==================================================================
# 2. 逐合约日线
# ==================================================================
def load_daily(info, force=False):
    import akshare as ak

    if force or not os.path.exists(DAILY_PATH):
        have = pd.DataFrame(columns=["合约编码", "日期", "开盘", "最高", "最低", "收盘", "成交量"])
    else:
        have = pd.read_parquet(DAILY_PATH)
        print(f"[2] 日线缓存：已有 {len(have)} 行，{have['合约编码'].nunique()} 个合约")

    done = set(have["合约编码"].unique()) if len(have) else set()
    todo = [c for c in info["合约编码"] if c not in done]

    if not todo:
        print("    没有需要新拉的合约")
        return have

    print(f"    需要新拉 {len(todo)} 个合约，预计 {len(todo) * 0.8 / 60:.1f} 分钟")

    frames = []
    t0 = time.time()
    for i, code in enumerate(todo, 1):
        try:
            df = fetch_with_retry(ak.option_sse_daily_sina, symbol=str(code))
            if df is not None and len(df):
                df = df.copy()
                df["合约编码"] = str(code)
                frames.append(df)
        except Exception as e:
            print(f"    [{i}/{len(todo)}] {code} 失败: {type(e).__name__}")

        if i % 20 == 0 or i == len(todo):
            el = time.time() - t0
            eta = el / i * (len(todo) - i)
            print(f"    [{i}/{len(todo)}] 已用 {el:.0f}s，剩余约 {eta:.0f}s")

    if not frames:
        return have

    new = pd.concat(frames, ignore_index=True)
    out = pd.concat([have, new], ignore_index=True) if len(have) else new
    out = out.drop_duplicates(subset=["合约编码", "日期"]).reset_index(drop=True)
    out.to_parquet(DAILY_PATH, index=False)
    print(f"    写入 {len(out)} 行 / {out['合约编码'].nunique()} 个合约")
    return out


# ==================================================================
# 3. 标的价格
# ==================================================================
def load_etf():
    import akshare as ak

    print("[3] 拉 50ETF 价格 ...")
    df = fetch_with_retry(ak.fund_etf_hist_sina, symbol=ETF_SINA_CODE)
    df = df.copy()
    df["日期"] = pd.to_datetime(df["date"])
    df["S"] = pd.to_numeric(df["close"], errors="coerce")
    out = df[["日期", "S"]].dropna()
    out.to_parquet(ETF_PATH, index=False)
    print(f"    {len(out)} 个交易日，最新 {out['日期'].max().date()}，S={out['S'].iloc[-1]:.3f}")
    return out


# ==================================================================
# 4. 拼面板
# ==================================================================
def build_panel(info, daily, etf):
    print("[4] 拼面板 ...")

    d = daily.copy()
    d["日期"] = pd.to_datetime(d["日期"])
    for c in ["开盘", "最高", "最低", "收盘", "成交量"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    p = d.merge(info[["合约编码", "合约交易代码", "类型", "行权价", "到期日"]],
                on="合约编码", how="left")
    p = p.merge(etf, on="日期", how="left")

    p["T"] = (p["到期日"] - p["日期"]).dt.days / 365.0
    p["k_spot"] = np.log(p["行权价"] / p["S"])

    p = p[(p["T"] > 0) & p["S"].notna() & p["收盘"].notna() & (p["收盘"] > 0)]
    p = p.sort_values(["日期", "到期日", "行权价", "类型"]).reset_index(drop=True)

    keep = ["日期", "合约编码", "合约交易代码", "类型", "行权价", "到期日", "T",
            "S", "k_spot", "开盘", "最高", "最低", "收盘", "成交量"]
    p = p[keep]
    p.to_parquet(PANEL_PATH, index=False)
    return p


def main():
    force = "--force" in sys.argv

    info = load_contract_info(force)
    daily = load_daily(info, force)
    etf = load_etf()
    panel = build_panel(info, daily, etf)

    print("\n" + "=" * 76)
    print("面板概况")
    print("=" * 76)
    print(f"  总行数      : {len(panel):,}")
    print(f"  交易日      : {panel['日期'].nunique()}  ({panel['日期'].min().date()} ~ {panel['日期'].max().date()})")
    print(f"  合约数      : {panel['合约编码'].nunique()}")
    print(f"  到期月      : {sorted(panel['到期日'].dt.strftime('%Y-%m-%d').unique())}")
    print(f"  日期×到期月 : {panel.groupby(['日期','到期日']).ngroups} 组")

    print("\n  每个到期月的覆盖:")
    g = panel.groupby("到期日").agg(
        行数=("收盘", "count"),
        交易日数=("日期", "nunique"),
        起始=("日期", "min"),
        最新=("日期", "max"),
        行权价数=("行权价", "nunique"),
        有成交=("成交量", lambda s: int((s > 0).sum())),
    )
    print(g.to_string())

    print("\n  最近一个交易日的截面:")
    last = panel[panel["日期"] == panel["日期"].max()]
    print(f"    {last['日期'].iloc[0].date()}  {len(last)} 个合约")
    print(last.groupby("到期日").agg(
        合约数=("合约编码", "count"),
        剩余天数=("T", lambda s: int(s.iloc[0] * 365)),
        行权价数=("行权价", "nunique"),
    ).to_string())

    print(f"\n  面板已存: {PANEL_PATH}")


if __name__ == "__main__":
    main()