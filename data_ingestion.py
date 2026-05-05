import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
import sys
import os
import io
import json

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

from config import (
    SYMBOL, LOOKBACK_YEARS, CHUNK_SIZE,
    RAW_DATA_FILE, DATA_DIR, BARS_PER_DAY
)

def initialize_mt5():
                                                                         
    if not mt5.initialize():
        error = mt5.last_error()
        print(f"[ERROR] MT5 initialize() failed: {error}")
        print("Make sure MetaTrader 5 terminal is OPEN and LOGGED IN.")
        sys.exit(1)

    account_info = mt5.account_info()
    if account_info is None:
        print("[ERROR] No account info — are you logged in?")
        mt5.shutdown()
        sys.exit(1)

    print(f"[OK] Connected to MT5")
    print(f"     Broker : {mt5.terminal_info().company}")
    print(f"     Account: {account_info.login}")
    print(f"     Balance: ${account_info.balance:.2f}")
    print(f"     Server : {account_info.server}")
    return True

def detect_symbol(base_symbol="GOLD.i#"):
           
    info = mt5.symbol_info(base_symbol)
    if info is not None:
        if not info.visible:
            mt5.symbol_select(base_symbol, True)
        print(f"[OK] Symbol found: {base_symbol}")
        return base_symbol

    gold_candidates = list(mt5.symbols_get("*GOLD*") or [])
    xau_candidates = list(mt5.symbols_get("*XAU*") or [])
    all_candidates = gold_candidates + xau_candidates

    if not all_candidates:
        print("[ERROR] No Gold/XAUUSD symbol found on this broker.")
        mt5.shutdown()
        sys.exit(1)

    for sym in gold_candidates:
        name = sym.name.upper()
        if "GOLD" in name:
            mt5.symbol_select(sym.name, True)
            print(f"[OK] Symbol auto-detected: {sym.name}")
            return sym.name

    for sym in xau_candidates:
        name = sym.name.upper()
        if "XAUUSD" in name:
            mt5.symbol_select(sym.name, True)
            print(f"[OK] Symbol auto-detected: {sym.name}")
            return sym.name

    sym = all_candidates[0]
    mt5.symbol_select(sym.name, True)
    print(f"[WARNING] Using fallback symbol: {sym.name}")
    return sym.name

def pull_m15_data(symbol, years=3):
           
    timeframe = mt5.TIMEFRAME_M15
    utc_now = datetime.now(timezone.utc)
    start_date = utc_now - timedelta(days=years * 365)

    print(f"\n[INFO] Pulling M15 data for {symbol}")
    print(f"       From: {start_date.strftime('%Y-%m-%d')}")
    print(f"       To  : {utc_now.strftime('%Y-%m-%d')}")

    rates = mt5.copy_rates_range(symbol, timeframe, start_date, utc_now)

    if rates is not None and len(rates) > 0:
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        print(f"[OK] Pulled {len(df):,} bars in single request")
        return df

    print("[INFO] Single request failed/limited, switching to chunked download...")
    all_frames = []
    current_start = start_date

    while current_start < utc_now:
        chunk_end = min(current_start + timedelta(days=90), utc_now)
        rates = mt5.copy_rates_range(symbol, timeframe, current_start, chunk_end)

        if rates is not None and len(rates) > 0:
            chunk_df = pd.DataFrame(rates)
            chunk_df['time'] = pd.to_datetime(chunk_df['time'], unit='s')
            all_frames.append(chunk_df)
            print(f"       Chunk {current_start.strftime('%Y-%m')}: {len(chunk_df):,} bars")

        current_start = chunk_end

    if not all_frames:
        print("[ERROR] No data retrieved. Check symbol and terminal history settings.")
        mt5.shutdown()
        sys.exit(1)

    df = pd.concat(all_frames, ignore_index=True)
    df = df.drop_duplicates(subset=['time']).sort_values('time').reset_index(drop=True)
    print(f"[OK] Total: {len(df):,} bars after dedup")
    return df

def pull_incremental_data(symbol, existing_df):
           
    timeframe = mt5.TIMEFRAME_M15
    utc_now = datetime.now(timezone.utc)
    last_time = existing_df['time'].max()

    start_date = last_time - timedelta(minutes=15)

    print(f"\n[INFO] Incremental pull from {last_time} to {utc_now.strftime('%Y-%m-%d %H:%M')}")

    rates = mt5.copy_rates_range(symbol, timeframe, start_date, utc_now)

    if rates is None or len(rates) == 0:
        print("[INFO] No new bars available")
        return existing_df, 0

    new_df = pd.DataFrame(rates)
    new_df['time'] = pd.to_datetime(new_df['time'], unit='s')

    merged = pd.concat([existing_df, new_df], ignore_index=True)
    merged = merged.drop_duplicates(subset=['time']).sort_values('time').reset_index(drop=True)

    new_bars = len(merged) - len(existing_df)
    print(f"[OK] Added {new_bars:,} new bars (total: {len(merged):,})")

    return merged, new_bars

def data_quality_checks(df):
                                                
    print("\n" + "=" * 60)
    print("DATA QUALITY REPORT")
    print("=" * 60)

    print(f"  Date range  : {df['time'].min()} -> {df['time'].max()}")
    print(f"  Total bars  : {len(df):,}")
    days = (df['time'].max() - df['time'].min()).days
    print(f"  Calendar days: {days}")
    print(f"  Approx years: {days / 365:.1f}")

    ohlcv_cols = ['open', 'high', 'low', 'close', 'tick_volume']
    nan_counts = df[ohlcv_cols].isna().sum()
    if nan_counts.sum() > 0:
        print(f"\n  [WARNING] NaN values found:")
        for col, count in nan_counts.items():
            if count > 0:
                print(f"    {col}: {count}")
    else:
        print(f"  NaN in OHLCV: None ✓")

    zero_vol = (df['tick_volume'] == 0).sum()
    print(f"  Zero-volume bars: {zero_vol} ({zero_vol / len(df) * 100:.2f}%)")

    price_range = df['high'] - df['low']
    extreme_bars = (price_range > price_range.quantile(0.999)).sum()
    print(f"  Extreme range bars (>99.9th pct): {extreme_bars}")

    time_diffs = df['time'].diff().dt.total_seconds() / 60              
    weekday_gaps = time_diffs[(time_diffs > 15) & (time_diffs < 3000)]            
    weekend_gaps = time_diffs[time_diffs >= 3000]
    print(f"  Intra-week gaps (>15min): {len(weekday_gaps)}")
    print(f"  Weekend gaps: {len(weekend_gaps)}")

    bad_ohlc = ((df['high'] < df['low']) |
                (df['high'] < df['open']) |
                (df['high'] < df['close']) |
                (df['low'] > df['open']) |
                (df['low'] > df['close'])).sum()
    print(f"  Invalid OHLC bars: {bad_ohlc}")

    print("=" * 60)

    if len(df) < 30000:
        print(f"\n  [WARNING] Only {len(df):,} bars. Expected ~60K+ for 3 years of M15.")
        print("  Check MT5 terminal: Tools → Options → Charts → Max bars in chart")
        print("  Set to 'Unlimited' and reload history.")

    return df

def run_ingestion():
                                  
    print("=" * 60)
    print("XAUUSD M15 DATA INGESTION")
    print("=" * 60)

    initialize_mt5()

    symbol = detect_symbol(SYMBOL)

    sym_info = mt5.symbol_info(symbol)
    if sym_info:
        print(f"\n  Symbol details:")
        print(f"    Digits     : {sym_info.digits}")
        print(f"    Point      : {sym_info.point}")
        print(f"    Spread     : {sym_info.spread} points")
        print(f"    Trade mode : {sym_info.trade_mode}")

    df = pull_m15_data(symbol, LOOKBACK_YEARS)

    df = data_quality_checks(df)

    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_parquet(RAW_DATA_FILE, index=False)
    print(f"\n[SAVED] {RAW_DATA_FILE}")
    print(f"        Size: {os.path.getsize(RAW_DATA_FILE) / 1024 / 1024:.1f} MB")

    mt5.shutdown()
    print("\n[DONE] MT5 connection closed. Data ingestion complete.")
    return df

if __name__ == "__main__":
    run_ingestion()