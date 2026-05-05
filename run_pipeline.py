import sys
import os
import io
import time
import pandas as pd
import numpy as np

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    RAW_DATA_FILE, PROCESSED_DATA_FILE, DATA_DIR, RESULTS_DIR,
    BARS_PER_DAY
)

def banner():
    print()
    print("+" + "=" * 58 + "+")
    print("|  XAUUSD M15 MEAN REVERSION -- ML PIPELINE V2            |")
    print("|  Ensemble Model | Precision Optimized | Swing Mode       |")
    print("+" + "=" * 58 + "+")
    print()

def main():
    banner()
    start_time = time.time()
    skip_mt5 = "--skip-mt5" in sys.argv

    print("=" * 60)
    print("STEP 1: DATA INGESTION (M15)")
    print("=" * 60)

    if skip_mt5 and os.path.exists(RAW_DATA_FILE):
        print(f"[SKIP] Using cached data: {RAW_DATA_FILE}")
        df = pd.read_parquet(RAW_DATA_FILE)
        print(f"[OK] Loaded {len(df):,} bars")
    else:
        from data_ingestion import run_ingestion
        df = run_ingestion()

    if df is None or len(df) == 0:
        print("[FATAL] No data available. Exiting.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("STEP 2: FEATURE ENGINEERING V2 (Advanced)")
    print("=" * 60)

    from features_v2 import engineer_features_v2, get_feature_columns
    df, feature_cols = engineer_features_v2(df)

    critical_features = [c for c in feature_cols if any(
        kw in c for kw in ["zscore", "sma", "atr", "bb_", "rsi", "adx"]
    )]
    before = len(df)
    df = df.dropna(subset=critical_features).reset_index(drop=True)
    print(f"[INFO] Dropped {before - len(df):,} warmup rows")
    print(f"[OK] {len(df):,} bars with {len(feature_cols)} features")

    print("\n" + "=" * 60)
    print("STEP 3: LABEL GENERATION (Triple Barrier)")
    print("=" * 60)

    from labels import compute_triple_barrier_labels, filter_tradeable_bars
    df = compute_triple_barrier_labels(df)

    df.to_parquet(PROCESSED_DATA_FILE, index=False)

    df_tradeable = filter_tradeable_bars(df)

    if len(df_tradeable) < 1000:
        print(f"[WARNING] Only {len(df_tradeable)} tradeable bars.")

    feature_cols = get_feature_columns(df_tradeable)
    
    print(f"\n[OK] Filtering for Night Window (17:30 - 03:30 UTC)...")
    df_tradeable["hour_utc"] = df_tradeable["time"].dt.hour + df_tradeable["time"].dt.minute / 60
    df_tradeable = df_tradeable[
        (df_tradeable["hour_utc"] >= 17.5) | (df_tradeable["hour_utc"] <= 3.5)
    ].reset_index(drop=True)
    print(f"[OK] {len(df_tradeable):,} bars remain for night-session training")

    print("\n" + "=" * 60)
    print("STEP 4: MODEL TRAINING V2 (LightGBM + XGBoost Ensemble)")
    print("=" * 60)

    from model_v2 import chronological_split, train_ensemble_v2, EnsemblePredictor

    X_train, y_train, X_val, y_val, X_test, y_test = chronological_split(
        df_tradeable, feature_cols
    )

    for name, y in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
        if y.nunique() < 2:
            print(f"[FATAL] {name} set has only one class. Cannot train.")
            sys.exit(1)

    ensemble_dict, used_features, best_params, feat_imp_per_fold = train_ensemble_v2(
        X_train, y_train, X_val, y_val, feature_cols
    )

    model = EnsemblePredictor(ensemble_dict)

    print("\n" + "=" * 60)
    print("STEP 5: EVALUATION V2")
    print("=" * 60)

    from evaluate import evaluate_model, regime_analysis

    metrics = evaluate_model(
        model,
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        used_features,
        feat_imp_per_fold
    )

    n_total = len(df_tradeable)
    test_start_idx = int(n_total * 0.80)
    df_test_regime = df_tradeable.iloc[test_start_idx:].copy()
    regime_analysis(model, df_test_regime, used_features)

    print("\n" + "=" * 60)
    print("STEP 5.5: TRADE-LEVEL ANALYSIS")
    print("=" * 60)

    test_proba = model.predict_proba(X_test[used_features])[:, 1]
    optimal_threshold = ensemble_dict.get("threshold", 0.60)
    
    print(f"\n  Optimal threshold: {optimal_threshold:.3f}")
    
    test_trades = (test_proba >= optimal_threshold).astype(int)
    n_test_trades = test_trades.sum()
    test_days = len(X_test) / BARS_PER_DAY                    
    
    if n_test_trades > 0:
        win_rate = y_test[test_trades == 1].mean()
        trades_per_day = n_test_trades / max(test_days, 1)
        
        trade_results = y_test[test_trades == 1].values
        max_consec_loss = 0
        current_loss = 0
        for r in trade_results:
            if r == 0:
                current_loss += 1
                max_consec_loss = max(max_consec_loss, current_loss)
            else:
                current_loss = 0
        
        print(f"  Test Period Trades: {n_test_trades:,}")
        print(f"  Test Period Days : {test_days:.0f}")
        print(f"  Trades/Day       : {trades_per_day:.1f}")
        print(f"  Win Rate         : {win_rate:.1%}")
        print(f"  Max Consec Losses: {max_consec_loss}")
        
        trade_confidences = test_proba[test_trades == 1]
        print(f"\n  Confidence Distribution of Taken Trades:")
        print(f"    Mean   : {trade_confidences.mean():.3f}")
        print(f"    Median : {np.median(trade_confidences):.3f}")
        print(f"    Min    : {trade_confidences.min():.3f}")
        print(f"    Max    : {trade_confidences.max():.3f}")

    print("\n" + "=" * 60)
    print("STEP 6: MODEL EXPORT V2")
    print("=" * 60)

    from export_model import export_model

    data_info = {
                : "XAUUSD",
                   : "M15",
                 : "V2_ensemble_M15",
                    : len(df),
                        : len(df_tradeable),
                          : str(df["time"].min()),
                        : str(df["time"].max()),
                    : len(X_train),
                  : len(X_val),
                   : len(X_test),
                           : float(optimal_threshold),
                         : ["LightGBM", "XGBoost", "LogisticRegression_meta"],
    }

    export_model(model, used_features, best_params, metrics, data_info)

    elapsed = time.time() - start_time
    print("\n+" + "=" * 58 + "+")
    print("|  PIPELINE V2 (M15) COMPLETE" + " " * 30 + "|")
    print("+" + "=" * 58 + "+")
    print(f"\n  Total time     : {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"  Data           : {len(df):,} bars -> {len(df_tradeable):,} tradeable")
    print(f"  Features used  : {len(used_features)}")
    print(f"  Model          : LightGBM + XGBoost Ensemble")
    print(f"  Test AUC       : {metrics['test_auc']:.4f}")
    print(f"  Test F1        : {metrics['test_f1']:.4f}")
    print(f"  Overfit?       : {'WARNING: YES' if metrics['overfit_detected'] else 'PASS: NO'}")
    
    if n_test_trades > 0:
        print(f"  Threshold      : {optimal_threshold:.3f}")
        print(f"  Win Rate       : {win_rate:.1%}")
        print(f"  Trades/Day     : {trades_per_day:.1f}")
    
    print(f"\n  Model saved    : models/mean_reversion_lgbm.pkl")
    print(f"  Results        : results/")
    print()

    if metrics["overfit_detected"]:
        print("  [WARNING] MODEL IS OVERFIT. Review before live use.")
    else:
        print("  [PASS] Model passed all overfitting checks.")

if __name__ == "__main__":
    main()