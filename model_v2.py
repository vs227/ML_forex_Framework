import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    average_precision_score, classification_report
)
from sklearn.calibration import CalibratedClassifierCV
import warnings
import json
import os

from config import (
    LGBM_PARAMS, EARLY_STOPPING_ROUNDS,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    CV_N_SPLITS, CV_PURGE_BARS, CV_EMBARGO_BARS,
    MAX_TRAIN_VAL_AUC_GAP, MAX_TRAIN_TEST_AUC_GAP,
    MIN_FEATURE_STABILITY, MODELS_DIR
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

def chronological_split(df, feature_cols):
    n = len(df)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]

    X_train = train[feature_cols]
    y_train = train["label"]
    X_val = val[feature_cols]
    y_val = val["label"]
    X_test = test[feature_cols]
    y_test = test["label"]

    print(f"\n  Chronological Split:")
    print(f"  ---------------------")
    print(f"  Train: {len(train):>8,} samples ({TRAIN_RATIO*100:.0f}%) | Positive: {y_train.mean()*100:.1f}%")
    print(f"  Val  : {len(val):>8,} samples ({VAL_RATIO*100:.0f}%) | Positive: {y_val.mean()*100:.1f}%")
    print(f"  Test : {len(test):>8,} samples ({TEST_RATIO*100:.0f}%) | Positive: {y_test.mean()*100:.1f}%")

    return X_train, y_train, X_val, y_val, X_test, y_test

class PurgedWalkForwardCV:
    def __init__(self, n_splits=5, purge_bars=48, embargo_bars=12):
        self.n_splits = n_splits
        self.purge_bars = purge_bars
        self.embargo_bars = embargo_bars

    def split(self, X):
        n = len(X)
        fold_size = n // (self.n_splits + 1)
        for i in range(self.n_splits):
            train_end = fold_size * (i + 1)
            test_start = train_end + self.purge_bars
            test_end = min(test_start + fold_size, n)
            if test_start >= n or test_end <= test_start:
                continue
            train_idx = np.arange(0, train_end)
            test_idx = np.arange(test_start, test_end)
            embargo_start = max(0, train_end - self.embargo_bars)
            train_idx = train_idx[train_idx < embargo_start]
            if len(train_idx) == 0 or len(test_idx) == 0:
                continue
            yield train_idx, test_idx

    def get_n_splits(self):
        return self.n_splits

def analyze_feature_stability(feature_importances_per_fold, feature_cols, top_n=25):
    n_folds = len(feature_importances_per_fold)
    feature_appearances = {}
    for fold_idx, importances in enumerate(feature_importances_per_fold):
        top_features = importances.nlargest(top_n).index.tolist()
        for feat in top_features:
            if feat not in feature_appearances:
                feature_appearances[feat] = 0
            feature_appearances[feat] += 1

    stable_features = [f for f, count in feature_appearances.items()
                       if count >= MIN_FEATURE_STABILITY]
    unstable_features = [f for f, count in feature_appearances.items()
                         if count < MIN_FEATURE_STABILITY]

    print(f"\n  Feature Stability Analysis (top-{top_n} across {n_folds} folds):")
    print(f"  -----------------------------------------")
    print(f"  Stable features (>={MIN_FEATURE_STABILITY}/{n_folds} folds): {len(stable_features)}")
    print(f"  Unstable features: {len(unstable_features)}")

    if stable_features:
        print(f"\n  Top stable features:")
        for f in sorted(stable_features, key=lambda x: -feature_appearances.get(x, 0))[:20]:
            print(f"    [STABLE] {f} ({feature_appearances[f]}/{n_folds} folds)")

    return stable_features, unstable_features, feature_appearances

def precision_at_recall(y_true, y_proba, min_recall=0.10):
    thresholds = np.arange(0.40, 0.85, 0.01)
    best_precision = 0
    best_threshold = 0.5
    
    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        if pred.sum() == 0:
            continue
        prec = precision_score(y_true, pred, zero_division=0)
        rec = recall_score(y_true, pred, zero_division=0)
        if rec >= min_recall and prec > best_precision:
            best_precision = prec
            best_threshold = t
    
    return best_precision, best_threshold

def train_ensemble_v2(X_train, y_train, X_val, y_val, feature_cols):
    print("\n" + "=" * 60)
    print("MODEL TRAINING V2 -- LightGBM + XGBoost Ensemble")
    print("=" * 60)

    cv = PurgedWalkForwardCV(
        n_splits=CV_N_SPLITS,
        purge_bars=CV_PURGE_BARS,
        embargo_bars=CV_EMBARGO_BARS
    )

    pos_count = y_train.sum()
    neg_count = len(y_train) - pos_count
    scale_pos = neg_count / max(pos_count, 1)

    feature_importances_per_fold = []
    lgbm_base_params = LGBM_PARAMS.copy()
    lgbm_base_params["scale_pos_weight"] = scale_pos

    for train_idx, test_idx in cv.split(X_train):
        X_f_train = X_train.iloc[train_idx]
        y_f_train = y_train.iloc[train_idx]
        X_f_test = X_train.iloc[test_idx]
        y_f_test = y_train.iloc[test_idx]

        if y_f_train.nunique() < 2 or y_f_test.nunique() < 2:
            continue

        fold_model = lgb.LGBMClassifier(**lgbm_base_params)
        fold_model.fit(
            X_f_train, y_f_train,
            eval_set=[(X_f_test, y_f_test)],
            callbacks=[
                lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                lgb.log_evaluation(period=0)
            ]
        )
        importance = pd.Series(fold_model.feature_importances_, index=feature_cols)
        feature_importances_per_fold.append(importance)

    stable_features, unstable_features, feat_apps = analyze_feature_stability(
        feature_importances_per_fold, feature_cols
    )

    use_cols = feature_cols
    
    lgbm_model = lgb.LGBMClassifier(**LGBM_PARAMS)
    lgbm_model.fit(
        X_train[use_cols], y_train,
        eval_set=[(X_val[use_cols], y_val)],
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(period=0)
        ]
    )

    xgb_params = {
        "max_depth": 4,
        "learning_rate": 0.01,
        "n_estimators": 2000,
        "min_child_weight": 200,
        "subsample": 0.7,
        "colsample_bytree": 0.6,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "random_state": 42,
    }

    xgb_model = xgb.XGBClassifier(**xgb_params)
    xgb_model.fit(X_train[use_cols], y_train, eval_set=[(X_val[use_cols], y_val)], verbose=False)

    lgbm_train_pred = lgbm_model.predict_proba(X_train[use_cols])[:, 1]
    lgbm_val_pred = lgbm_model.predict_proba(X_val[use_cols])[:, 1]
    xgb_train_pred = xgb_model.predict_proba(X_train[use_cols])[:, 1]
    xgb_val_pred = xgb_model.predict_proba(X_val[use_cols])[:, 1]

    stack_train = np.column_stack([lgbm_train_pred, xgb_train_pred])
    stack_val = np.column_stack([lgbm_val_pred, xgb_val_pred])

    meta_model = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    meta_model.fit(stack_train, y_train)

    ensemble = {
        "lgbm": lgbm_model,
        "xgb": xgb_model,
        "meta": meta_model,
        "threshold": 0.60,
    }

    return ensemble, use_cols, LGBM_PARAMS, feature_importances_per_fold

class EnsemblePredictor:
    def __init__(self, ensemble_dict):
        self.lgbm = ensemble_dict["lgbm"]
        self.xgb = ensemble_dict["xgb"]
        self.meta = ensemble_dict["meta"]
        self.threshold = ensemble_dict.get("threshold", 0.60)
    
    def predict_proba(self, X):
        lgbm_pred = self.lgbm.predict_proba(X)[:, 1]
        xgb_pred = self.xgb.predict_proba(X)[:, 1]
        stack = np.column_stack([lgbm_pred, xgb_pred])
        meta_pred = self.meta.predict_proba(stack)[:, 1]
        return np.column_stack([1 - meta_pred, meta_pred])
    
    def predict(self, X):
        proba = self.predict_proba(X)[:, 1]
        return (proba >= self.threshold).astype(int)

if __name__ == "__main__":
    print("Model V2 module loaded.")