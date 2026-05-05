# Sentinel AI: Advanced Quantitative Trading Framework (XAUUSD)

A professional-grade machine learning framework designed for high-frequency (M15) quantitative analysis and automated execution on XAUUSD (Gold). This project demonstrates an end-to-end ML pipeline, from high-fidelity data ingestion to advanced feature engineering and ensemble model training.

## 🚀 Key Technical Features

### 1. Advanced Feature Engineering Pipeline
*   **Statistical Analysis**: Implementation of Hurst Exponent and Half-Life calculations for mean-reversion detection.
*   **Multi-Timeframe Analysis**: Real-time trend alignment across M15, H1, and H4 horizons.
*   **Volatility-Adaptive Indicators**: Dynamic ATR-based normalization and Z-Score drift analysis.
*   **Economic Context**: Automated news event integration via Forex Factory API and XML parsing.

### 2. Ensemble Machine Learning Architecture
*   **Dual-Model Hybrid**: Combines **LightGBM** (for non-linear pattern recognition) and **XGBoost** (for robust trend estimation).
*   **Meta-Model Stacking**: Integrated Logistic Regression meta-classifier for final signal confidence weighting.
*   **Chronological Validation**: Implements strict time-series cross-validation to prevent look-ahead bias and overfitting.

### 3. Institutional-Grade Execution Logic
*   **Dynamic Risk Management**: Automated lot sizing using a Quarter-Kelly criterion adjusted by model confidence.
*   **Adaptive Volatility Stops**: Proprietary ATR-based dynamic SL/TP placement with micro-managed trailing stops.
*   **Regime Filtering**: Integrated ADX and session-specific thresholds to avoid high-risk low-liquidity environments.

### 4. Automated MLOps
*   **Incremental Retraining**: Automated pipeline for continuous model updates as new market data arrives.
*   **Performance Monitoring**: Comprehensive backtesting suite with simulated slippage, spread variance, and realistic execution modeling.

## 🛠️ Technology Stack
*   **Language**: Python 3.10+
*   **Data Science**: Pandas, NumPy, Scikit-Learn
*   **ML Engines**: LightGBM, XGBoost
*   **Execution Engine**: MetaTrader 5 API integration
*   **Data Format**: High-performance Parquet storage

---

> **Note**: This repository serves as a technical showcase of quantitative engineering and machine learning implementation. Core execution strategies and optimized hyper-parameters are omitted for proprietary reasons.
