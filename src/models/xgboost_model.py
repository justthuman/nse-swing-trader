import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.models.base import BaseModel, Signal

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "return_1d",
    "return_3d",
    "return_5d",
    "return_10d",
    "RSI_14",
    "rsi_roc",
    "MACD_histogram",
    "macdh_roc",
    "BB_pctb",
    "ADX_14",
    "volume_ratio",
    "volume_spike",
    "atr_pct",
    "dist_ema50",
    "day_of_week",
    "obv_change_10",
]


class XGBoostModel(BaseModel):
    """XGBoost-based binary classifier for swing trade signal generation.

    Uses a trained XGBoost model to predict the probability of a profitable
    swing trade. Features are derived from technical indicators and price
    action patterns.
    """

    def __init__(self):
        super().__init__(name="xgboost_ml")
        self.model = None
        self.feature_columns = FEATURE_COLUMNS

        # Attempt to load latest model from registry
        try:
            from src.models.registry import load_model

            self.model = load_model(self.name)
            if self.model is not None:
                logger.info("Loaded pre-trained XGBoost model from registry.")
        except Exception:
            logger.info(
                "No pre-trained XGBoost model found. Model must be trained "
                "before generating signals."
            )
            self.model = None

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> dict:
        """Train the XGBoost binary classifier.

        Args:
            X: Training features DataFrame with FEATURE_COLUMNS.
            y: Binary target series (1 = profitable trade, 0 = not).
            X_val: Optional validation features for early stopping.
            y_val: Optional validation target for early stopping.

        Returns:
            dict with training metrics (train_logloss, val_logloss if
            validation set provided, feature_importances).
        """
        try:
            import xgboost as xgb
        except ImportError:
            raise ImportError(
                "xgboost is required for XGBoostModel. "
                "Install it with: pip install xgboost"
            )

        params = {
            "n_estimators": 200,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "logloss",
            "random_state": 42,
            "use_label_encoder": False,
        }

        self.model = xgb.XGBClassifier(**params)

        fit_params = {}
        if X_val is not None and y_val is not None:
            fit_params["eval_set"] = [(X_val, y_val)]
            fit_params["early_stopping_rounds"] = 20
            fit_params["verbose"] = False
        else:
            fit_params["verbose"] = False

        # Ensure we only use the expected feature columns
        X_train = X[self.feature_columns]
        self.model.fit(X_train, y, **fit_params)

        # Collect training metrics
        metrics = {}
        if hasattr(self.model, "evals_result") and self.model.evals_result():
            results = self.model.evals_result()
            if "validation_0" in results:
                metrics["val_logloss"] = results["validation_0"]["logloss"][-1]

        # Feature importances
        importances = dict(
            zip(self.feature_columns, self.model.feature_importances_)
        )
        metrics["feature_importances"] = importances

        logger.info("XGBoost model trained successfully. Metrics: %s", metrics)
        return metrics

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probability of class 1 (profitable trade).

        Args:
            X: Features DataFrame with FEATURE_COLUMNS.

        Returns:
            numpy array of probabilities for class 1.
        """
        if self.model is None:
            raise RuntimeError(
                "Model is not trained. Call train() first or load a saved model."
            )

        X_features = X[self.feature_columns]
        probas = self.model.predict_proba(X_features)
        # Return probability of positive class (class 1)
        return probas[:, 1]

    def generate_signals(
        self, df: pd.DataFrame, tradingsymbol: str, instrument_token: int
    ) -> list[Signal]:
        """Generate BUY signal when model predicts high probability of
        profitable trade.

        Conditions:
            - Model is trained (self.model is not None)
            - Predicted probability > 0.6
        """
        if self.model is None:
            logger.debug(
                "XGBoost model not trained; skipping signal generation for %s.",
                tradingsymbol,
            )
            return []

        if df.empty or len(df) < 1:
            return []

        # Check all feature columns are present
        missing = [c for c in self.feature_columns if c not in df.columns]
        if missing:
            logger.warning(
                "Missing feature columns for %s: %s", tradingsymbol, missing
            )
            return []

        row = df.iloc[-1]

        # Check for NaN in features
        features_row = row[self.feature_columns]
        if features_row.isna().any():
            return []

        # Predict probability
        X = df.iloc[[-1]][self.feature_columns]
        prob = self.predict_proba(X)[0]

        if prob > 0.6:
            close = row["close"]
            atr = row.get("ATR_14", 0)

            stop_loss = close - 2 * atr if atr > 0 else None
            target = close + 3 * atr if atr > 0 else None

            return [
                Signal(
                    instrument_token=instrument_token,
                    tradingsymbol=tradingsymbol,
                    direction="BUY",
                    confidence=round(float(prob), 4),
                    model_name=self.name,
                    stop_loss=round(stop_loss, 2) if stop_loss else None,
                    target=round(target, 2) if target else None,
                    entry_price=round(close, 2),
                    metadata={
                        "probability": round(float(prob), 4),
                        "atr": round(atr, 2) if atr else None,
                    },
                )
            ]

        return []

    def generate_exit_signals(
        self, df: pd.DataFrame, position: dict
    ) -> Optional[Signal]:
        """Generate SELL signal when model probability drops below 0.4 or
        time limit reached.

        Exit conditions:
            - Predicted probability < 0.4 (model no longer confident)
            - days_held >= 10 (time-based exit)
        """
        if self.model is None:
            return None

        if df.empty or len(df) < 1:
            return None

        days_held = position.get("days_held", 0)
        instrument_token = position["instrument_token"]
        tradingsymbol = position["tradingsymbol"]

        # Check for time-based exit first
        if days_held >= 10:
            return Signal(
                instrument_token=instrument_token,
                tradingsymbol=tradingsymbol,
                direction="SELL",
                confidence=0.5,
                model_name=self.name,
                entry_price=position.get("entry_price"),
                metadata={
                    "reason": "time_exit",
                    "days_held": days_held,
                },
            )

        # Check feature availability
        missing = [c for c in self.feature_columns if c not in df.columns]
        if missing:
            return None

        row = df.iloc[-1]
        features_row = row[self.feature_columns]
        if features_row.isna().any():
            return None

        # Predict probability
        X = df.iloc[[-1]][self.feature_columns]
        prob = self.predict_proba(X)[0]

        if prob < 0.4:
            confidence = 1.0 - float(prob)  # Lower prob = higher exit confidence
            return Signal(
                instrument_token=instrument_token,
                tradingsymbol=tradingsymbol,
                direction="SELL",
                confidence=round(confidence, 4),
                model_name=self.name,
                entry_price=position.get("entry_price"),
                metadata={
                    "reason": "low_probability",
                    "probability": round(float(prob), 4),
                    "days_held": days_held,
                },
            )

        return None
