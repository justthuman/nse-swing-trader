#!/usr/bin/env python3
"""Monthly model retraining. Scheduled for 1st of each month at 5 PM IST."""
import sys
import logging
import traceback
from pathlib import Path
from datetime import datetime, timezone, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import settings, setup_logging
from src.auth.kite_auth import KiteAuthenticator
from src.data.database import get_connection
from src.data.universe import UniverseSelector
from src.features.pipeline import FeaturePipeline
from src.models.xgboost_model import XGBoostModel
from src.models.registry import save_model, load_model
from backtest.labeling import triple_barrier_label, create_binary_labels
from backtest.walk_forward import WalkForwardAnalyzer
from backtest.engine import BacktestEngine
from backtest.performance import calculate_metrics
from src.notifications.telegram import TelegramNotifier
from src.monitoring.trade_journal import TradeJournal

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

def main():
    setup_logging()
    notifier = TelegramNotifier()
    journal = TradeJournal()

    try:
        journal.log_system_event("INFO", "train_models", "Starting monthly model retraining")

        # Authenticate and get data
        auth = KiteAuthenticator()
        kite = auth.get_kite()

        universe = UniverseSelector(kite)
        tokens = universe.get_universe()

        conn = get_connection()
        pipeline = FeaturePipeline(conn)

        # Collect training data from all stocks
        logger.info("Collecting training data...")
        all_features = []
        all_labels = []

        for token in tokens:
            df = pipeline.compute_for_stock(token)
            if df is None or len(df) < 100:
                continue

            # Generate labels
            labels = triple_barrier_label(df)
            binary_labels = create_binary_labels(labels)

            # Extract feature columns
            feature_cols = XGBoostModel.FEATURE_COLUMNS
            available_cols = [c for c in feature_cols if c in df.columns]
            if len(available_cols) < len(feature_cols) * 0.8:
                continue

            features = df[available_cols].copy()
            features["label"] = binary_labels
            features = features.dropna()

            if len(features) > 50:
                all_features.append(features[available_cols])
                all_labels.append(features["label"])

        conn.close()

        if not all_features:
            logger.warning("No training data collected!")
            notifier.send_error("Model retraining failed: no training data", module="train_models")
            return

        X = pd.concat(all_features, ignore_index=True)
        y = pd.concat(all_labels, ignore_index=True)
        logger.info(f"Training data: {len(X)} samples, {len(X.columns)} features")
        logger.info(f"Label distribution: {y.value_counts().to_dict()}")

        # Train new model
        logger.info("Training XGBoost model...")
        model = XGBoostModel()

        # Simple train/val split (80/20) - walk-forward is for evaluation
        split_idx = int(len(X) * 0.8)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]

        model.train(X_train, y_train, X_val, y_val)

        # Evaluate
        val_proba = model.predict_proba(X_val)
        val_preds = (val_proba > 0.5).astype(int)
        accuracy = (val_preds == y_val.values).mean()
        logger.info(f"Validation accuracy: {accuracy:.4f}")

        # Compare with previous model
        version = datetime.now().strftime("%Y-%m")
        metadata = {
            "training_samples": len(X),
            "features": list(X.columns),
            "val_accuracy": float(accuracy),
            "label_distribution": y.value_counts().to_dict(),
            "trained_at": datetime.now().isoformat(),
        }

        try:
            old_model = load_model("xgboost_ml")
            if old_model is not None:
                old_proba = old_model.predict_proba(X_val)
                old_preds = (old_proba > 0.5).astype(int)
                old_accuracy = (old_preds == y_val.values).mean()
                logger.info(f"Previous model accuracy: {old_accuracy:.4f}")

                if accuracy < old_accuracy - 0.02:  # New model significantly worse
                    logger.warning(f"New model worse ({accuracy:.4f} vs {old_accuracy:.4f}). Keeping old model.")
                    notifier.send(f"⚠️ Model retraining: new model worse ({accuracy:.3f} vs {old_accuracy:.3f}). Old model retained.")
                    journal.log_system_event("WARNING", "train_models",
                        f"New model rejected: {accuracy:.4f} vs old {old_accuracy:.4f}")
                    return
        except Exception:
            logger.info("No previous model found, saving new model.")

        # Save new model
        save_model(model.model, "xgboost_ml", metadata)

        msg = f"✅ Model retrained\nAccuracy: {accuracy:.3f}\nSamples: {len(X)}\nVersion: {version}"
        notifier.send(msg)
        journal.log_system_event("INFO", "train_models", f"Model saved. Accuracy={accuracy:.4f}")
        logger.info("Model retraining complete!")

    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        logger.critical(f"Model retraining failed: {error_msg}")
        notifier.send_error(error_msg, module="train_models")
        journal.log_system_event("CRITICAL", "train_models", error_msg)
        sys.exit(1)

if __name__ == "__main__":
    main()
