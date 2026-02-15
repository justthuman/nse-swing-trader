import logging
from typing import Optional

import pandas as pd

from src.models.base import BaseModel, Signal

logger = logging.getLogger(__name__)


class EnsembleModel(BaseModel):
    """Ensemble model that combines signals from multiple sub-models.

    Aggregates BUY signals using weighted confidence voting and requires
    a minimum number of agreeing models. Exit decisions are based on
    majority weighted vote.
    """

    def __init__(
        self,
        models: list[BaseModel],
        weights: dict[str, float] = None,
    ):
        super().__init__(name="ensemble")
        self.models = models

        if weights is None:
            # Equal weights for all models
            equal_weight = 1.0 / len(models)
            self.weights = {m.name: equal_weight for m in models}
        else:
            self.weights = self._normalize_weights(weights)

    @staticmethod
    def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
        """Normalize weights so they sum to 1.0."""
        total = sum(weights.values())
        if total == 0:
            # Fallback to equal weights
            equal = 1.0 / len(weights)
            return {k: equal for k in weights}
        return {k: v / total for k, v in weights.items()}

    def generate_signals(
        self, df: pd.DataFrame, tradingsymbol: str, instrument_token: int
    ) -> list[Signal]:
        """Generate BUY signal based on weighted agreement across sub-models.

        Process:
            1. Collect signals from all sub-models.
            2. For BUY signals: compute weighted confidence.
            3. Trade only when weighted_confidence > 0.6 AND at least 2 models
               agree on BUY.
            4. Final signal uses average stop_loss and target from agreeing
               models.
        """
        all_buy_signals: list[tuple[str, Signal]] = []

        for model in self.models:
            try:
                signals = model.generate_signals(
                    df, tradingsymbol, instrument_token
                )
                for signal in signals:
                    if signal.direction == "BUY":
                        all_buy_signals.append((model.name, signal))
            except Exception as e:
                logger.warning(
                    "Model %s failed for %s: %s",
                    model.name, tradingsymbol, e,
                )
                continue

        if len(all_buy_signals) < 2:
            return []

        # Compute weighted confidence
        weighted_confidence = 0.0
        total_weight_agreeing = 0.0
        stop_losses = []
        targets = []
        entry_prices = []
        model_details = {}

        for model_name, signal in all_buy_signals:
            weight = self.weights.get(model_name, 0.0)
            weighted_confidence += weight * signal.confidence
            total_weight_agreeing += weight

            if signal.stop_loss is not None:
                stop_losses.append(signal.stop_loss)
            if signal.target is not None:
                targets.append(signal.target)
            if signal.entry_price is not None:
                entry_prices.append(signal.entry_price)

            model_details[model_name] = {
                "confidence": signal.confidence,
                "weight": weight,
            }

        if weighted_confidence <= 0.6:
            return []

        # Compute average stop_loss and target from agreeing models
        avg_stop_loss = (
            round(sum(stop_losses) / len(stop_losses), 2)
            if stop_losses
            else None
        )
        avg_target = (
            round(sum(targets) / len(targets), 2) if targets else None
        )
        avg_entry = (
            round(sum(entry_prices) / len(entry_prices), 2)
            if entry_prices
            else None
        )

        # Weighted average confidence
        if total_weight_agreeing > 0:
            final_confidence = weighted_confidence / total_weight_agreeing
        else:
            final_confidence = weighted_confidence

        # Re-scale so confidence reflects the total weighted agreement
        final_confidence = weighted_confidence

        return [
            Signal(
                instrument_token=instrument_token,
                tradingsymbol=tradingsymbol,
                direction="BUY",
                confidence=round(final_confidence, 4),
                model_name=self.name,
                stop_loss=avg_stop_loss,
                target=avg_target,
                entry_price=avg_entry,
                metadata={
                    "models_agreeing": len(all_buy_signals),
                    "total_models": len(self.models),
                    "weighted_confidence": round(weighted_confidence, 4),
                    "model_details": model_details,
                },
            )
        ]

    def generate_exit_signals(
        self, df: pd.DataFrame, position: dict
    ) -> Optional[Signal]:
        """Generate SELL signal when majority of sub-models (by weight) vote
        to exit.

        Exit condition:
            - More than 50% of total weight votes SELL.
        """
        sell_weight = 0.0
        total_weight = 0.0
        sell_confidences = []
        sell_reasons = []

        for model in self.models:
            weight = self.weights.get(model.name, 0.0)
            total_weight += weight

            try:
                exit_signal = model.generate_exit_signals(df, position)
                if exit_signal is not None and exit_signal.direction == "SELL":
                    sell_weight += weight
                    sell_confidences.append(exit_signal.confidence)
                    reason = (
                        exit_signal.metadata.get("reason", "unknown")
                        if exit_signal.metadata
                        else "unknown"
                    )
                    sell_reasons.append(f"{model.name}:{reason}")
            except Exception as e:
                logger.warning(
                    "Model %s exit check failed for %s: %s",
                    model.name, position.get("tradingsymbol", "?"), e,
                )
                continue

        # Majority by weight must vote SELL
        if total_weight > 0 and (sell_weight / total_weight) > 0.5:
            avg_confidence = (
                sum(sell_confidences) / len(sell_confidences)
                if sell_confidences
                else 0.5
            )
            return Signal(
                instrument_token=position["instrument_token"],
                tradingsymbol=position["tradingsymbol"],
                direction="SELL",
                confidence=round(avg_confidence, 4),
                model_name=self.name,
                entry_price=position.get("entry_price"),
                metadata={
                    "reason": "majority_exit",
                    "sell_weight_pct": round(
                        sell_weight / total_weight * 100, 1
                    ),
                    "sell_reasons": sell_reasons,
                },
            )

        return None

    def update_weights(self, model_performance: dict[str, float]) -> None:
        """Rebalance model weights proportional to Sharpe ratio.

        Args:
            model_performance: dict of model_name -> sharpe_ratio.
                Models with higher Sharpe ratios get more weight.
                Minimum weight of 0.1 is enforced to prevent any model
                from being completely excluded.
        """
        new_weights = {}
        min_weight = 0.1

        for model in self.models:
            sharpe = model_performance.get(model.name, 0.0)
            # Use max(0, sharpe) to avoid negative weights; floor at min_weight
            new_weights[model.name] = max(min_weight, max(0.0, sharpe))

        self.weights = self._normalize_weights(new_weights)

        logger.info("Updated ensemble weights: %s", self.weights)
