import pandas as pd

class StockPredictor:
    def __init__(self):
        # Weighting factors for our 5-day forecast
        self.sentiment_weight = 0.5  # 60% vibe
        self.fundamental_weight = 0.5  # 40% math
        self.metric_weights = {
            "pe_ratio": 0.25,
            "forward_pe": 0.20,
            "revenue_growth": 0.20,
            "profit_margin": 0.15,
            "debt_to_equity": 0.10,
            "return_on_equity": 0.10,
        }

    def _score_trailing_pe(self, value):
        if value is None:
            return 0.0
        if value < 15:
            return 0.8
        if value < 30:
            return 0.4
        if value < 50:
            return -0.2
        return -0.6

    def _score_forward_pe(self, value):
        if value is None:
            return 0.0
        if value < 14:
            return 0.8
        if value < 25:
            return 0.4
        if value < 40:
            return -0.1
        return -0.5

    def _score_revenue_growth(self, value):
        if value is None:
            return 0.0
        if value > 0.20:
            return 0.8
        if value > 0.08:
            return 0.4
        if value >= 0:
            return 0.1
        if value > -0.10:
            return -0.3
        return -0.7

    def _score_profit_margin(self, value):
        if value is None:
            return 0.0
        if value > 0.20:
            return 0.8
        if value > 0.10:
            return 0.4
        if value >= 0:
            return 0.1
        return -0.6

    def _score_debt_to_equity(self, value):
        if value is None:
            return 0.0
        if value < 40:
            return 0.7
        if value < 100:
            return 0.2
        if value < 200:
            return -0.2
        return -0.6

    def _score_return_on_equity(self, value):
        if value is None:
            return 0.0
        if value > 0.20:
            return 0.8
        if value > 0.12:
            return 0.4
        if value > 0.05:
            return 0.1
        if value >= 0:
            return -0.2
        return -0.6

    def _calculate_fundamental_score(self, fundamentals):
        metric_scores = {
            "pe_ratio": self._score_trailing_pe(fundamentals.get("pe_ratio")),
            "forward_pe": self._score_forward_pe(fundamentals.get("forward_pe")),
            "revenue_growth": self._score_revenue_growth(fundamentals.get("revenue_growth")),
            "profit_margin": self._score_profit_margin(fundamentals.get("profit_margin")),
            "debt_to_equity": self._score_debt_to_equity(fundamentals.get("debt_to_equity")),
            "return_on_equity": self._score_return_on_equity(fundamentals.get("return_on_equity")),
        }

        weighted_sum = 0.0
        total_weight = 0.0
        for metric, score in metric_scores.items():
            weight = self.metric_weights.get(metric, 0.0)
            weighted_sum += score * weight
            total_weight += weight

        final_fund_score = (weighted_sum / total_weight) if total_weight else 0.0
        return final_fund_score, metric_scores

    def calculate_signal(self, sentiment_score, fundamentals, price_history):
        """
        Generates a prediction score from -1 to 1.
        """
        # 1. Fundamental Component (multi-metric)
        fund_score, metric_scores = self._calculate_fundamental_score(fundamentals)

        # 2. Combined Score
        final_score = (sentiment_score * self.sentiment_weight) + \
                      (fund_score * self.fundamental_weight)

        breakdown = {
            "sentiment_score": sentiment_score,
            "fundamental_score": fund_score,
            "metric_scores": metric_scores,
            "weights": {
                "sentiment": self.sentiment_weight,
                "fundamentals": self.fundamental_weight,
                "metric_weights": self.metric_weights,
            },
        }

        # 3. Define the Signal Label
        if final_score > 0.2:
            return "Bullish", final_score, breakdown
        elif final_score < -0.2:
            return "Bearish", final_score, breakdown
        else:
            return "Neutral", final_score, breakdown

# Quick Test
if __name__ == "__main__":
    predictor = StockPredictor()
    # Mock data for testing
    mock_fund = {'pe_ratio': 25}
    mock_sent = 0.7 
    
    signal, strength, _ = predictor.calculate_signal(mock_sent, mock_fund, None)
    print(f"Prediction: {signal} (Strength: {strength:.2f})")