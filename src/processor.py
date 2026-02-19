import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import numpy as np

class SentimentProcessor:
    def __init__(self):
        # FinBERT is the gold standard for free financial sentiment
        self.model_name = "ProsusAI/finbert"
        
        # This downloads the model to your machine (only once)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        
        # Create a pipeline for easy inference
        self.nlp = pipeline("sentiment-analysis", model=self.model, tokenizer=self.tokenizer)

    def get_sentiment_score(self, headlines):
        """
        Takes a list of strings and returns a score from -1 (bearish) to 1 (bullish).
        """
        if not headlines:
            return 0.0
        
        results = self.nlp(headlines)
        
        # Convert labels to numerical values
        # Labels are usually: 'positive', 'negative', 'neutral'
        scores = []
        for res in results:
            label = res['label']
            score = res['score']  # Confidence level
            
            if label == 'positive':
                scores.append(score)
            elif label == 'negative':
                scores.append(-score)
            else:
                scores.append(0)
        
        # Return the average sentiment of all headlines
        return float(np.mean(scores))

# Quick Test
if __name__ == "__main__":
    proc = SentimentProcessor()
    test_headlines = [
        "Nvidia stock surges as earnings beat expectations",
        "Market analysts fear upcoming interest rate hikes",
        "Google maintains steady growth in cloud sector"
    ]
    print(f"Test Sentiment Score: {proc.get_sentiment_score(test_headlines)}")