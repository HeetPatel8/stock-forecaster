import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

class StockDataFetcher:
    def __init__(self, ticker):
        self.ticker_symbol = ticker.upper()
        self.ticker = yf.Ticker(self.ticker_symbol)

    def get_market_data(self, days=30):
        """Fetches historical price data for the last X days."""
        hist = self.ticker.history(period=f"{days}d")
        return hist

    def get_fundamentals(self):
        """Fetches key fundamental ratios."""
        info = self.ticker.info
        fundamentals = {
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "market_cap": info.get("marketCap"),
            "dividend_yield": info.get("dividendYield"),
            "revenue_growth": info.get("revenueGrowth"),
            "profit_margin": info.get("profitMargins"),
            "debt_to_equity": info.get("debtToEquity"),
            "return_on_equity": info.get("returnOnEquity")
        }
        return fundamentals

    def get_news_headlines(self):
        """Fetches recent news headlines using the more reliable yf.Search (2026 fix)."""
        try:
            # We search specifically for the ticker to get the most relevant news
            search = yf.Search(self.ticker_symbol, news_count=10)
            news = search.news
            
            if not news:
                # Fallback: Search for the company name if the ticker returns nothing
                company_name = self.ticker.info.get('longName', self.ticker_symbol)
                search = yf.Search(company_name, news_count=10)
                news = search.news

            headlines = [item.get('title') for item in news if item.get('title')]
            return headlines
        except Exception as e:
            print(f"Error fetching news: {e}")
            return []

# Quick Test (you can run this file directly to check)
if __name__ == "__main__":
    fetcher = StockDataFetcher("NVDA")
    print(f"--- {fetcher.ticker_symbol} Data ---")
    fundamentals = fetcher.get_fundamentals()
    print(f"Trailing P/E: {fundamentals['pe_ratio']}")
    print(f"Forward P/E: {fundamentals['forward_pe']}")
    print(f"Revenue Growth: {fundamentals['revenue_growth']}")
    print(f"Latest Headlines: {fetcher.get_news_headlines()[:2]}")