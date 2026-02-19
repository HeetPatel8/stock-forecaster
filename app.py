import streamlit as st
import pandas as pd
from src.data_loader import StockDataFetcher
from src.processor import SentimentProcessor
from src.predictor import StockPredictor

# --- Page Config ---
st.set_page_config(page_title="AI Stock Vibe-Check", layout="wide")

st.title("📈 Stock Forecast: Sentiment + Fundamentals")
st.markdown("Predicting the next **5 days** using institutional-grade AI and valuation logic.")

# --- Session State ---
if "recent_tickers" not in st.session_state:
    st.session_state.recent_tickers = []
if "ticker_input" not in st.session_state:
    st.session_state.ticker_input = "NVDA"
if "analyze_recent" not in st.session_state:
    st.session_state.analyze_recent = False

# --- Sidebar Inputs ---
ticker = st.sidebar.text_input("Enter Ticker Symbol", key="ticker_input").upper().strip()
analyze_btn = st.sidebar.button("Run Analysis", use_container_width=True)

st.sidebar.divider()
st.sidebar.subheader("Recently Viewed")
if st.session_state.recent_tickers:
    for recent_ticker in st.session_state.recent_tickers:
        if st.sidebar.button(recent_ticker, key=f"recent_{recent_ticker}", use_container_width=True):
            st.session_state.ticker_input = recent_ticker
            st.session_state.analyze_recent = True
            st.rerun()
else:
    st.sidebar.caption("No tickers viewed yet.")

if analyze_btn or st.session_state.analyze_recent:
    st.session_state.analyze_recent = False
    with st.spinner(f"Fetching data and reading news for {ticker}..."):
        # 1. Initialize Classes
        fetcher = StockDataFetcher(ticker)
        processor = SentimentProcessor()
        predictor = StockPredictor()

        # 2. Gather Data
        hist = fetcher.get_market_data()
        funds = fetcher.get_fundamentals()
        headlines = fetcher.get_news_headlines()

        # 3. Process Logic
        sent_score = processor.get_sentiment_score(headlines)
        signal, strength, breakdown = predictor.calculate_signal(sent_score, funds, hist)

    if ticker and ticker not in st.session_state.recent_tickers:
        st.session_state.recent_tickers.insert(0, ticker)
        st.session_state.recent_tickers = st.session_state.recent_tickers[:8]
    elif ticker in st.session_state.recent_tickers:
        st.session_state.recent_tickers.remove(ticker)
        st.session_state.recent_tickers.insert(0, ticker)

    # --- UI Layout ---
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader(f"{ticker} Price Action (Last 30 Days)")
        st.line_chart(hist['Close'])
        
        st.subheader("Latest Headlines")
        for h in headlines:
            st.write(f"- {h}")

    with col2:
        st.subheader("5-Day Forecast")
        color = "green" if signal == "Bullish" else "red" if signal == "Bearish" else "gray"
        st.markdown(f"<h2 style='color: {color};'>{signal}</h2>", unsafe_allow_html=True)
        st.metric("Signal Strength", f"{strength:.2f}")
        st.caption(
            "Signal Strength is the final combined model score (-1 to 1): "
            "it blends sentiment and fundamentals. Higher positive values indicate stronger bullish conviction; "
            "lower negative values indicate stronger bearish conviction."
        )
        st.metric("Fundamental Composite", f"{breakdown['fundamental_score']:.2f}")
        st.caption(
            "Fundamental Composite is the weighted average of normalized fundamental metric scores "
            "(-1 to 1), before sentiment is mixed in. Positive means fundamentals are supportive; "
            "negative means fundamentals are a headwind."
        )

        st.caption("Score range is -1 to 1. Positive favors bullish setups; negative favors bearish setups.")

        st.divider()
        st.subheader("Breakdown")
        st.write(f"**Vibe (Sentiment):** {sent_score:.2f}")
        st.write(f"**Trailing P/E:** {funds.get('pe_ratio', 'N/A')}")
        st.write(f"**Forward P/E:** {funds.get('forward_pe', 'N/A')}")
        st.write(f"**Revenue Growth:** {funds.get('revenue_growth', 'N/A')}")
        st.write(f"**Profit Margin:** {funds.get('profit_margin', 'N/A')}")
        st.write(f"**Debt to Equity:** {funds.get('debt_to_equity', 'N/A')}")
        st.write(f"**Return on Equity:** {funds.get('return_on_equity', 'N/A')}")

        st.divider()
        st.subheader("Normalized Metric Scores")
        metric_labels = {
            "pe_ratio": "Trailing P/E",
            "forward_pe": "Forward P/E",
            "revenue_growth": "Revenue Growth",
            "profit_margin": "Profit Margin",
            "debt_to_equity": "Debt to Equity",
            "return_on_equity": "Return on Equity",
        }

        metrics_table = []
        for metric, metric_score in breakdown["metric_scores"].items():
            raw_value = funds.get(metric)
            weight = breakdown["weights"]["metric_weights"].get(metric, 0)
            weighted_contribution = metric_score * weight
            metrics_table.append(
                {
                    "Metric": metric_labels.get(metric, metric),
                    "Raw Value": raw_value if raw_value is not None else "N/A",
                    "Score (-1 to 1)": round(metric_score, 2),
                    "Weight": round(weight, 2),
                    "Weighted Contribution": round(weighted_contribution, 2),
                }
            )

        st.dataframe(pd.DataFrame(metrics_table), use_container_width=True, hide_index=True)

        with st.expander("How the scoring system works"):
            sentiment_weight = breakdown["weights"].get("sentiment", 0)
            fundamentals_weight = breakdown["weights"].get("fundamentals", 0)
            st.markdown(
                f"""
                **1) Sentiment score**
                - FinBERT reads recent headlines and outputs a score from **-1 to 1**.
                - Positive means headlines are bullish in tone; negative means bearish.

                **2) Fundamental composite**
                - Each fundamental metric is converted into a normalized score from **-1 to 1**.
                - The model applies metric-level weights (shown in the table) and averages them into one composite.

                **3) Final signal strength**
                - Final score = (Sentiment × {sentiment_weight:.2f}) + (Fundamentals × {fundamentals_weight:.2f})
                - If final score > 0.2: **Bullish**
                - If final score < -0.2: **Bearish**
                - Otherwise: **Neutral**

                **How to read weighted contribution**
                - Positive values push the signal up.
                - Negative values push the signal down.
                - Larger absolute values have more influence on the fundamental composite.
                """
            )