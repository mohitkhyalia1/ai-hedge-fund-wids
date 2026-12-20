"""Week 1 tools: functions our agent can call instead of guessing."""
import math

import yfinance as yf
from langchain_core.tools import tool


@tool
def get_price(ticker: str) -> dict:
    """Get the latest closing price and 1-month % change for an NSE stock.
    Use tickers like 'TCS.NS' or 'INFY.NS'."""
    hist = yf.Ticker(ticker).history(period="1mo")
    if hist.empty:
        return {"error": f"No data for {ticker}. Did you add .NS?"}
    last = float(hist["Close"].iloc[-1])
    first = float(hist["Close"].iloc[0])
    return {
        "ticker": ticker,
        "last_close": round(last, 2),
        "change_1m_pct": round((last / first - 1) * 100, 2),
    }


def _finite(value):
    """Return value as a finite float, or None if it is missing or not a usable number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


@tool
def get_ratios(ticker: str) -> dict:
    """Get key financial ratios for an NSE stock (trailing figures from Yahoo Finance):
    P/E, profit margin in percent, and debt-to-equity as reported by Yahoo Finance
    (a percentage, so 10 means 10%, not 10x). A value of null means it is unavailable.
    Use tickers like 'TCS.NS' or 'INFY.NS'."""
    try:
        info = yf.Ticker(ticker).info
    except Exception as e:
        return {"ticker": ticker, "error": f"Could not fetch data for {ticker}: {e}"}
    if not isinstance(info, dict):
        info = {}

    pe = _finite(info.get("trailingPE"))
    margin = _finite(info.get("profitMargins"))
    debt_to_equity = _finite(info.get("debtToEquity"))
    if pe is None and margin is None and debt_to_equity is None:
        return {"ticker": ticker, "error": f"No ratio data for {ticker}. Did you add .NS?"}

    return {
        "ticker": ticker,
        "pe_ratio": None if pe is None else round(pe, 2),
        "profit_margin_pct": None if margin is None else round(margin * 100, 2),
        "debt_to_equity": None if debt_to_equity is None else round(debt_to_equity, 2),
    }


TOOLS = [get_price, get_ratios]
