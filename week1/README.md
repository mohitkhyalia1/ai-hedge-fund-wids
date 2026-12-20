# Week 1: First Finance Agent

**Goal:** build an agent that answers "Is TCS more profitable than Infosys right now?" using real data from tools instead of guessing.

## Files

- `agent.py`: the LLM agent. It calls the tools through LangChain and returns a structured answer (verdict, numbers used, reasoning). It also checks the answer against the tool results.
- `tools.py`: `get_price` and `get_ratios`, which fetch the latest price, P/E, profit margin and debt-to-equity from Yahoo Finance using yfinance.
- `notes.md`: notes on what the agent gets right and where it can go wrong.

## Run

From the repo root, after the setup in the main README:

```bash
python week1/agent.py
```

## Concepts covered

- How tool calling works with LangChain
- Structured output with Pydantic
- Getting stock data with yfinance (NSE tickers end in `.NS`)
- Profit margin vs P/E and debt-to-equity
- Why the answer should be checked against the tool results
