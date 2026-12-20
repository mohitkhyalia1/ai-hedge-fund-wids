# Week 1 Notes

## Live run (2026-12-20)

I ran `week1/agent.py` with Groq. It called `get_ratios` for both expected NSE tickers: `TCS.NS` and `INFY.NS`. The Yahoo Finance results returned profit margins of `18.22%` and `16.22%`, respectively. The final JSON included all three expected fields. `numbers_used` labelled each margin with its ticker and preserved the returned values. The verdict said TCS is more profitable than Infosys; that agrees with the retrieved margins. The reasoning also cited those margins, and no `[rejected]` message appeared. This confirms one successful run; it does not guarantee future responses or data availability.

## Limitations

“More profitable” here means a higher net profit margin, not larger total profit. Yahoo's ratios are trailing results, so they are not live financial metrics; values may change over time. I did not independently verify the response against a second data source.

## Mocked tests

Earlier tests used fake Yahoo data and a scripted LLM to check missing-value handling, ticker lookup, number labels, and verdict validation. Those tests are separate from the live run and do not establish that the model will always call tools correctly.
