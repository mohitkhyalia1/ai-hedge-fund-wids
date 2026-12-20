# AI Hedge Fund | WiDS 6.0

A learning project focused on building a multi-agent AI system for analysing NIFTY 50 stocks.

This is my work for the WiDS 6.0 project run by Sreshtha Lahiri. The full roadmap and weekly assignments are in the [mentor's repo](https://github.com/Sreshthalahiri11/ai-hedge-fund-wids).

## Progress

- **Week 1:** LLM basics, tool calling and a first finance agent. See [`week1/`](week1/).
- **Coming up:** fundamental analysis, sentiment analysis, technical analysis and multi-agent orchestration.

## Setup

macOS / Linux:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Windows PowerShell:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your Groq key to `.env`, or set `LLM_PROVIDER=ollama`.

Then run the Week 1 agent:

```bash
python week1/agent.py
```
