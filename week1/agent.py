"""Week 1: a tiny finance agent that uses tools and returns structured output."""
import json
import os
import re
import sys

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

sys.path.append(os.path.dirname(__file__))
from tools import TOOLS  # noqa: E402

load_dotenv()


def get_llm():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.1"), temperature=0)
    from langchain_groq import ChatGroq
    return ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)


class Verdict(BaseModel):
    """The agent's final structured answer."""
    verdict: str = Field(description="Short answer to the question")
    numbers_used: dict = Field(description="The exact numbers the answer is based on, copied from tool results and labelled by company")
    reasoning: str = Field(description="One-line explanation")


SYSTEM = (
    "You are a careful equity research analyst covering Indian listed companies. "
    "Never use numbers from memory: get every number by calling a tool. "
    "NSE tickers end in .NS, for example TCS.NS and INFY.NS. "
    "To compare profitability, call get_ratios for every company and compare profit_margin_pct. "
    "P/E is a valuation measure and debt_to_equity is a leverage measure (Yahoo Finance reports it "
    "as a percentage), so neither is a direct measure of profitability. "
    "The figures are trailing Yahoo Finance data, not live data. "
    "If a tool returns an error or a null value you need, say the data is unavailable instead of guessing."
)

# Only used to check that data was fetched for every company the question names.
COMPANY_TICKERS = {"tcs": "TCS.NS", "infosys": "INFY.NS", "infy": "INFY.NS"}


def insufficient(reason: str) -> Verdict:
    return Verdict(
        verdict=f"Insufficient data: {reason}",
        numbers_used={},
        reasoning="No verified comparison could be made from the data retrieved by the tools.",
    )


def numbers_in(text: str) -> list:
    """Signed numbers in a text. '18.22%' -> 18.22, '-5.37%' -> -5.37, '1,234.5' -> 1234.5."""
    text = text.replace("\u2212", "-")  # the real minus sign
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"\d+[\s-]*(?:months?|years?|quarters?|weeks?|days?)\b", "", text, flags=re.I)
    return [float(n) for n in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", text)]


def labelled_numbers(value, label=""):
    """Yield (label, number) from numbers_used. The label is the keys leading to the number."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from labelled_numbers(item, f"{label} {key}")
    elif isinstance(value, list):
        for item in value:
            yield from labelled_numbers(item, label)
    elif isinstance(value, str):
        for number in numbers_in(value):
            yield f"{label} {value}", number
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield label, float(value)


HIGHER = r"more profitable|higher|greater|better|outperforms?|ahead of|beats?|exceeds?|leads?"
LOWER = r"less profitable|lower|smaller|worse|trails?|behind|below|underperforms?"


def claimed_winners(text: str, required: set) -> set:
    """Tickers that the text says have the higher profit margin. Empty if it makes no clear claim."""
    winners = set()
    for sentence in re.split(r"[;!?]|\.(?:\s|$)", text.lower()):
        if "profit" not in sentence and "margin" not in sentence:
            continue  # e.g. a sentence about P/E
        mentions = [(m.start(), COMPANY_TICKERS[m.group()]) for m in re.finditer(r"\b(tcs|infosys|infy)\b", sentence)]
        for cue in re.finditer(rf"\b(?P<high>{HIGHER})\b|\b(?P<low>{LOWER})\b", sentence):
            before = [(pos, t) for pos, t in mentions if pos < cue.start()]
            after = [t for pos, t in mentions if pos > cue.start()]
            if not before:
                continue
            pos, subject = before[-1]
            others = [after[0]] if after else sorted(required - {subject})
            if len(others) != 1 or others[0] == subject:
                continue
            subject_is_higher = cue.group("high") is not None
            if re.search(r"\b(not|never)\b|n't", sentence[pos:cue.start()]):
                subject_is_higher = not subject_is_higher
            winners.add(subject if subject_is_higher else others[0])
    return winners


def check_answer(answer: Verdict, required: set, ratios: dict, usable: list):
    """Return a description of the problem if the answer is not backed by the tool results, else None."""
    def found(number, pool):
        return any(abs(number - p) <= 0.01 for p in pool)  # signs must match too

    own = {}  # ticker -> numbers that appeared in that company's tool results
    for r in usable:
        ticker = str(r["args"].get("ticker", "")).upper()
        own.setdefault(ticker, []).extend(numbers_in(json.dumps(r["result"])))
    retrieved = [n for numbers in own.values() for n in numbers]

    claimed = numbers_in(answer.verdict) + numbers_in(answer.reasoning)
    labelled = {}  # ticker -> numbers_used values labelled with that company
    for label, number in labelled_numbers(answer.numbers_used):
        tickers = {t for alias, t in COMPANY_TICKERS.items() if alias in label.lower()}
        if not tickers:
            claimed.append(number)
        elif not any(found(number, own.get(t, [])) for t in tickers):
            return f"numbers_used has {number} labelled for {'/'.join(sorted(tickers))}, which that company's tool results do not contain."
        elif len(tickers) == 1:
            labelled.setdefault(tickers.pop(), []).append(number)
    unknown = [n for n in claimed if not found(n, retrieved)]
    if unknown:
        return f"the answer contains numbers that no tool returned: {unknown}."

    margins = {t: ratios[t]["profit_margin_pct"] for t in required}
    for ticker, margin in margins.items():  # numbers_used must hold each real margin under its own company
        if not found(margin, labelled.get(ticker, [])):
            return f"numbers_used does not show the profit margin {margin} labelled for {ticker}."

    if len(required) == 2:  # compare the margins ourselves and check the text agrees
        first, second = sorted(required)
        winner = None if margins[first] == margins[second] else (first if margins[first] > margins[second] else second)
        allowed = {winner} - {None}
        said_equal = re.search(r"\b(equal|equally|same|tie|tied|similar|identical)\b", answer.verdict.lower())
        if claimed_winners(answer.verdict, required) != allowed or (winner is None and not said_equal):
            return f"the verdict does not clearly say that {winner or 'neither company'} has the higher profit margin."
        if claimed_winners(answer.reasoning, required) - allowed:
            return "the reasoning contradicts the actual profit margins."
    return None


def run(question: str, max_steps: int = 6) -> Verdict:
    llm = get_llm()
    llm_tools = llm.bind_tools(TOOLS)
    tool_map = {t.name: t for t in TOOLS}
    messages = [SystemMessage(SYSTEM), HumanMessage(question)]

    required = {t for name, t in COMPANY_TICKERS.items() if re.search(rf"\b{name}\b", question.lower())}
    results = []  # every tool call with the result it actually returned
    ratios = {}   # ticker -> get_ratios result

    for _ in range(max_steps):
        ai = llm_tools.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            not_called = sorted(required - ratios.keys())
            if not not_called:
                break
            # Don't accept an answer before every company in the question has been looked up
            messages.append(HumanMessage(f"You have not called get_ratios for {', '.join(not_called)} yet. Call it before answering."))
            continue
        for call in ai.tool_calls:
            print(f"  [tool] {call['name']}({call['args']})")
            try:
                if call["name"] not in tool_map:
                    raise ValueError(f"Unknown tool: {call['name']}")
                result = tool_map[call["name"]].invoke(call["args"])
            except Exception as e:  # bad arguments, network failure, etc.
                result = {"error": str(e)}
            print(f"  [result] {result}")
            results.append({"tool": call["name"], "args": call["args"], "result": result})
            if call["name"] == "get_ratios":
                ratios[str(call["args"].get("ticker", "")).upper()] = result
            messages.append(ToolMessage(content=json.dumps(result, default=str), tool_call_id=call["id"]))

    for ticker in sorted(required):
        margin = ratios.get(ticker, {}).get("profit_margin_pct")
        if margin is None:
            return insufficient(f"no profit margin was retrieved for {ticker}.")
    usable = [r for r in results if isinstance(r["result"], dict) and "error" not in r["result"]]
    if not usable:
        return insufficient("no tool returned usable data.")

    # Second pass: a fresh prompt with the actual tool results as plain text, so the earlier
    # tool-call messages are not replayed and the model has no reason to call tools again.
    answer = llm.with_structured_output(Verdict).invoke([
        SystemMessage(
            SYSTEM + " Answer only from the tool results given. "
            "State in the verdict which company has the higher profit_margin_pct, or that they are equal. "
            "numbers_used must contain each company's profit_margin_pct exactly as returned, with the sign, "
            "using a key that names the company, for example 'TCS.NS profit_margin_pct'. "
            "Do not include calculated values, and do not write any number in the verdict or reasoning "
            "that a tool did not return. If a value you need is null or an error, say the comparison cannot be made."
        ),
        HumanMessage(f"Question: {question}\n\nTool results:\n{json.dumps(results, indent=2, default=str)}"),
    ])

    problem = check_answer(answer, required, ratios, usable)
    if problem:
        print(f"  [rejected] {answer.model_dump_json()}")
        return insufficient(f"the model's answer was rejected because {problem}")
    return answer


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "Is TCS more profitable than Infosys right now?"
    print(f"Q: {q}")
    answer = run(q)
    print(answer.model_dump_json(indent=2))
