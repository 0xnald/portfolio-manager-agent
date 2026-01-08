"""
Portfolio Manager Agent - LangGraph Implementation
- OpenAI-compatible LLM (OpenRouter supported)
- CoinGecko + DefiLlama public API research
- Understands user intent (hello vs portfolio request)
- Parses: budget, risk, horizon, desired #assets, exclusions, low-cap + good-volume preference
- Enforces: max 1 stablecoin by default
- Adds sources (CoinGecko + DefiLlama) at the end when tokens are listed
"""

from __future__ import annotations

import os
import re
import json
from typing import TypedDict, Annotated, Sequence, Literal, Optional, Set, List, Dict
from urllib.parse import quote_plus

from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

from market_data import MarketDataFetcher
from portfolio_logic import PortfolioAnalyzer

# Load .env reliably (fixes dotenv find_dotenv AssertionError in some contexts)
load_dotenv(dotenv_path=os.path.join(os.getcwd(), ".env"), override=False)


# --------------------------- State ---------------------------

class AgentState(TypedDict, total=False):
    messages: Annotated[Sequence[BaseMessage], add_messages]

    budget: Optional[float]
    risk_level: Optional[str]          # low | medium | high
    time_horizon: Optional[str]        # short | medium | long

    desired_n_assets: Optional[int]
    exclusions_terms: Set[str]
    max_stables: int

    prefer_low_cap: bool
    prefer_good_volume: bool

    portfolio: Optional[dict]
    last_analysis: Optional[dict]


# --------------------------- LLM ---------------------------

def initialize_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    if not api_key:
        raise ValueError("OPENAI_API_KEY is required in .env")

    kwargs = {
        "model": model,
        "temperature": 0.4,
        "api_key": api_key,
    }
    if base_url:
        kwargs["base_url"] = base_url

    return ChatOpenAI(**kwargs)


llm = initialize_llm()
market_data = MarketDataFetcher()
analyzer = PortfolioAnalyzer(market_data)


# --------------------------- Helpers ---------------------------

def _last_user_text(messages: Sequence[BaseMessage]) -> str:
    """Safely get the last user message content as string."""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            c = getattr(m, "content", "")
            if isinstance(c, str):
                return c
            # sometimes content can be list (tool-style); convert to string
            return json.dumps(c, ensure_ascii=False)
    # fallback
    c = getattr(messages[-1], "content", "") if messages else ""
    return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def _parse_budget(text: str) -> Optional[float]:
    t = text.lower()
    patterns = [
        r'\$\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)',
        r'(\d+(?:,\d{3})*(?:\.\d{1,2})?)\s*(?:usd|dollars?)\b',
        r'\b(?:budget|i have|have|invest)\s*(?:about\s*)?\$?\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)\b',
    ]
    for p in patterns:
        m = re.search(p, t)
        if m:
            return float(m.group(1).replace(",", ""))
    return None


def _parse_risk(text: str) -> Optional[str]:
    t = text.lower()
    if any(k in t for k in ["low risk", "conservative", "safe", "minimal risk", "cautious"]):
        return "low"
    if any(k in t for k in ["high risk", "aggressive", "risky", "max risk"]):
        return "high"
    if any(k in t for k in ["medium risk", "moderate", "balanced", "mid risk"]):
        return "medium"
    return None


def _parse_horizon(text: str) -> Optional[str]:
    t = text.lower()
    # explicit months/weeks/years
    if re.search(r"\b(1|2|3)\s*months?\b", t) or "short term" in t or "short-term" in t:
        return "short"
    if re.search(r"\b(4|5|6)\s*months?\b", t) or "medium term" in t or "medium-term" in t:
        return "medium"
    if re.search(r"\b(12|1)\s*years?\b", t) or "long term" in t or "long-term" in t:
        return "long"
    if "week" in t or "weeks" in t:
        return "short"
    if "month" in t or "months" in t:
        return "medium"
    if "year" in t or "years" in t:
        return "long"
    return None


def _parse_desired_n_assets(text: str) -> Optional[int]:
    t = text.lower()
    # "10 assets", "12 tokens", "a total of 6 coins"
    m = re.search(r"\b(?:total\s+of\s+)?(\d{1,2})\s*(?:assets?|tokens?|coins?)\b", t)
    if m:
        return int(m.group(1))
    # "make it 10", "i want 10"
    m = re.search(r"\b(?:make\s+it|i\s+want|do)\s+(\d{1,2})\b", t)
    if m and any(w in t for w in ["assets", "tokens", "coins", "portfolio"]):
        return int(m.group(1))
    return None


def _parse_exclusions(text: str) -> Set[str]:
    t = text.lower()
    ex: Set[str] = set()

    # patterns: "exclude X", "remove X", "no X", "don't include X"
    for m in re.finditer(r"\b(?:exclude|remove|without|no|dont include|don't include|do not include)\s+([a-z0-9\-\. ]{2,30})", t):
        term = m.group(1).strip()
        # stop at punctuation
        term = re.split(r"[,\.;:]", term)[0].strip()
        if term:
            ex.add(term)

    # "replace canton" should imply exclude canton as well
    for m in re.finditer(r"\breplace\s+([a-z0-9\-\. ]{2,30})", t):
        term = re.split(r"[,\.;:]", m.group(1).strip())[0].strip()
        if term:
            ex.add(term)

    return ex


def _detect_preferences(text: str) -> Dict[str, bool]:
    t = text.lower()
    prefer_low_cap = bool(re.search(r"\blow\s*cap\b|\bsmall\s*cap\b|\bmid\s*cap\b", t))
    prefer_good_volume = bool(re.search(r"\bgood\s*volume\b|\bhigh\s*volume\b|\bliquid\b|\bliquidity\b", t))
    return {"prefer_low_cap": prefer_low_cap, "prefer_good_volume": prefer_good_volume}


def _is_greeting(text: str) -> bool:
    t = _normalize_text(text)
    # if user only greets or small talk, don't print portfolio
    return t in {"hi", "hello", "hey", "yo", "gm", "good morning", "good evening", "good afternoon"} or \
           bool(re.fullmatch(r"(hi|hello|hey|gm)(\s+there)?[!\.]*", t))


def _is_portfolio_request(text: str) -> bool:
    t = text.lower()
    triggers = [
        "invest", "portfolio", "buy", "allocate", "allocation", "coins", "tokens",
        "what can i invest", "suggest", "recommend", "pick", "choose"
    ]
    return any(x in t for x in triggers)


def _is_followup_portfolio_edit(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in [
        "remove", "exclude", "replace", "swap", "change", "instead", "add", "make it", "increase", "decrease",
        "i want", "i dont want", "don't want", "do not want"
    ])


def _make_sources_links(allocations: List[dict]) -> List[str]:
    links: List[str] = []
    for a in allocations:
        cid = (a.get("id") or "")
        sym = (a.get("asset") or "")
        name = (a.get("name") or sym)

        if cid:
            links.append(f"{name}: https://www.coingecko.com/en/coins/{cid}")
        else:
            q = quote_plus(name or sym)
            links.append(f"{name}: https://www.coingecko.com/en/search?query={q}")

        dl = a.get("defillama") or {}
        slug = dl.get("slug")
        if slug:
            links.append(f"{name} (DefiLlama): https://defillama.com/protocol/{slug}")

    # de-dupe while preserving order
    seen = set()
    out = []
    for x in links:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


# --------------------------- Nodes ---------------------------

def extract_parameters(state: AgentState) -> AgentState:
    messages = state.get("messages", [])
    text = _last_user_text(messages)
    tnorm = _normalize_text(text)

    # init defaults if missing
    state.setdefault("exclusions_terms", set())
    state.setdefault("max_stables", 1)
    state.setdefault("prefer_low_cap", False)
    state.setdefault("prefer_good_volume", False)

    # update budget/risk/horizon if present
    b = _parse_budget(tnorm)
    if b is not None:
        state["budget"] = b

    r = _parse_risk(tnorm)
    if r:
        state["risk_level"] = r

    h = _parse_horizon(tnorm)
    if h:
        state["time_horizon"] = h

    # desired number of assets
    n = _parse_desired_n_assets(tnorm)
    if n:
        state["desired_n_assets"] = n

    # exclusions
    ex = _parse_exclusions(tnorm)
    if ex:
        state["exclusions_terms"] = set(state.get("exclusions_terms") or set()) | ex

    # preferences
    prefs = _detect_preferences(tnorm)
    if prefs["prefer_low_cap"]:
        state["prefer_low_cap"] = True
    if prefs["prefer_good_volume"]:
        state["prefer_good_volume"] = True

    return state


def route(state: AgentState) -> Literal["smalltalk", "gather", "analyze", "followup"]:
    messages = state.get("messages", [])
    text = _last_user_text(messages)
    tnorm = _normalize_text(text)

    # smalltalk should not trigger portfolio
    if _is_greeting(tnorm) and not _is_portfolio_request(tnorm):
        return "smalltalk"

    # if user is editing portfolio and we have one, do followup
    if _is_followup_portfolio_edit(tnorm) and state.get("portfolio") is not None:
        # even followup might change budget/n-assets; treat as analyze (rebuild)
        return "analyze"

    # if not a portfolio request, just answer normally
    if not _is_portfolio_request(tnorm):
        return "smalltalk"

    # portfolio request: need budget
    if state.get("budget") is None:
        return "gather"

    # defaults for missing optional fields
    if state.get("risk_level") is None:
        state["risk_level"] = "medium"
    if state.get("time_horizon") is None:
        state["time_horizon"] = "medium"

    return "analyze"


def smalltalk(state: AgentState) -> AgentState:
    messages = state.get("messages", [])
    user_text = _last_user_text(messages)

    system_prompt = (
        "You are a helpful assistant for a crypto portfolio manager app.\n"
        "If the user is greeting or chatting, respond naturally.\n"
        "Only talk about portfolio recommendations if the user asks for investing/portfolio.\n"
        "Keep it short and friendly."
    )

    prompt = [SystemMessage(content=system_prompt), HumanMessage(content=user_text)]
    resp = llm.invoke(prompt)
    state["messages"] = list(messages) + [AIMessage(content=resp.content)]
    return state


def gather_information(state: AgentState) -> AgentState:
    messages = state.get("messages", [])

    system_prompt = (
        "You are a professional portfolio manager assistant.\n"
        "Ask for the user's investment budget. Be brief and friendly.\n"
        "Do NOT ask for risk level or horizon unless the user mentions them.\n"
        "Do NOT output any portfolio yet."
    )
    prompt = [SystemMessage(content=system_prompt), *messages]
    resp = llm.invoke(prompt)
    state["messages"] = list(messages) + [AIMessage(content=resp.content)]
    return state


def analyze_and_recommend(state: AgentState) -> AgentState:
    messages = state.get("messages", [])
    budget = float(state.get("budget") or 0)
    risk_level = state.get("risk_level") or "medium"
    time_horizon = state.get("time_horizon") or "medium"

    exclusions_terms = set(state.get("exclusions_terms") or set())
    desired_n_assets = state.get("desired_n_assets")
    max_stables = int(state.get("max_stables") or 1)

    prefer_low_cap = bool(state.get("prefer_low_cap"))
    prefer_good_volume = bool(state.get("prefer_good_volume"))

    # fetch research data
    cg_market = market_data.get_market_overview()
    trending = market_data.get_trending_coins()
    protocols = market_data.get_defillama_protocols()

    analysis = analyzer.analyze_assets(
        budget=budget,
        risk_level=risk_level,
        time_horizon=time_horizon,
        market_data=cg_market,
        trending_data=trending,
        exclusions_terms=exclusions_terms,
        prefer_low_cap=prefer_low_cap,
        prefer_good_volume=prefer_good_volume,
        defillama_protocols=protocols,
    )

    portfolio = analyzer.generate_portfolio(
        budget=budget,
        risk_level=risk_level,
        analysis=analysis,
        exclusions_terms=exclusions_terms,
        desired_n_assets=desired_n_assets,
        max_stables=max_stables,
    )

    state["portfolio"] = portfolio
    state["last_analysis"] = analysis

    allocations = portfolio.get("allocations", [])
    sources = _make_sources_links(allocations)

    # present nicely, but don't expose backend constraint text
    system_prompt = f"""
You are a professional crypto portfolio manager.

User context (do not restate as "constraints"):
- Budget: ${budget:,.2f}
- Risk: {risk_level}
- Horizon: {time_horizon}
- Desired assets: {desired_n_assets if desired_n_assets else "auto"}
- Preferences: {"low-cap" if prefer_low_cap else ""} {"good-volume" if prefer_good_volume else ""}

Rules:
- If the user asked for low-cap + good volume, prioritize smaller market-cap-rank coins with strong volume/marketcap ratios.
- Default to max 1 stablecoin (already enforced). Do NOT mention “max_stables constraint” in the answer.
- If the user asked to exclude/remove/replace something, make sure it is not included.

Output format:
- Start with a short intro sentence.
- List the allocations as: SYMBOL — $amount (pct%) + 1-line reason.
- End with a short risk note.
- End with a "sources:" section containing the links provided (exactly as given).

Portfolio JSON:
{json.dumps(portfolio, indent=2)}

Analysis highlights (scored_assets top 10):
{json.dumps((analysis.get("scored_assets") or [])[:10], indent=2)}
""".strip()

    user_prompt = "Present the portfolio recommendation clearly and naturally."

    resp = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])

    # append sources (always include if tokens listed)
    final = resp.content.strip()
    if allocations and sources:
        final += "\n\nsources:\n" + "\n".join(f"- {x}" for x in sources)

    state["messages"] = list(messages) + [AIMessage(content=final)]
    return state


# --------------------------- Graph ---------------------------

def create_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("extract", extract_parameters)
    workflow.add_node("smalltalk", smalltalk)
    workflow.add_node("gather", gather_information)
    workflow.add_node("analyze", analyze_and_recommend)

    workflow.set_entry_point("extract")
    workflow.add_conditional_edges(
        "extract",
        route,
        {
            "smalltalk": "smalltalk",
            "gather": "gather",
            "analyze": "analyze",
            "followup": "analyze",
        },
    )

    workflow.add_edge("smalltalk", END)
    workflow.add_edge("gather", END)
    workflow.add_edge("analyze", END)

    return workflow.compile()


# IMPORTANT: your langgraph.json points to ./agent.py:agent
agent = create_graph()

# (optional) also export as `graph` if you ever switch configs
graph = agent
