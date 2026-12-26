from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .agent import ResearchAgent

app = FastAPI(title="Agentic Financial Research Copilot")
agent = ResearchAgent()


class ResearchRequest(BaseModel):
    question: str


class CompareRequest(BaseModel):
    tickers: list[str]


class Holding(BaseModel):
    ticker: str
    shares: float


class PortfolioRequest(BaseModel):
    holdings: list[Holding]


@app.get("/health")
def health():
    return {"status": "ok", "llm_mode": agent.llm.mode}


@app.get("/tickers")
def tickers():
    from .tools import MOCK_MARKET_DATA

    return {"tickers": sorted(MOCK_MARKET_DATA)}


@app.get("/ticker/{ticker}")
def ticker_profile(ticker: str):
    try:
        return agent.profile(ticker)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/research")
def research(req: ResearchRequest):
    return agent.research(req.question)


@app.post("/compare")
def compare(req: CompareRequest):
    return agent.compare(req.tickers)


@app.get("/valuation-ranking")
def valuation_ranking():
    return agent.valuation_ranking()


@app.get("/screen")
def screen(metric: str = "revenue_growth_pct", descending: bool = True,
           limit: int | None = Query(default=None, ge=1)):
    try:
        return agent.screen(metric=metric, descending=descending, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/portfolio")
def portfolio(req: PortfolioRequest):
    try:
        return agent.portfolio([h.model_dump() for h in req.holdings])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
