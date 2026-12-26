from fastapi.testclient import TestClient

from app.agent import ResearchAgent
from app.main import app
from app.tools import MarketDataTool


def test_market_data_tool_known_and_unknown():
    tool = MarketDataTool()
    assert tool.run("ACME")["price"] == 182.40
    assert "error" in tool.run("NOPE")


def test_agent_research_offline():
    result = ResearchAgent().research("How is ACME growing and what are its margins?")
    assert result["llm_mode"] == "mock"
    assert result["evidence"]["documents"], "expected document evidence"
    assert result["evidence"]["market_data"][0]["ticker"] == "ACME"
    assert result["answer"]


def test_api_health_and_research():
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    resp = client.post("/research", json={"question": "Tell me about GLOBEX valuation"})
    assert resp.status_code == 200
    assert resp.json()["evidence"]["market_data"][0]["ticker"] == "GLOBEX"


def test_agent_compare_tickers():
    result = ResearchAgent().compare(["ACME", "GLOBEX", "INITECH"])
    assert [r["ticker"] for r in result["tickers"]] == ["ACME", "GLOBEX", "INITECH"]
    # GLOBEX has the lowest P/E (15.8); INITECH grows fastest (18.9%); ACME is priciest.
    assert result["summary"] == {
        "lowest_pe": "GLOBEX",
        "highest_revenue_growth": "INITECH",
        "highest_price": "ACME",
    }


def test_agent_compare_with_unknown_ticker():
    result = ResearchAgent().compare(["ACME", "NOPE"])
    assert "error" in result["tickers"][1]
    assert result["summary"]["lowest_pe"] == "ACME"


def test_api_tickers_and_compare():
    client = TestClient(app)
    assert client.get("/tickers").json() == {"tickers": ["ACME", "GLOBEX", "INITECH"]}
    resp = client.post("/compare", json={"tickers": ["ACME", "GLOBEX"]})
    assert resp.status_code == 200
    assert resp.json()["summary"]["highest_revenue_growth"] == "ACME"


def test_agent_screen_ranks_by_metric():
    agent = ResearchAgent()
    by_growth = agent.screen()
    assert [r["ticker"] for r in by_growth["ranked"]] == ["INITECH", "ACME", "GLOBEX"]
    by_pe_low_first = agent.screen(metric="pe_ratio", descending=False)
    assert [r["ticker"] for r in by_pe_low_first["ranked"]] == ["GLOBEX", "ACME", "INITECH"]
    assert [r["ticker"] for r in agent.screen(limit=1)["ranked"]] == ["INITECH"]
    try:
        agent.screen(metric="market_cap")
        raise AssertionError("expected ValueError for unknown metric")
    except ValueError:
        pass


def test_agent_profile_derived_metrics():
    profile = ResearchAgent().profile("globex")
    assert profile["ticker"] == "GLOBEX"
    # Earnings yield = 100 * EPS / price = 100 * 4.06 / 64.20; PEG = 15.8 / 6.1.
    assert profile["earnings_yield_pct"] == 6.32
    assert profile["peg_ratio"] == 2.59
    assert profile["valuation_label"] == "expensive relative to growth"
    # ACME: PEG = 24.1 / 12.5 = 1.93 -> fairly valued.
    assert ResearchAgent().profile("ACME")["valuation_label"] == (
        "fairly valued relative to growth"
    )
    try:
        ResearchAgent().profile("NOPE")
        raise AssertionError("expected ValueError for unknown ticker")
    except ValueError:
        pass


def test_api_ticker_profile_and_unknown():
    client = TestClient(app)
    resp = client.get("/ticker/INITECH")
    assert resp.status_code == 200
    # INITECH: PEG = 31.4 / 18.9 = 1.66 -> fairly valued.
    assert resp.json()["peg_ratio"] == 1.66
    assert client.get("/ticker/NOPE").status_code == 404


def test_api_screen_and_bad_metric():
    client = TestClient(app)
    resp = client.get("/screen", params={"metric": "eps"})
    assert resp.status_code == 200
    assert resp.json()["ranked"][0]["ticker"] == "ACME"
    assert client.get("/screen", params={"metric": "nope"}).status_code == 400


def test_valuation_ranking_orders_by_peg():
    result = ResearchAgent().valuation_ranking()
    assert result["ranked_by"] == "peg_ratio"
    # PEG: INITECH 31.4/18.9=1.66, ACME 24.1/12.5=1.93, GLOBEX 15.8/6.1=2.59.
    assert [(r["ticker"], r["peg_ratio"]) for r in result["ranked"]] == [
        ("INITECH", 1.66),
        ("ACME", 1.93),
        ("GLOBEX", 2.59),
    ]
    assert result["ranked"][0]["valuation_label"] == (
        "fairly valued relative to growth"
    )
    client = TestClient(app)
    resp = client.get("/valuation-ranking")
    assert resp.status_code == 200
    assert resp.json()["ranked"][0]["ticker"] == "INITECH"


def test_agent_portfolio_weights_and_weighted_metrics():
    agent = ResearchAgent()
    # Repeat tickers merge: 6 + 4 ACME shares = 10, plus 10 GLOBEX.
    result = agent.portfolio([
        {"ticker": "acme", "shares": 6},
        {"ticker": "GLOBEX", "shares": 10},
        {"ticker": "ACME", "shares": 4},
    ])
    # ACME 10 x 182.40 = 1824.00; GLOBEX 10 x 64.20 = 642.00; total 2466.00.
    assert result["total_value"] == 2466.00
    assert [(p["ticker"], p["shares"], p["weight_pct"]) for p in result["positions"]] == [
        ("ACME", 10.0, 73.97),
        ("GLOBEX", 10.0, 26.03),
    ]
    assert result["weighted_pe_ratio"] == 21.94
    assert result["weighted_revenue_growth_pct"] == 10.83
    for bad in ([], [{"ticker": "NOPE", "shares": 1}], [{"ticker": "ACME", "shares": 0}]):
        try:
            agent.portfolio(bad)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_api_portfolio_and_bad_holding():
    client = TestClient(app)
    resp = client.post("/portfolio", json={"holdings": [{"ticker": "ACME", "shares": 2}]})
    assert resp.status_code == 200
    assert resp.json()["total_value"] == 364.80
    assert resp.json()["positions"][0]["weight_pct"] == 100.0
    bad = client.post("/portfolio", json={"holdings": [{"ticker": "NOPE", "shares": 1}]})
    assert bad.status_code == 400
