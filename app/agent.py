"""Multi-step research agent: plan -> gather (tools) -> synthesize (LLM)."""
from .documents import DocumentStore
from .llm import LLMClient
from .tools import DocumentSearchTool, MarketDataTool


class ResearchAgent:
    def __init__(self, llm: LLMClient | None = None, store: DocumentStore | None = None):
        self.llm = llm or LLMClient()
        self.store = store or DocumentStore.from_file()
        self.market = MarketDataTool()
        self.docs = DocumentSearchTool(self.store)

    def plan(self, question: str) -> list[str]:
        steps = ["search documents for background"]
        for ticker in self.market_tickers(question):
            steps.append(f"fetch market data for {ticker}")
        steps.append("synthesize answer with the LLM")
        return steps

    @staticmethod
    def market_tickers(question: str) -> list[str]:
        from .tools import MOCK_MARKET_DATA

        words = {w.strip(".,?").upper() for w in question.split()}
        return sorted(words & set(MOCK_MARKET_DATA))

    def research(self, question: str) -> dict:
        steps = self.plan(question)
        evidence = {"documents": self.docs.run(question), "market_data": []}
        for ticker in self.market_tickers(question):
            evidence["market_data"].append(self.market.run(ticker))
        prompt = (
            f"Question: {question}\n"
            f"Document evidence: {evidence['documents']}\n"
            f"Market data: {evidence['market_data']}\n"
            "Write a concise research answer grounded only in the evidence above."
        )
        answer = self.llm.complete(prompt)
        return {"question": question, "steps": steps, "evidence": evidence,
                "answer": answer, "llm_mode": self.llm.mode}

    def compare(self, tickers: list[str]) -> dict:
        """Compare tickers side by side and highlight simple leaders.

        Returns the raw market data for each known ticker plus a small
        summary naming the cheapest (lowest P/E), fastest-growing, and
        highest-priced ticker among those compared — useful context a
        researcher would otherwise have to compute by hand.
        """
        rows = [self.market.run(t) for t in tickers]
        known = [r for r in rows if "error" not in r]
        summary: dict = {}
        if known:
            summary = {
                "lowest_pe": min(known, key=lambda r: r["pe_ratio"])["ticker"],
                "highest_revenue_growth": max(
                    known, key=lambda r: r["revenue_growth_pct"]
                )["ticker"],
                "highest_price": max(known, key=lambda r: r["price"])["ticker"],
            }
        return {"tickers": rows, "summary": summary}

    def profile(self, ticker: str) -> dict:
        """Build a single-ticker profile with derived valuation metrics.

        On top of the raw market data, adds two metrics a researcher
        normally computes by hand: earnings yield (EPS / price, as a
        percentage — the inverse of P/E) and the PEG ratio (P/E divided
        by revenue growth), plus a simple valuation label based on PEG.
        Raises ValueError for an unknown ticker.
        """
        row = self.market.run(ticker)
        if "error" in row:
            raise ValueError(f"unknown ticker {ticker.upper()!r}")
        earnings_yield_pct = round(100.0 * row["eps"] / row["price"], 2)
        peg_ratio = round(row["pe_ratio"] / row["revenue_growth_pct"], 2)
        if peg_ratio < 1.0:
            label = "undervalued relative to growth"
        elif peg_ratio <= 2.0:
            label = "fairly valued relative to growth"
        else:
            label = "expensive relative to growth"
        return {
            **row,
            "earnings_yield_pct": earnings_yield_pct,
            "peg_ratio": peg_ratio,
            "valuation_label": label,
        }

    def valuation_ranking(self) -> dict:
        """Rank every ticker by PEG ratio, cheapest relative to growth first.

        Reuses profile() so the ranking carries the same derived metrics
        (earnings yield, PEG, valuation label) a single-ticker lookup
        returns — one call answers "which name is cheapest for its
        growth?" across the whole universe.
        """
        from .tools import MOCK_MARKET_DATA

        ranked = sorted(
            (self.profile(t) for t in MOCK_MARKET_DATA),
            key=lambda r: r["peg_ratio"],
        )
        return {"ranked_by": "peg_ratio", "ranked": ranked}

    def screen(self, metric: str = "revenue_growth_pct", descending: bool = True,
               limit: int | None = None) -> dict:
        """Rank all known tickers by one market metric.

        A simple stock screen: sort every ticker in the mock universe by
        ``metric`` (price, pe_ratio, revenue_growth_pct, or eps) so a
        researcher can quickly see leaders and laggards without fetching
        each ticker one by one. Raises ValueError for an unknown metric.
        """
        from .tools import MOCK_MARKET_DATA

        allowed = {"price", "pe_ratio", "revenue_growth_pct", "eps"}
        if metric not in allowed:
            raise ValueError(f"unknown metric {metric!r}; choose from {sorted(allowed)}")
        rows = [self.market.run(t) for t in sorted(MOCK_MARKET_DATA)]
        ranked = sorted(rows, key=lambda r: r[metric], reverse=descending)
        if limit is not None:
            ranked = ranked[:limit]
        return {"metric": metric, "descending": descending, "ranked": ranked}

    def portfolio(self, holdings: list[dict]) -> dict:
        """Summarize a portfolio of ticker holdings.

        Each holding is ``{"ticker": ..., "shares": ...}``; repeat tickers
        are merged into one position. Returns every position's value and
        weight, the total value, and value-weighted P/E and revenue growth
        so a researcher can judge the whole basket, not just single names.
        Raises ValueError for an empty portfolio, an unknown ticker, or a
        non-positive share count.
        """
        if not holdings:
            raise ValueError("holdings must not be empty")
        shares_by_ticker: dict[str, float] = {}
        for holding in holdings:
            ticker = str(holding["ticker"]).upper()
            shares = float(holding["shares"])
            if shares <= 0:
                raise ValueError(f"shares for {ticker!r} must be positive")
            if "error" in self.market.run(ticker):
                raise ValueError(f"unknown ticker {ticker!r}")
            shares_by_ticker[ticker] = shares_by_ticker.get(ticker, 0.0) + shares
        positions = []
        for ticker in sorted(shares_by_ticker):
            row = self.market.run(ticker)
            shares = shares_by_ticker[ticker]
            positions.append({**row, "shares": shares,
                              "value": round(row["price"] * shares, 2)})
        total = round(sum(p["value"] for p in positions), 2)
        for position in positions:
            position["weight_pct"] = round(100.0 * position["value"] / total, 2)

        def weighted(metric: str) -> float:
            return round(sum(p["value"] * p[metric] for p in positions) / total, 2)

        return {
            "positions": positions,
            "total_value": total,
            "weighted_pe_ratio": weighted("pe_ratio"),
            "weighted_revenue_growth_pct": weighted("revenue_growth_pct"),
        }
