"""
Market context provider for swing analysis.

Fetches and caches daily market data:
- Top 50 gainers + 50 losers
- S&P 500 stocks with 50/200 day MAs
"""
import asyncio
import json
import httpx
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from utils.logger import get_logger

logger = get_logger("market_context")

# S&P 500 tickers (top ~100 by market cap for efficiency)
# Note: BRK B uses space not period for IBKR compatibility
SP500_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "BRK B", "UNH", "JNJ",
    "V", "XOM", "JPM", "PG", "MA", "HD", "CVX", "MRK", "ABBV", "LLY",
    "PEP", "KO", "AVGO", "COST", "TMO", "MCD", "WMT", "CSCO", "ACN", "ABT",
    "DHR", "NEE", "DIS", "VZ", "ADBE", "CMCSA", "NKE", "PM", "TXN", "WFC",
    "CRM", "BMY", "RTX", "UPS", "QCOM", "HON", "ORCL", "T", "COP", "LOW",
    "MS", "AMGN", "UNP", "SPGI", "CAT", "GS", "ELV", "PLD", "BA", "SBUX",
    "INTC", "BLK", "INTU", "DE", "AXP", "GILD", "AMD", "MDT", "MDLZ", "SYK",
    "ADI", "ISRG", "BKNG", "CB", "VRTX", "REGN", "TMUS", "ZTS", "CVS", "PGR",
    "LMT", "CI", "SO", "BDX", "SCHW", "DUK", "MO", "AON", "ETN", "SLB",
    "CME", "EQIX", "NOC", "ICE", "ITW", "WM", "PNC", "FDX", "NSC", "TGT"
]


@dataclass
class StockData:
    """Stock data with price and moving averages."""
    ticker: str
    current_price: float
    change_pct: float
    sma_50: Optional[float] = None
    sma_200: Optional[float] = None
    
    def to_dict(self) -> dict:
        return {
            "ticker": self.ticker,
            "price": self.current_price,
            "change_pct": self.change_pct,
            "sma_50": self.sma_50,
            "sma_200": self.sma_200
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "StockData":
        return cls(
            ticker=data["ticker"],
            current_price=data["price"],
            change_pct=data["change_pct"],
            sma_50=data.get("sma_50"),
            sma_200=data.get("sma_200")
        )


class MarketContextProvider:
    """Provides daily market context for swing analysis."""
    
    def __init__(self, finnhub_api_key: str = None):
        import os
        self.api_key = finnhub_api_key or os.getenv("FINNHUB_API_KEY", "")
        self._cache: Dict[str, any] = {}
        self._cache_date: Optional[date] = None
        
        # Rate limiting
        self._request_delay = 1.1  # Finnhub free: 60/min
    
    async def get_cached_context(self) -> str:
        """
        Get market context string, fetching fresh data if cache expired.
        
        Returns compact string suitable for DeepSeek prompt.
        """
        today = date.today()
        
        # Check in-memory cache first
        if self._cache_date == today and self._cache:
            logger.debug("Using in-memory market context cache")
            return self._build_context_string()
        
        # Try SQLite cache
        from utils import database as db
        cached = await db.get_market_context(today.isoformat())
        
        if cached:
            logger.info("Loaded market context from SQLite cache")
            self._cache = cached
            self._cache_date = today
            return self._build_context_string()
        
        # Fetch fresh data
        logger.info("Fetching fresh market context data...")
        await self._fetch_market_data()
        
        # Save to SQLite
        await db.save_market_context(today.isoformat(), self._cache)
        self._cache_date = today
        
        return self._build_context_string()
    
    async def _fetch_market_data(self):
        """Fetch top movers and S&P 500 data from Finnhub."""
        self._cache = {
            "gainers": [],
            "losers": [],
            "sp500": []
        }
        
        if not self.api_key:
            logger.warning("No Finnhub API key - using empty market context")
            return
        
        async with httpx.AsyncClient(timeout=30) as client:
            # Fetch S&P 500 quotes with rate limiting
            all_stocks = []
            
            logger.info(f"Fetching quotes for {len(SP500_TICKERS)} S&P 500 stocks...")
            
            for i, ticker in enumerate(SP500_TICKERS):
                try:
                    quote = await self._get_quote(client, ticker)
                    if quote:
                        all_stocks.append(quote)
                    
                    # Progress log every 20 stocks
                    if (i + 1) % 20 == 0:
                        logger.info(f"Fetched {i + 1}/{len(SP500_TICKERS)} stocks")
                    
                    # Rate limit
                    await asyncio.sleep(self._request_delay)
                    
                except Exception as e:
                    logger.debug(f"Failed to fetch {ticker}: {e}")
                    continue
            
            # Sort by change percentage
            all_stocks.sort(key=lambda x: x.change_pct, reverse=True)
            
            # Top 50 gainers and losers
            self._cache["gainers"] = [s.to_dict() for s in all_stocks[:50] if s.change_pct > 0]
            self._cache["losers"] = [s.to_dict() for s in all_stocks[-50:] if s.change_pct < 0]
            self._cache["sp500"] = [s.to_dict() for s in all_stocks]
            
            logger.info(f"Market context: {len(self._cache['gainers'])} gainers, "
                       f"{len(self._cache['losers'])} losers, "
                       f"{len(self._cache['sp500'])} S&P 500 stocks")
    
    async def _get_quote(self, client: httpx.AsyncClient, ticker: str) -> Optional[StockData]:
        """Fetch quote and calculate MAs for a single ticker."""
        try:
            # Get quote
            url = f"https://finnhub.io/api/v1/quote?symbol={ticker}&token={self.api_key}"
            resp = await client.get(url)
            
            if resp.status_code != 200:
                return None
            
            data = resp.json()
            current = data.get("c", 0)
            prev_close = data.get("pc", 0)
            
            if not current or not prev_close:
                return None
            
            change_pct = ((current - prev_close) / prev_close) * 100
            
            # Get 50 and 200 day SMAs (separate calls)
            sma_50 = await self._get_sma(client, ticker, 50)
            await asyncio.sleep(self._request_delay)
            sma_200 = await self._get_sma(client, ticker, 200)
            
            return StockData(
                ticker=ticker,
                current_price=round(current, 2),
                change_pct=round(change_pct, 2),
                sma_50=round(sma_50, 2) if sma_50 else None,
                sma_200=round(sma_200, 2) if sma_200 else None
            )
            
        except Exception as e:
            logger.debug(f"Quote error for {ticker}: {e}")
            return None
    
    async def _get_sma(self, client: httpx.AsyncClient, ticker: str, period: int) -> Optional[float]:
        """Fetch SMA indicator from Finnhub."""
        try:
            from datetime import timedelta
            now = datetime.now()
            from_ts = int((now - timedelta(days=period + 50)).timestamp())
            to_ts = int(now.timestamp())
            
            url = (f"https://finnhub.io/api/v1/indicator?symbol={ticker}&resolution=D"
                   f"&from={from_ts}&to={to_ts}&indicator=sma&timeperiod={period}"
                   f"&token={self.api_key}")
            
            resp = await client.get(url)
            if resp.status_code == 200:
                data = resp.json()
                sma_values = data.get("sma", [])
                if sma_values:
                    # Return most recent SMA value
                    return sma_values[-1]
        except Exception:
            pass
        return None
    
    def _build_context_string(self) -> str:
        """Build compact market context string for prompt."""
        if not self._cache:
            return ""
        
        lines = ["=== MARKET CONTEXT (Updated Today) ===\n"]
        
        # Top Gainers
        if self._cache.get("gainers"):
            lines.append("TOP GAINERS:")
            for s in self._cache["gainers"][:25]:  # Limit for token efficiency
                ma_info = ""
                if s.get("sma_50"):
                    trend = "↑" if s["price"] > s["sma_50"] else "↓"
                    ma_info = f" [50MA:{s['sma_50']}{trend}]"
                lines.append(f"  {s['ticker']}: ${s['price']} ({s['change_pct']:+.1f}%){ma_info}")
        
        lines.append("")
        
        # Top Losers
        if self._cache.get("losers"):
            lines.append("TOP LOSERS:")
            for s in self._cache["losers"][:25]:
                ma_info = ""
                if s.get("sma_50"):
                    trend = "↑" if s["price"] > s["sma_50"] else "↓"
                    ma_info = f" [50MA:{s['sma_50']}{trend}]"
                lines.append(f"  {s['ticker']}: ${s['price']} ({s['change_pct']:+.1f}%){ma_info}")
        
        lines.append("\n=== END MARKET CONTEXT ===\n")
        
        return "\n".join(lines)


# Global instance
_provider: Optional[MarketContextProvider] = None


def get_market_context_provider(api_key: str = None) -> MarketContextProvider:
    """Get or create the market context provider."""
    global _provider
    if _provider is None:
        _provider = MarketContextProvider(api_key)
    return _provider


async def test_market_context():
    """Test market context fetching."""
    import os
    
    api_key = os.getenv("FINNHUB_API_KEY")
    if not api_key:
        print("Set FINNHUB_API_KEY environment variable")
        return
    
    provider = MarketContextProvider(api_key)
    context = await provider.get_cached_context()
    print(context)


if __name__ == "__main__":
    asyncio.run(test_market_context())
