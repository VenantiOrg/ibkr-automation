"""
Persistent price history storage with SQLite.

Stores price data locally to:
1. Avoid repeated API calls on restart
2. Provide historical context for AI analysis
3. Enable backtesting on real data
"""
import asyncio
import aiosqlite
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
from collections import deque

from utils.logger import get_logger

logger = get_logger("price_store")

# Database path
PRICE_DB_PATH = Path("data/prices.db")


@dataclass
class PricePoint:
    """Single price observation."""
    symbol: str
    price: float
    volume: float
    timestamp: datetime


class PriceHistoryStore:
    """Persistent storage for price history."""
    
    # In-memory cache (most recent data for fast access)
    _cache: Dict[str, deque] = {}
    
    # Cache size per symbol (5 minutes at 1 trade/sec = 300 points)
    CACHE_SIZE = 300
    
    # How often to flush to DB (seconds)
    FLUSH_INTERVAL = 30
    
    # Retention period in DB
    RETENTION_DAYS = 7
    
    def __init__(self):
        self._db_path = PRICE_DB_PATH
        self._flush_task: Optional[asyncio.Task] = None
        self._pending_writes: List[PricePoint] = []
        self._running = False
    
    async def init(self):
        """Initialize the database."""
        # Ensure directory exists
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        
        async with aiosqlite.connect(self._db_path) as db:
            # Create price history table with efficient indexing
            await db.execute("""
                CREATE TABLE IF NOT EXISTS price_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    price REAL NOT NULL,
                    volume REAL DEFAULT 0,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(symbol, timestamp)
                )
            """)
            
            # Index for fast lookups by symbol and time
            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_price_symbol_time 
                ON price_history(symbol, timestamp DESC)
            """)
            
            await db.commit()
        
        logger.info(f"Price store initialized at {self._db_path}")
    
    async def start(self):
        """Start the background flush task."""
        self._running = True
        self._flush_task = asyncio.create_task(self._flush_loop())
        logger.info("Price store background flush started")
    
    async def stop(self):
        """Stop and flush remaining data."""
        self._running = False
        if self._flush_task:
            self._flush_task.cancel()
            try:
                await self._flush_task
            except asyncio.CancelledError:
                pass
        
        # Final flush
        await self._flush_to_db()
        logger.info("Price store stopped")
    
    async def _flush_loop(self):
        """Periodically flush pending writes to DB."""
        while self._running:
            try:
                await asyncio.sleep(self.FLUSH_INTERVAL)
                await self._flush_to_db()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Flush error: {e}")
    
    async def _flush_to_db(self):
        """Write pending data to database."""
        if not self._pending_writes:
            return
        
        to_write = self._pending_writes.copy()
        self._pending_writes.clear()
        
        try:
            async with aiosqlite.connect(self._db_path) as db:
                await db.executemany(
                    """INSERT OR IGNORE INTO price_history 
                       (symbol, price, volume, timestamp) 
                       VALUES (?, ?, ?, ?)""",
                    [(p.symbol, p.price, p.volume, p.timestamp.isoformat()) 
                     for p in to_write]
                )
                await db.commit()
            
            logger.debug(f"Flushed {len(to_write)} price points to DB")
        except Exception as e:
            logger.error(f"DB write error: {e}")
            # Put back failed writes
            self._pending_writes.extend(to_write)
    
    def add_price(self, symbol: str, price: float, volume: float = 0):
        """Add a price point (fast, non-blocking)."""
        symbol = symbol.upper()
        now = datetime.now()
        
        point = PricePoint(symbol, price, volume, now)
        
        # Add to cache
        if symbol not in self._cache:
            self._cache[symbol] = deque(maxlen=self.CACHE_SIZE)
        self._cache[symbol].append(point)
        
        # Queue for DB write (batched)
        self._pending_writes.append(point)
    
    def get_recent_prices(self, symbol: str, count: int = 60) -> List[float]:
        """Get recent prices from cache (fast)."""
        symbol = symbol.upper()
        if symbol not in self._cache:
            return []
        
        cache = self._cache[symbol]
        return [p.price for p in list(cache)[-count:]]
    
    def get_price_summary(self, symbol: str) -> Dict:
        """
        Get a compressed summary of recent prices.
        
        More efficient than sending raw data to AI.
        """
        symbol = symbol.upper()
        prices = self.get_recent_prices(symbol, 300)  # Last 5 min
        
        if len(prices) < 10:
            return {"error": "insufficient_data", "count": len(prices)}
        
        # Calculate summary statistics
        current = prices[-1]
        open_price = prices[0]
        high = max(prices)
        low = min(prices)
        
        # Trend analysis (split into segments)
        seg_size = len(prices) // 5
        segments = [prices[i*seg_size:(i+1)*seg_size] for i in range(5)]
        seg_avgs = [sum(s)/len(s) if s else 0 for s in segments]
        
        # Simple trend score (-1 to 1)
        if len(seg_avgs) >= 2:
            trend_score = (seg_avgs[-1] - seg_avgs[0]) / seg_avgs[0] if seg_avgs[0] else 0
        else:
            trend_score = 0
        
        # Volatility (standard deviation as % of mean)
        mean = sum(prices) / len(prices)
        variance = sum((p - mean) ** 2 for p in prices) / len(prices)
        volatility = (variance ** 0.5) / mean if mean else 0
        
        # Momentum (rate of change)
        if len(prices) >= 30:
            momentum = (prices[-1] - prices[-30]) / prices[-30] if prices[-30] else 0
        else:
            momentum = 0
        
        return {
            "symbol": symbol,
            "current": round(current, 2),
            "open": round(open_price, 2),
            "high": round(high, 2),
            "low": round(low, 2),
            "change_pct": round((current - open_price) / open_price * 100, 2) if open_price else 0,
            "trend_score": round(trend_score, 4),  # Positive = uptrend
            "volatility": round(volatility * 100, 2),  # As percentage
            "momentum": round(momentum * 100, 2),
            "data_points": len(prices),
            "segment_trend": [round((seg_avgs[i+1] - seg_avgs[i]) / seg_avgs[i] * 100, 2) 
                            if seg_avgs[i] else 0 for i in range(len(seg_avgs)-1)]
        }
    
    async def load_history(self, symbol: str, minutes: int = 10) -> List[float]:
        """Load historical prices from DB on startup."""
        symbol = symbol.upper()
        cutoff = datetime.now() - timedelta(minutes=minutes)
        
        try:
            async with aiosqlite.connect(self._db_path) as db:
                db.row_factory = aiosqlite.Row
                cursor = await db.execute(
                    """SELECT price, timestamp FROM price_history 
                       WHERE symbol = ? AND timestamp > ?
                       ORDER BY timestamp ASC""",
                    (symbol, cutoff.isoformat())
                )
                rows = await cursor.fetchall()
                
                # Populate cache
                if symbol not in self._cache:
                    self._cache[symbol] = deque(maxlen=self.CACHE_SIZE)
                
                for row in rows:
                    self._cache[symbol].append(
                        PricePoint(symbol, row['price'], 0, 
                                   datetime.fromisoformat(row['timestamp']))
                    )
                
                logger.info(f"Loaded {len(rows)} historical prices for {symbol}")
                return [row['price'] for row in rows]
        except Exception as e:
            logger.error(f"Failed to load history: {e}")
            return []
    
    async def cleanup_old_data(self):
        """Remove data older than retention period."""
        cutoff = datetime.now() - timedelta(days=self.RETENTION_DAYS)
        
        try:
            async with aiosqlite.connect(self._db_path) as db:
                result = await db.execute(
                    "DELETE FROM price_history WHERE timestamp < ?",
                    (cutoff.isoformat(),)
                )
                await db.commit()
                logger.info(f"Cleaned up old price data (retention: {self.RETENTION_DAYS} days)")
        except Exception as e:
            logger.error(f"Cleanup error: {e}")


# Global instance
_store: Optional[PriceHistoryStore] = None


async def get_price_store() -> PriceHistoryStore:
    """Get or create the global price store."""
    global _store
    if _store is None:
        _store = PriceHistoryStore()
        await _store.init()
        await _store.start()
    return _store


async def test_store():
    """Test the price store."""
    store = await get_price_store()
    
    # Add some prices
    for i in range(100):
        store.add_price("TEST", 100.0 + i * 0.1)
        await asyncio.sleep(0.01)
    
    # Get summary
    summary = store.get_price_summary("TEST")
    print(f"Summary: {summary}")
    
    # Get recent
    recent = store.get_recent_prices("TEST", 10)
    print(f"Recent 10: {recent}")
    
    await store.stop()


if __name__ == "__main__":
    asyncio.run(test_store())
