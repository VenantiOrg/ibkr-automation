"""
Price monitor that tracks real-time prices and generates signals.

Monitors Finnhub data and triggers trading signals based on:
- Price movement thresholds
- Volume spikes
- Technical indicators (future)
"""
import asyncio
from typing import Optional, List, Callable, Dict, Any
from datetime import datetime, timedelta
from dataclasses import dataclass

from config import get_settings
from models import TradingSignal, SignalType, ConfidenceLevel
from utils.logger import get_logger
from .finnhub import FinnhubClient, Trade, SymbolData

logger = get_logger("price_monitor")

# Import AI analyzer (optional, falls back to threshold if unavailable)
try:
    from analyzer.ai_trader import get_ai_analyzer, GeminiPriceAnalyzer
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False
    GeminiPriceAnalyzer = None
    logger.warning("AI trader not available, using threshold-based signals")

# Import price store for persistence
try:
    from .price_store import get_price_store, PriceHistoryStore
    STORE_AVAILABLE = True
except ImportError:
    STORE_AVAILABLE = False
    PriceHistoryStore = None


@dataclass
class PriceAlert:
    """Price movement alert."""
    symbol: str
    old_price: float
    new_price: float
    change_pct: float
    timestamp: datetime
    direction: str  # 'up' or 'down'


class PriceMonitor:
    """Monitors real-time prices and generates trade signals."""
    
    # Maximum number of stocks to monitor
    MAX_SYMBOLS = 2
    
    def __init__(self, finnhub_client: FinnhubClient):
        self.finnhub = finnhub_client
        self._running = False
        self._monitor_task: Optional[asyncio.Task] = None
        
        # Settings
        self.price_change_threshold = 0.01  # 1% triggers alert
        self.check_interval = 1.0  # seconds
        
        # Selected symbols (max 2)
        self.watched_symbols: List[str] = []
        
        # Callbacks
        self.on_signal: Optional[Callable[[TradingSignal], asyncio.coroutine]] = None
        self.on_alert: Optional[Callable[[PriceAlert], asyncio.coroutine]] = None
        
        # AI-driven trading mode
        self.use_ai_trading = True  # Set to False for threshold-based
        self._ai_analyzer = None
        self._ai_check_interval = 30  # Seconds between AI analysis (rate limit friendly)
        self._last_ai_check: Dict[str, datetime] = {}
        
        # Persistent price storage
        self._price_store = None
        
        # Wire up Finnhub callbacks (stores price on each trade)
        self.finnhub.on_trade = self._handle_trade
    
    async def start(self):
        """Start the price monitor."""
        self._running = True
        
        # Start Finnhub client
        self.finnhub.start()
        
        # Initialize price store for persistence
        if STORE_AVAILABLE:
            self._price_store = await get_price_store()
            # Load historical data for watched symbols
            for sym in self.watched_symbols:
                await self._price_store.load_history(sym, minutes=10)
            logger.info("📦 Price store initialized")
        
        # Initialize AI analyzer if available and enabled
        if self.use_ai_trading and AI_AVAILABLE:
            self._ai_analyzer = get_ai_analyzer()
            logger.info("🤖 AI-driven trading mode enabled (30s interval)")
        else:
            logger.info("📊 Threshold-based trading mode")
        
        # Start monitoring loop
        self._monitor_task = asyncio.create_task(self._monitor_loop())
        
        logger.info(f"Price monitor started, watching: {self.watched_symbols}")
    
    async def stop(self):
        """Stop the price monitor."""
        self._running = False
        
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        
        # Stop price store
        if self._price_store:
            await self._price_store.stop()
        
        self.finnhub.stop()
        logger.info("Price monitor stopped")
    
    def _handle_trade(self, trade):
        """Handle trade from Finnhub WebSocket (stores price)."""
        if self._price_store:
            self._price_store.add_price(trade.symbol, trade.price, trade.volume)
    
    def set_symbols(self, symbols: List[str]):
        """
        Set the symbols to monitor.
        
        Args:
            symbols: List of ticker symbols (max 2)
        """
        # Limit to max symbols
        symbols = [s.upper() for s in symbols[:self.MAX_SYMBOLS]]
        
        # Unsubscribe from old symbols
        for sym in self.watched_symbols:
            if sym not in symbols:
                self.finnhub.unsubscribe(sym)
        
        # Subscribe to new symbols
        for sym in symbols:
            if sym not in self.watched_symbols:
                self.finnhub.subscribe(sym)
        
        self.watched_symbols = symbols
        logger.info(f"Now monitoring: {symbols}")
    
    def get_symbols(self) -> List[str]:
        """Get currently watched symbols."""
        return self.watched_symbols.copy()
    
    def get_prices(self) -> Dict[str, dict]:
        """Get current prices for all watched symbols."""
        result = {}
        for sym in self.watched_symbols:
            data = self.finnhub.get_symbol_data(sym)
            if data:
                result[sym] = {
                    "symbol": sym,
                    "price": data.last_price,
                    "change_pct": data.price_change_pct,
                    "volume": data.volume,
                    "last_update": data.last_update.isoformat() if data.last_update else None
                }
        return result
    
    async def _monitor_loop(self):
        """Main monitoring loop."""
        while self._running:
            try:
                await self._check_prices()
                await asyncio.sleep(self.check_interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Monitor error: {e}")
                await asyncio.sleep(5)
    
    async def _check_prices(self):
        """Check prices and make AI-driven trading decisions."""
        for sym in self.watched_symbols:
            # Check cooldown for AI analysis first (rate limit protection)
            if self._ai_analyzer:
                last_check = self._last_ai_check.get(sym)
                if last_check and (datetime.now() - last_check).total_seconds() < self._ai_check_interval:
                    continue
            
            # Use price store summary if available (more efficient)
            if self._price_store and self._ai_analyzer:
                summary = self._price_store.get_price_summary(sym)
                
                if "error" in summary:
                    # Not enough data yet
                    continue
                
                self._last_ai_check[sym] = datetime.now()
                
                # Use efficient analyze_from_summary (compact prompt)
                decision = await self._ai_analyzer.analyze_from_summary(summary)
                
                if decision:
                    signal = self._ai_analyzer.decision_to_signal(
                        sym, decision, summary["current"]
                    )
                    if signal and self.on_signal:
                        logger.info(f"🤖 AI Signal: {signal.signal_type.value} {sym}")
                        await self.on_signal(signal)
            
            else:
                # Fallback: check Finnhub in-memory data
                data = self.finnhub.get_symbol_data(sym)
                if not data or not data.last_update:
                    continue
                
                # Check if data is stale (>30 seconds old)
                age = datetime.now() - data.last_update
                if age > timedelta(seconds=30):
                    continue
                
                # Threshold-based (original logic)
                pct_change = data.price_change_pct
                # Fallback to threshold-based (original logic)
                pct_change = data.price_change_pct
                
                if abs(pct_change) >= self.price_change_threshold:
                    direction = "up" if pct_change > 0 else "down"
                    
                    if len(data.price_history) >= 2:
                        old_price = data.price_history[0]
                        new_price = data.price_history[-1]
                        
                        alert = PriceAlert(
                            symbol=sym,
                            old_price=old_price,
                            new_price=new_price,
                            change_pct=pct_change,
                            timestamp=datetime.now(),
                            direction=direction
                        )
                        
                        await self._process_alert(alert)
    
    def _handle_price_change(self, symbol: str, old_price: float, new_price: float):
        """Handle price change from Finnhub (called in thread)."""
        # This is called from WebSocket thread, so we just log
        pct = (new_price - old_price) / old_price if old_price else 0
        logger.debug(f"Price change: {symbol} ${old_price:.2f} -> ${new_price:.2f} ({pct:.2%})")
    
    async def _process_alert(self, alert: PriceAlert):
        """Process a price alert and potentially generate a signal."""
        logger.info(
            f"Alert: {alert.symbol} moved {alert.change_pct:.2%} "
            f"(${alert.old_price:.2f} -> ${alert.new_price:.2f})"
        )
        
        # Notify via callback
        if self.on_alert:
            await self.on_alert(alert)
        
        # Generate trading signal
        signal = self._create_signal_from_alert(alert)
        
        if signal and self.on_signal:
            await self.on_signal(signal)
    
    def _create_signal_from_alert(self, alert: PriceAlert) -> Optional[TradingSignal]:
        """Create a trading signal from a price alert."""
        # Determine signal type based on direction
        if alert.direction == "up":
            signal_type = SignalType.STOCK_BUY
        else:
            signal_type = SignalType.STOCK_SELL
        
        # Confidence based on magnitude of move
        if abs(alert.change_pct) >= 0.03:  # 3%+
            confidence = ConfidenceLevel.HIGH
        elif abs(alert.change_pct) >= 0.02:  # 2%+
            confidence = ConfidenceLevel.MEDIUM
        else:
            confidence = ConfidenceLevel.LOW
        
        return TradingSignal(
            tweet_id=f"finnhub_{alert.symbol}_{int(alert.timestamp.timestamp())}",
            raw_tweet=f"Price alert: {alert.symbol} moved {alert.change_pct:.2%}",
            signal_type=signal_type,
            ticker=alert.symbol,
            entry_price=alert.new_price,
            confidence=confidence,
            reasoning=f"Real-time price movement of {alert.change_pct:.2%} detected via Finnhub"
        )


def create_price_monitor(api_key: str) -> PriceMonitor:
    """Factory function to create a price monitor."""
    client = FinnhubClient(api_key)
    return PriceMonitor(client)


async def test_monitor():
    """Test price monitor."""
    import os
    
    api_key = os.getenv("FINNHUB_API_KEY")
    if not api_key:
        print("Set FINNHUB_API_KEY environment variable")
        return
    
    monitor = create_price_monitor(api_key)
    monitor.set_symbols(["AAPL", "TSLA"])
    
    async def on_alert(alert: PriceAlert):
        print(f"ALERT: {alert.symbol} {alert.direction} {alert.change_pct:.2%}")
    
    async def on_signal(signal: TradingSignal):
        print(f"SIGNAL: {signal.ticker} {signal.signal_type.value} @ ${signal.entry_price:.2f}")
    
    monitor.on_alert = on_alert
    monitor.on_signal = on_signal
    
    await monitor.start()
    
    print("Monitoring prices... Press Ctrl+C to stop")
    try:
        while True:
            await asyncio.sleep(5)
            prices = monitor.get_prices()
            for sym, data in prices.items():
                print(f"{sym}: ${data['price']:.2f} ({data['change_pct']:.2%})")
    except KeyboardInterrupt:
        pass
    finally:
        await monitor.stop()


if __name__ == "__main__":
    asyncio.run(test_monitor())
