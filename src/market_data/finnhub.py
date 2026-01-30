"""
Finnhub WebSocket client for real-time stock data.

Uses Finnhub's WebSocket API for streaming stock trade updates.
"""
import asyncio
import json
import time
import threading
from typing import Dict, List, Callable, Optional
from dataclasses import dataclass, field
from datetime import datetime
from collections import deque

from utils.logger import get_logger

logger = get_logger("finnhub")

# Check for websocket-client
try:
    import websocket
    WEBSOCKET_AVAILABLE = True
except ImportError:
    WEBSOCKET_AVAILABLE = False
    logger.warning("websocket-client not installed. Finnhub features disabled.")


@dataclass
class Trade:
    """Single trade event from Finnhub."""
    symbol: str
    price: float
    volume: float
    timestamp: datetime
    conditions: List[str] = field(default_factory=list)


@dataclass
class SymbolData:
    """Aggregated data for a symbol."""
    symbol: str
    last_price: float = 0.0
    bid: float = 0.0
    ask: float = 0.0
    volume: float = 0.0
    last_update: Optional[datetime] = None
    price_history: deque = field(default_factory=lambda: deque(maxlen=300))  # 5 min at 1s
    
    @property
    def price_change_pct(self) -> float:
        """Calculate percentage change from oldest to newest price in history."""
        if len(self.price_history) < 2:
            return 0.0
        oldest = self.price_history[0]
        newest = self.price_history[-1]
        if oldest == 0:
            return 0.0
        return (newest - oldest) / oldest


class FinnhubClient:
    """WebSocket client for Finnhub real-time data."""
    
    WEBSOCKET_URL = "wss://ws.finnhub.io"
    
    def __init__(self, api_key: str):
        if not WEBSOCKET_AVAILABLE:
            raise RuntimeError("websocket-client not installed")
        
        self.api_key = api_key
        self._ws: Optional[websocket.WebSocketApp] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        
        # Subscribed symbols and their data
        self.symbols: Dict[str, SymbolData] = {}
        
        # Callbacks
        self.on_trade: Optional[Callable[[Trade], None]] = None
        self.on_price_change: Optional[Callable[[str, float, float], None]] = None
        
        # Price change threshold for triggering signal (1%)
        self.price_change_threshold = 0.01
    
    def start(self):
        """Start the WebSocket connection in a background thread."""
        if self._running:
            return
        
        self._running = True
        self._thread = threading.Thread(target=self._run_websocket, daemon=True)
        self._thread.start()
        logger.info("Finnhub WebSocket client started")
    
    def stop(self):
        """Stop the WebSocket connection."""
        self._running = False
        if self._ws:
            self._ws.close()
        if self._thread:
            self._thread.join(timeout=5)
        logger.info("Finnhub WebSocket client stopped")
    
    def _run_websocket(self):
        """Run WebSocket in thread."""
        url = f"{self.WEBSOCKET_URL}?token={self.api_key}"
        
        self._ws = websocket.WebSocketApp(
            url,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
            on_open=self._on_open
        )
        
        while self._running:
            try:
                self._ws.run_forever(ping_interval=30)
            except Exception as e:
                logger.error(f"WebSocket error: {e}")
                if self._running:
                    time.sleep(5)  # Reconnect delay
    
    def _on_open(self, ws):
        """Handle WebSocket open."""
        logger.info("Finnhub WebSocket connected")
        # Re-subscribe to symbols
        for symbol in self.symbols:
            self._send_subscribe(symbol)
    
    def _on_message(self, ws, message):
        """Handle incoming WebSocket message."""
        try:
            data = json.loads(message)
            
            if data.get("type") == "trade":
                self._process_trades(data.get("data", []))
            elif data.get("type") == "ping":
                pass  # Heartbeat
            else:
                logger.debug(f"Unknown message type: {data.get('type')}")
                
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse message: {e}")
    
    def _on_error(self, ws, error):
        """Handle WebSocket error."""
        logger.error(f"Finnhub WebSocket error: {error}")
    
    def _on_close(self, ws, close_status_code, close_msg):
        """Handle WebSocket close."""
        logger.info(f"Finnhub WebSocket closed: {close_status_code} {close_msg}")
    
    def _process_trades(self, trades: List[dict]):
        """Process incoming trade data."""
        for trade_data in trades:
            symbol = trade_data.get("s")
            price = trade_data.get("p", 0)
            volume = trade_data.get("v", 0)
            timestamp_ms = trade_data.get("t", 0)
            
            if not symbol or symbol not in self.symbols:
                continue
            
            trade = Trade(
                symbol=symbol,
                price=price,
                volume=volume,
                timestamp=datetime.fromtimestamp(timestamp_ms / 1000),
                conditions=trade_data.get("c", [])
            )
            
            # Update symbol data
            sym_data = self.symbols[symbol]
            old_price = sym_data.last_price
            sym_data.last_price = price
            sym_data.volume += volume
            sym_data.last_update = trade.timestamp
            sym_data.price_history.append(price)
            
            # Call trade callback
            if self.on_trade:
                self.on_trade(trade)
            
            # Check for significant price change
            pct_change = sym_data.price_change_pct
            if abs(pct_change) >= self.price_change_threshold:
                if self.on_price_change:
                    self.on_price_change(symbol, old_price, price)
    
    def _send_subscribe(self, symbol: str):
        """Send subscribe message for a symbol."""
        if self._ws:
            msg = json.dumps({"type": "subscribe", "symbol": symbol})
            self._ws.send(msg)
            logger.info(f"Subscribed to {symbol}")
    
    def _send_unsubscribe(self, symbol: str):
        """Send unsubscribe message for a symbol."""
        if self._ws:
            msg = json.dumps({"type": "unsubscribe", "symbol": symbol})
            self._ws.send(msg)
            logger.info(f"Unsubscribed from {symbol}")
    
    def subscribe(self, symbol: str):
        """Subscribe to a symbol's real-time data."""
        symbol = symbol.upper()
        
        if symbol in self.symbols:
            return
        
        self.symbols[symbol] = SymbolData(symbol=symbol)
        
        if self._ws and self._running:
            self._send_subscribe(symbol)
    
    def unsubscribe(self, symbol: str):
        """Unsubscribe from a symbol."""
        symbol = symbol.upper()
        
        if symbol not in self.symbols:
            return
        
        del self.symbols[symbol]
        
        if self._ws and self._running:
            self._send_unsubscribe(symbol)
    
    def get_symbol_data(self, symbol: str) -> Optional[SymbolData]:
        """Get current data for a symbol."""
        return self.symbols.get(symbol.upper())
    
    def get_all_data(self) -> Dict[str, SymbolData]:
        """Get data for all subscribed symbols."""
        return self.symbols.copy()


async def test_finnhub():
    """Test Finnhub client."""
    import os
    
    api_key = os.getenv("FINNHUB_API_KEY")
    if not api_key:
        print("Set FINNHUB_API_KEY environment variable")
        return
    
    client = FinnhubClient(api_key)
    
    def on_trade(trade: Trade):
        print(f"Trade: {trade.symbol} @ ${trade.price:.2f} x {trade.volume}")
    
    client.on_trade = on_trade
    client.subscribe("AAPL")
    client.subscribe("TSLA")
    
    client.start()
    
    print("Listening for trades... Press Ctrl+C to stop")
    try:
        while True:
            await asyncio.sleep(1)
            for sym, data in client.get_all_data().items():
                print(f"{sym}: ${data.last_price:.2f} ({data.price_change_pct:.2%} change)")
    except KeyboardInterrupt:
        pass
    finally:
        client.stop()


if __name__ == "__main__":
    asyncio.run(test_finnhub())
