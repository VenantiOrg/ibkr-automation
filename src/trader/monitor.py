"""
Position monitoring with stop-loss and take-profit.

Tracks open positions and implements automated exits:
- Stop-loss at configurable percentage
- Take-profit at configurable percentage
- Exit signal detection from tweets
"""
import asyncio
from datetime import datetime
from typing import Dict, List, Optional

from config import get_settings
from models import Trade, TradeStatus, TradingSignal, SignalType
from utils.logger import get_logger
from utils import database as db

logger = get_logger("monitor")


class PositionMonitor:
    """Monitors open positions and manages exits."""
    
    def __init__(self, ibkr_client, telegram_bot=None):
        self.ibkr = ibkr_client
        self.telegram = telegram_bot
        
        settings = get_settings()
        
        # Exit thresholds (as decimals, e.g., 0.5 = 50%)
        self.stop_loss_pct = 0.50      # 50% loss
        self.take_profit_pct = 2.00    # 200% gain
        
        # Tracking
        self.positions: Dict[str, dict] = {}
        self._running = False
        self._monitor_task: Optional[asyncio.Task] = None
    
    async def start(self):
        """Start position monitoring."""
        self._running = True
        self._monitor_task = asyncio.create_task(self._monitor_loop())
        logger.info("Position monitor started")
    
    async def stop(self):
        """Stop position monitoring."""
        self._running = False
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        logger.info("Position monitor stopped")
    
    async def _monitor_loop(self):
        """Main monitoring loop."""
        while self._running:
            try:
                await self._check_positions()
                await asyncio.sleep(30)  # Check every 30 seconds
            except Exception as e:
                logger.error(f"Monitor error: {e}")
                await asyncio.sleep(60)
    
    async def _check_positions(self):
        """Check all open positions for exit conditions."""
        if not self.ibkr.is_connected():
            return
        
        try:
            positions = await self.ibkr.get_positions()
            
            # Sync IBKR positions to database
            synced = await db.sync_ibkr_positions(positions)
            if synced > 0:
                logger.debug(f"Synced {synced} IBKR positions to database")
            
            # Update internal tracking with live positions
            self.positions = {
                pos.get('symbol', ''): pos 
                for pos in positions 
                if pos.get('position', 0) != 0
            }
            
            for pos in positions:
                await self._evaluate_position(pos)
                
        except Exception as e:
            logger.error(f"Error checking positions: {e}")
    
    async def _evaluate_position(self, position: dict):
        """Evaluate a single position for exit conditions."""
        symbol = position.get('symbol')
        qty = position.get('position', 0)
        avg_cost = position.get('avgCost', 0)
        
        if qty == 0 or avg_cost == 0:
            return
        
        # Get current price
        current_price = await self._get_current_price(position)
        if not current_price:
            return
        
        # Calculate P&L percentage
        pnl_pct = (current_price - avg_cost) / avg_cost
        
        # Check stop-loss
        if pnl_pct <= -self.stop_loss_pct:
            logger.warning(
                f"STOP-LOSS triggered for {symbol}: "
                f"{pnl_pct:.1%} loss (threshold: {-self.stop_loss_pct:.1%})"
            )
            await self._close_position(position, "stop_loss", pnl_pct)
            return
        
        # Check take-profit
        if pnl_pct >= self.take_profit_pct:
            logger.info(
                f"TAKE-PROFIT triggered for {symbol}: "
                f"{pnl_pct:.1%} gain (threshold: {self.take_profit_pct:.1%})"
            )
            await self._close_position(position, "take_profit", pnl_pct)
            return
        
        # Log position status
        logger.debug(
            f"Position {symbol}: {qty} @ ${avg_cost:.2f}, "
            f"current: ${current_price:.2f}, P&L: {pnl_pct:.1%}"
        )
    
    async def _get_current_price(self, position: dict) -> Optional[float]:
        """Get current price for a position."""
        try:
            contract = position.get('contract')
            if not contract:
                return None
            
            price = await self.ibkr.get_option_price(contract)
            return price
        except Exception as e:
            logger.debug(f"Could not get price: {e}")
            return None
    
    async def _close_position(self, position: dict, reason: str, pnl_pct: float):
        """Close a position by selling."""
        symbol = position.get('symbol')
        qty = abs(int(position.get('position', 0)))
        contract = position.get('contract')
        
        if qty == 0:
            return
        
        try:
            if contract and self.ibkr.is_connected():
                # Place sell order to close position
                logger.info(f"Closing {qty}x {symbol} ({reason})")
                
                trade = await self.ibkr.place_option_order(
                    contract=contract,
                    quantity=qty,
                    action="SELL",
                    order_type="MKT"
                )
                
                close_success = trade is not None
                
                # Notify via Telegram
                if self.telegram:
                    emoji = "🛑" if reason == "stop_loss" else "💰"
                    status = "executed" if close_success else "FAILED"
                    await self.telegram.send_message(
                        f"{emoji} *Position Close {status}*\n\n"
                        f"Symbol: `{symbol}`\n"
                        f"Quantity: {qty}\n"
                        f"Reason: {reason.replace('_', ' ').title()}\n"
                        f"P&L: {pnl_pct:.1%}"
                    )
                
                if close_success:
                    logger.info(f"Successfully closed {symbol} position")
                else:
                    logger.error(f"Failed to close {symbol} position")
                
        except Exception as e:
            logger.error(f"Error closing position: {e}")
    
    async def process_exit_signal(self, signal: TradingSignal):
        """
        Process potential exit signals from tweets.
        
        Look for:
        - Explicit sell mentions
        - "Taking profits" language
        - Position closing language
        """
        if not signal.ticker:
            return
        
        # Check if we have a position in this ticker
        has_position = any(
            pos.get('symbol') == signal.ticker 
            for pos in self.positions.values()
        )
        
        if not has_position:
            return
        
        # Check for exit keywords in the tweet
        exit_keywords = [
            "sell", "sold", "selling",
            "taking profits", "took profits",
            "closing", "closed",
            "exit", "exited", "exiting",
            "out of", "got out"
        ]
        
        tweet_lower = signal.raw_tweet.lower()
        
        for keyword in exit_keywords:
            if keyword in tweet_lower:
                logger.info(
                    f"Potential exit signal detected for {signal.ticker}: "
                    f"'{keyword}' found in tweet"
                )
                
                # Notify for manual review
                if self.telegram:
                    await self.telegram.send_message(
                        f"🔔 *Potential Exit Signal*\n\n"
                        f"Ticker: `{signal.ticker}`\n"
                        f"Keyword: '{keyword}'\n\n"
                        f"Tweet: _{signal.raw_tweet[:200]}..._\n\n"
                        f"_Review and close position manually if needed._"
                    )
                break
    
    def set_thresholds(self, stop_loss: float = None, take_profit: float = None):
        """Update exit thresholds."""
        if stop_loss is not None:
            self.stop_loss_pct = stop_loss
            logger.info(f"Stop-loss set to {stop_loss:.1%}")
        
        if take_profit is not None:
            self.take_profit_pct = take_profit
            logger.info(f"Take-profit set to {take_profit:.1%}")


async def test_monitor():
    """Test position monitor."""
    # Mock IBKR client for testing
    class MockIBKR:
        def is_connected(self):
            return True
        
        async def get_positions(self):
            return [
                {
                    'symbol': 'TEST',
                    'position': 10,
                    'avgCost': 1.00,
                    'contract': None
                }
            ]
        
        async def get_option_price(self, contract):
            return 1.50  # 50% gain
    
    monitor = PositionMonitor(MockIBKR())
    
    print("Starting monitor...")
    await monitor.start()
    
    # Wait a bit
    await asyncio.sleep(5)
    
    await monitor.stop()
    print("Monitor stopped")


if __name__ == "__main__":
    asyncio.run(test_monitor())
