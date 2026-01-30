"""
AI Stock Position Monitor - Tracks fills, P&L, and executes exit strategy.

Monitors AI stock trades for:
- Order fill confirmation
- Position P&L updates
- Automatic exits (stop-loss and take-profit)
"""
import asyncio
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum

from config import get_settings
from utils.logger import get_logger
from utils import database as db

logger = get_logger("ai_position_monitor")


class TradeStatus(str, Enum):
    """Trade status constants."""
    PENDING = "PENDING"
    FILLED = "FILLED"
    OPEN = "OPEN"
    CLOSED = "CLOSED"
    CANCELLED = "CANCELLED"


@dataclass
class PositionStatus:
    """Status of an AI stock position."""
    ticker: str
    shares: int
    avg_cost: float
    current_price: float
    total_cost: float
    current_value: float
    pnl: float
    pnl_pct: float
    peak_price: float = 0.0  # High water mark for trailing stop
    partial_exit_done: bool = False  # Whether 50% was sold at +10%
    action_taken: Optional[str] = None  # 'STOP_LOSS', 'TRAILING_STOP', 'PARTIAL_EXIT', 'TAKE_PROFIT'
    exit_shares: int = 0  # Number of shares to sell (for partial exits)


class AIPositionMonitor:
    """
    Monitors AI stock positions for fills, P&L, and exits.
    
    Exit Strategy:
    - Stop-loss: Sell all if position drops below -10%
    - Trailing stop: Trail 5% below peak price
    - Partial exit: Sell 50% at +10%
    - Take-profit: Sell remaining at +20%
    - Configurable thresholds
    """
    
    def __init__(
        self,
        ibkr_client=None,
        telegram_bot=None,
        stop_loss_pct: float = -10.0,   # -10% triggers stop-loss
        take_profit_pct: float = 20.0,  # +20% triggers take-profit
        partial_exit_pct: float = 10.0,  # +10% triggers partial exit (sell 50%)
        trailing_stop_pct: float = 5.0,  # Trail 5% below peak
    ):
        self.ibkr = ibkr_client
        self.telegram = telegram_bot
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.partial_exit_pct = partial_exit_pct
        self.trailing_stop_pct = trailing_stop_pct
        
        # In-memory peak price tracking (ticker -> peak_price)
        self._peak_prices: Dict[str, float] = {}
        
        logger.info(
            f"AIPositionMonitor initialized "
            f"(stop={stop_loss_pct}%, trail={trailing_stop_pct}%, "
            f"partial={partial_exit_pct}%, profit={take_profit_pct}%)"
        )
    
    async def check_and_update_positions(self) -> List[PositionStatus]:
        """
        Check all open AI positions, update P&L, and execute exit strategy.
        
        Returns list of position statuses.
        """
        # Import market hours check
        from analyzer.stock_trader import is_market_open
        
        if not self.ibkr or not self.ibkr.is_connected():
            logger.debug("IBKR not connected - skipping position check")
            return []
        
        # Only check during market hours
        if not is_market_open():
            logger.debug("Market closed - skipping position check")
            return []
        
        positions = await db.get_ai_stock_positions()
        if not positions:
            return []
        
        logger.info(f"📊 Checking {len(positions)} AI stock positions...")
        
        statuses = []
        
        for pos in positions:
            try:
                status = await self._check_position(pos)
                if status:
                    statuses.append(status)
                    
                    # Execute exit if threshold triggered
                    if status.action_taken:
                        await self._execute_exit(status)
                        
            except Exception as e:
                logger.error(f"Error checking position {pos['ticker']}: {e}")
        
        # Update all P&L in database
        await self._update_pnl_in_db(statuses)
        
        return statuses
    
    async def _check_position(self, pos: Dict) -> Optional[PositionStatus]:
        """Check a single position and determine if exit needed."""
        ticker = pos['ticker']
        shares = int(pos['total_shares'])
        avg_cost = float(pos['avg_price'])
        total_cost = float(pos['total_invested'])
        partial_exit_done = pos.get('partial_exit_done', False)
        
        # Get current price from IBKR
        current_price = await self.ibkr.get_stock_price(ticker)
        
        if not current_price or current_price <= 0:
            logger.warning(f"Could not get price for {ticker}")
            return None
        
        # Update peak price (high water mark)
        if ticker not in self._peak_prices:
            self._peak_prices[ticker] = current_price
        elif current_price > self._peak_prices[ticker]:
            self._peak_prices[ticker] = current_price
        
        peak_price = self._peak_prices[ticker]
        
        # Calculate P&L
        current_value = shares * current_price
        pnl = current_value - total_cost
        pnl_pct = (pnl / total_cost) * 100 if total_cost > 0 else 0
        
        # Determine exit action
        action = None
        exit_shares = shares  # Default: sell all
        
        # Priority 1: Stop-loss (sell all)
        if pnl_pct <= self.stop_loss_pct:
            action = 'STOP_LOSS'
            logger.warning(f"🔴 {ticker}: STOP-LOSS triggered at {pnl_pct:.1f}%")
        
        # Priority 2: Trailing stop (if we've been profitable)
        elif peak_price > avg_cost:
            trailing_stop_price = peak_price * (1 - self.trailing_stop_pct / 100)
            if current_price <= trailing_stop_price:
                action = 'TRAILING_STOP'
                drop_from_peak = ((peak_price - current_price) / peak_price) * 100
                logger.warning(f"🟡 {ticker}: TRAILING-STOP at {pnl_pct:.1f}% (peak=${peak_price:.2f}, dropped {drop_from_peak:.1f}%)")
        
        # Priority 3: Take-profit (sell remaining after partial)
        elif pnl_pct >= self.take_profit_pct:
            action = 'TAKE_PROFIT'
            logger.info(f"🟢 {ticker}: TAKE-PROFIT triggered at {pnl_pct:.1f}%")
        
        # Priority 4: Partial exit at +10% (sell 50% to lock in gains)
        elif pnl_pct >= self.partial_exit_pct and not partial_exit_done and shares >= 2:
            action = 'PARTIAL_EXIT'
            exit_shares = shares // 2  # Sell half
            logger.info(f"🟠 {ticker}: PARTIAL-EXIT at {pnl_pct:.1f}% (selling {exit_shares}/{shares} shares)")
        
        return PositionStatus(
            ticker=ticker,
            shares=shares,
            avg_cost=avg_cost,
            current_price=current_price,
            total_cost=total_cost,
            current_value=current_value,
            pnl=pnl,
            pnl_pct=pnl_pct,
            peak_price=peak_price,
            partial_exit_done=partial_exit_done,
            action_taken=action,
            exit_shares=exit_shares
        )
    
    async def _execute_exit(self, status: PositionStatus):
        """Execute an exit order for a position (full or partial)."""
        try:
            shares_to_sell = status.exit_shares if status.exit_shares > 0 else status.shares
            is_partial = status.action_taken == 'PARTIAL_EXIT'
            
            logger.info(f"📤 Executing {status.action_taken} for {status.ticker}: "
                       f"SELL {shares_to_sell}/{status.shares} shares @ ~${status.current_price:.2f}")
            
            # Place sell order
            trade = await self.ibkr.place_stock_order(
                symbol=status.ticker,
                quantity=shares_to_sell,
                action="SELL",
                order_type="MKT"
            )
            
            if trade:
                order_id = trade.order.orderId
                
                # Wait briefly for fill (market orders usually fill immediately)
                await asyncio.sleep(2)
                
                # Try to get actual fill price
                actual_fill_price = status.current_price  # Default to estimated
                
                try:
                    # Check if order is filled
                    for t in self.ibkr.ib.trades():
                        if t.order.orderId == order_id and t.orderStatus.status == 'Filled':
                            if t.orderStatus.avgFillPrice > 0:
                                actual_fill_price = t.orderStatus.avgFillPrice
                                logger.info(f"✅ Got actual fill price: ${actual_fill_price:.2f}")
                            break
                except Exception as e:
                    logger.debug(f"Could not get actual fill price: {e}")
                
                # Calculate P&L for shares sold
                cost_basis_per_share = status.avg_cost
                realized_pnl = (actual_fill_price - cost_basis_per_share) * shares_to_sell
                
                if is_partial:
                    # Partial exit: mark as partial, don't close position
                    await self._record_partial_exit(
                        ticker=status.ticker,
                        shares_sold=shares_to_sell,
                        exit_price=actual_fill_price,
                        pnl=realized_pnl
                    )
                    logger.info(f"✅ Partial exit for {status.ticker}: sold {shares_to_sell} shares, P&L: ${realized_pnl:.2f}")
                else:
                    # Full exit: close position
                    await self._close_position_in_db(
                        ticker=status.ticker,
                        exit_price=actual_fill_price,
                        pnl=realized_pnl,
                        reason=status.action_taken
                    )
                    # Clear peak price tracking
                    if status.ticker in self._peak_prices:
                        del self._peak_prices[status.ticker]
                    
                    logger.info(f"✅ Full exit for {status.ticker} (Order ID: {order_id}, P&L: ${realized_pnl:.2f})")
                
                # Update status for notification
                status.current_price = actual_fill_price
                status.pnl = realized_pnl
                
                # Send notification
                await self._send_exit_notification(status)
            else:
                logger.error(f"❌ Failed to place exit order for {status.ticker}")
                
        except Exception as e:
            logger.error(f"Error executing exit for {status.ticker}: {e}", exc_info=True)
    
    async def _record_partial_exit(self, ticker: str, shares_sold: int, exit_price: float, pnl: float):
        """Record a partial exit in the database."""
        try:
            async with db.aiosqlite.connect(db.DATABASE_PATH) as conn:
                # Mark as having partial exit done
                await conn.execute(
                    """
                    UPDATE ai_stock_trades 
                    SET partial_exit_done = 1,
                        partial_shares_sold = ?,
                        partial_exit_price = ?,
                        partial_exit_pnl = ?,
                        partial_exit_at = ?
                    WHERE ticker = ? 
                    AND action = 'BUY' 
                    AND status IN ('FILLED', 'OPEN')
                    """,
                    (shares_sold, exit_price, pnl, datetime.now().isoformat(), ticker)
                )
                await conn.commit()
                
        except Exception as e:
            logger.error(f"Error recording partial exit: {e}")
    
    async def _close_position_in_db(self, ticker: str, exit_price: float, pnl: float, reason: str):
        """Mark all open trades for a ticker as closed."""
        try:
            async with db.aiosqlite.connect(db.DATABASE_PATH) as conn:
                await conn.execute(
                    """
                    UPDATE ai_stock_trades 
                    SET status = 'CLOSED', 
                        exit_price = ?,
                        pnl = ?,
                        closed_at = ?,
                        reasoning = reasoning || ' | Exit: ' || ?
                    WHERE ticker = ? 
                    AND action = 'BUY' 
                    AND status IN ('PENDING', 'FILLED', 'OPEN')
                    """,
                    (exit_price, pnl, datetime.now().isoformat(), reason, ticker)
                )
                await conn.commit()
                
        except Exception as e:
            logger.error(f"Error closing position in DB: {e}")
    
    async def _update_pnl_in_db(self, statuses: List[PositionStatus]):
        """Update current P&L for all positions (without closing)."""
        for status in statuses:
            if status.action_taken:
                continue  # Already handled by _close_position_in_db
            
            try:
                async with db.aiosqlite.connect(db.DATABASE_PATH) as conn:
                    # Update the most recent open trade for this ticker
                    await conn.execute(
                        """
                        UPDATE ai_stock_trades 
                        SET pnl = ?, status = 'OPEN'
                        WHERE ticker = ? 
                        AND action = 'BUY' 
                        AND status IN ('PENDING', 'FILLED', 'OPEN')
                        """,
                        (status.pnl, status.ticker)
                    )
                    await conn.commit()
                    
            except Exception as e:
                logger.error(f"Error updating P&L for {status.ticker}: {e}")
    
    async def check_order_fills(self):
        """
        Check if pending orders have been filled and update status.
        
        Queries IBKR for order statuses and updates database accordingly.
        """
        if not self.ibkr or not self.ibkr.is_connected():
            return
        
        try:
            # Get pending trades from our database
            async with db.aiosqlite.connect(db.DATABASE_PATH) as conn:
                conn.row_factory = db.aiosqlite.Row
                cursor = await conn.execute(
                    """
                    SELECT id, ticker, ibkr_order_id FROM ai_stock_trades 
                    WHERE status = ? AND ibkr_order_id IS NOT NULL
                    """,
                    (TradeStatus.PENDING.value,)
                )
                pending = await cursor.fetchall()
            
            if not pending:
                return
            
            # Get all trades from IBKR
            ibkr_trades = self.ibkr.ib.trades()
            order_statuses = {t.order.orderId: t.orderStatus.status for t in ibkr_trades}
            
            for row in pending:
                order_id = row['ibkr_order_id']
                if order_id in order_statuses:
                    status = order_statuses[order_id]
                    
                    if status == 'Filled':
                        await db.update_ai_stock_trade(
                            row['id'],
                            status=TradeStatus.FILLED.value,
                            filled_at=datetime.now().isoformat()
                        )
                        logger.info(f"✅ Order {order_id} for {row['ticker']} filled")
                    elif status in ('Cancelled', 'Inactive'):
                        await db.update_ai_stock_trade(row['id'], status=TradeStatus.CANCELLED.value)
                        logger.info(f"❌ Order {order_id} for {row['ticker']} cancelled")
                        
        except Exception as e:
            logger.error(f"Error checking order fills: {e}")
    
    async def _send_exit_notification(self, status: PositionStatus):
        """Send Telegram notification about position exit."""
        if not self.telegram:
            return
        
        try:
            emoji = "🟢" if status.action_taken == 'TAKE_PROFIT' else "🔴"
            pnl_emoji = "📈" if status.pnl >= 0 else "📉"
            
            message = (
                f"{emoji} <b>AI Stock Exit: {status.action_taken}</b>\n\n"
                f"<b>{status.ticker}</b>: Sold {status.shares} shares\n"
                f"Entry: ${status.avg_cost:.2f} → Exit: ${status.current_price:.2f}\n"
                f"{pnl_emoji} P&L: ${status.pnl:.2f} ({status.pnl_pct:+.1f}%)"
            )
            
            settings = get_settings()
            await self.telegram.bot.send_message(
                chat_id=settings.notifications.telegram_chat_id,
                text=message,
                parse_mode="HTML"
            )
            
        except Exception as e:
            logger.error(f"Error sending exit notification: {e}")


# Global instance
_monitor: Optional[AIPositionMonitor] = None


def get_ai_position_monitor(
    ibkr_client=None,
    telegram_bot=None
) -> AIPositionMonitor:
    """Get or create the AI position monitor."""
    global _monitor
    if _monitor is None:
        _monitor = AIPositionMonitor(
            ibkr_client=ibkr_client,
            telegram_bot=telegram_bot
        )
    return _monitor


async def test_position_monitor():
    """Test the position monitor."""
    print("Position monitor test (no IBKR)")
    monitor = AIPositionMonitor()
    print(f"Stop-loss: {monitor.stop_loss_pct}%")
    print(f"Take-profit: {monitor.take_profit_pct}%")


if __name__ == "__main__":
    asyncio.run(test_position_monitor())
