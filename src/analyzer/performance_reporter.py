"""
Performance Reporter - Daily/Weekly P&L summaries.

Generates trading performance reports and sends via Telegram.
"""
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass

from config import get_settings
from utils.logger import get_logger
from utils import database as db

logger = get_logger("performance_reporter")


@dataclass
class PerformanceReport:
    """Trading performance report."""
    period: str  # 'daily' or 'weekly'
    start_date: str
    end_date: str
    total_trades: int
    winning_trades: int
    losing_trades: int
    total_pnl: float
    realized_pnl: float
    unrealized_pnl: float
    best_trade: Optional[Dict] = None
    worst_trade: Optional[Dict] = None
    win_rate: float = 0.0


class PerformanceReporter:
    """Generates and sends trading performance reports."""
    
    def __init__(self, telegram_bot=None):
        self.telegram = telegram_bot
        self._last_daily_report: Optional[datetime] = None
        self._last_weekly_report: Optional[datetime] = None
        
        logger.info("PerformanceReporter initialized")
    
    async def generate_daily_report(self) -> PerformanceReport:
        """Generate daily performance report."""
        today = datetime.now().strftime("%Y-%m-%d")
        return await self._generate_report("daily", today, today)
    
    async def generate_weekly_report(self) -> PerformanceReport:
        """Generate weekly performance report."""
        today = datetime.now()
        week_start = (today - timedelta(days=today.weekday())).strftime("%Y-%m-%d")
        week_end = today.strftime("%Y-%m-%d")
        return await self._generate_report("weekly", week_start, week_end)
    
    async def _generate_report(self, period: str, start_date: str, end_date: str) -> PerformanceReport:
        """Generate performance report for a date range."""
        try:
            async with db.aiosqlite.connect(db.DATABASE_PATH) as conn:
                conn.row_factory = db.aiosqlite.Row
                
                # Get closed trades in date range
                cursor = await conn.execute(
                    """
                    SELECT ticker, shares, price, total_cost, pnl, exit_price, 
                           created_at, closed_at, reasoning
                    FROM ai_stock_trades 
                    WHERE status = 'CLOSED' 
                    AND DATE(closed_at) BETWEEN ? AND ?
                    ORDER BY pnl DESC
                    """,
                    (start_date, end_date)
                )
                closed_trades = await cursor.fetchall()
                
                # Get open positions for unrealized P&L
                cursor = await conn.execute(
                    """
                    SELECT ticker, SUM(shares) as shares, AVG(price) as avg_price, 
                           SUM(total_cost) as total_cost
                    FROM ai_stock_trades 
                    WHERE status IN ('FILLED', 'OPEN')
                    GROUP BY ticker
                    """
                )
                open_positions = await cursor.fetchall()
            
            # Calculate stats
            total_trades = len(closed_trades)
            realized_pnl = sum(t['pnl'] or 0 for t in closed_trades)
            winning_trades = sum(1 for t in closed_trades if (t['pnl'] or 0) > 0)
            losing_trades = sum(1 for t in closed_trades if (t['pnl'] or 0) < 0)
            
            best_trade = None
            worst_trade = None
            if closed_trades:
                best = closed_trades[0]  # Already sorted DESC
                worst = closed_trades[-1]
                best_trade = {
                    'ticker': best['ticker'],
                    'pnl': best['pnl'],
                    'pct': ((best['exit_price'] - best['price']) / best['price']) * 100 if best['price'] else 0
                }
                worst_trade = {
                    'ticker': worst['ticker'],
                    'pnl': worst['pnl'],
                    'pct': ((worst['exit_price'] - worst['price']) / worst['price']) * 100 if worst['price'] else 0
                }
            
            # Unrealized P&L would need current prices - simplified here
            unrealized_pnl = 0.0  # TODO: fetch current prices for open positions
            
            win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
            
            return PerformanceReport(
                period=period,
                start_date=start_date,
                end_date=end_date,
                total_trades=total_trades,
                winning_trades=winning_trades,
                losing_trades=losing_trades,
                total_pnl=realized_pnl + unrealized_pnl,
                realized_pnl=realized_pnl,
                unrealized_pnl=unrealized_pnl,
                best_trade=best_trade,
                worst_trade=worst_trade,
                win_rate=win_rate
            )
            
        except Exception as e:
            logger.error(f"Error generating {period} report: {e}")
            return PerformanceReport(
                period=period, start_date=start_date, end_date=end_date,
                total_trades=0, winning_trades=0, losing_trades=0,
                total_pnl=0, realized_pnl=0, unrealized_pnl=0
            )
    
    async def send_daily_report(self):
        """Generate and send daily report via Telegram."""
        report = await self.generate_daily_report()
        await self._send_report(report)
        self._last_daily_report = datetime.now()
    
    async def send_weekly_report(self):
        """Generate and send weekly report via Telegram."""
        report = await self.generate_weekly_report()
        await self._send_report(report)
        self._last_weekly_report = datetime.now()
    
    async def _send_report(self, report: PerformanceReport):
        """Send report via Telegram."""
        if not self.telegram:
            logger.warning("No Telegram bot configured for reports")
            return
        
        # Format the report
        pnl_emoji = "🟢" if report.realized_pnl >= 0 else "🔴"
        period_label = "Daily" if report.period == "daily" else "Weekly"
        
        message = f"""
📊 <b>{period_label} Performance Report</b>

📅 {report.start_date} to {report.end_date}

<b>Summary</b>
• Total Trades: {report.total_trades}
• Win Rate: {report.win_rate:.1f}%
• Winning: {report.winning_trades} | Losing: {report.losing_trades}

<b>P&L</b>
{pnl_emoji} Realized: ${report.realized_pnl:+.2f}
"""
        
        if report.best_trade:
            message += f"\n🏆 Best: <code>{report.best_trade['ticker']}</code> ${report.best_trade['pnl']:+.2f} ({report.best_trade['pct']:+.1f}%)"
        
        if report.worst_trade:
            message += f"\n📉 Worst: <code>{report.worst_trade['ticker']}</code> ${report.worst_trade['pnl']:+.2f} ({report.worst_trade['pct']:+.1f}%)"
        
        try:
            await self.telegram.send_message(message.strip(), parse_mode="HTML")
            logger.info(f"Sent {report.period} performance report")
        except Exception as e:
            logger.error(f"Error sending report: {e}")
    
    def should_send_daily_report(self) -> bool:
        """Check if daily report should be sent (at market close)."""
        from analyzer.stock_trader import is_market_open, MARKET_CLOSE
        
        try:
            import pytz
            eastern = pytz.timezone('US/Eastern')
            now = datetime.now(eastern)
        except ImportError:
            now = datetime.now()
        
        # Send at 4:05 PM ET (shortly after market close)
        target_time = now.replace(hour=16, minute=5, second=0, microsecond=0)
        
        # Check if we're within 10 minutes of target and haven't sent today
        if abs((now - target_time).total_seconds()) < 600:  # Within 10 minutes
            if self._last_daily_report is None or self._last_daily_report.date() != now.date():
                return True
        
        return False
    
    def should_send_weekly_report(self) -> bool:
        """Check if weekly report should be sent (Friday after close)."""
        try:
            import pytz
            eastern = pytz.timezone('US/Eastern')
            now = datetime.now(eastern)
        except ImportError:
            now = datetime.now()
        
        # Send Friday at 4:15 PM ET
        if now.weekday() == 4:  # Friday
            target_time = now.replace(hour=16, minute=15, second=0, microsecond=0)
            if abs((now - target_time).total_seconds()) < 600:
                if self._last_weekly_report is None or \
                   (now - self._last_weekly_report).days >= 7:
                    return True
        
        return False


# Global instance
_reporter: Optional[PerformanceReporter] = None


def get_performance_reporter(telegram_bot=None) -> PerformanceReporter:
    """Get or create the performance reporter."""
    global _reporter
    if _reporter is None:
        _reporter = PerformanceReporter(telegram_bot)
    return _reporter


async def test_reporter():
    """Test the performance reporter."""
    from utils.telegram_bot import create_telegram_bot
    telegram = create_telegram_bot()
    reporter = PerformanceReporter(telegram)
    
    report = await reporter.generate_daily_report()
    print(f"Daily Report: {report}")
    
    await reporter.send_daily_report()


if __name__ == "__main__":
    asyncio.run(test_reporter())
