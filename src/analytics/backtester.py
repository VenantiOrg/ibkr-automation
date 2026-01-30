"""
Backtesting module for historical signal analysis.

Analyzes past signals to evaluate accuracy and performance.
"""
import asyncio
from datetime import datetime, date, timedelta
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from collections import defaultdict

from utils.logger import get_logger
from utils import database as db

logger = get_logger("backtester")


@dataclass
class BacktestResult:
    """Result of backtesting a single signal."""
    signal_id: int
    ticker: str
    signal_type: str
    entry_date: date
    entry_price: float
    exit_date: Optional[date]
    exit_price: Optional[float]
    pnl_pct: Optional[float]
    outcome: str  # 'win', 'loss', 'open', 'unknown'


@dataclass
class BacktestReport:
    """Summary report of backtesting results."""
    total_signals: int
    actionable_signals: int
    traded_signals: int
    
    wins: int
    losses: int
    win_rate: float
    
    total_pnl_pct: float
    avg_pnl_pct: float
    max_win_pct: float
    max_loss_pct: float
    
    by_ticker: Dict[str, Dict[str, Any]]
    by_confidence: Dict[str, Dict[str, Any]]


class Backtester:
    """Backtests historical signals."""
    
    def __init__(self):
        self.results: List[BacktestResult] = []
    
    async def run(
        self,
        start_date: date = None,
        end_date: date = None,
        ticker_filter: str = None
    ) -> BacktestReport:
        """
        Run backtesting on historical signals.
        
        Args:
            start_date: Start of period (default: 30 days ago)
            end_date: End of period (default: today)
            ticker_filter: Optional ticker to filter
            
        Returns:
            BacktestReport with analysis results
        """
        if start_date is None:
            start_date = date.today() - timedelta(days=30)
        if end_date is None:
            end_date = date.today()
        
        logger.info(f"Running backtest from {start_date} to {end_date}")
        
        # Get signals from database
        signals = await self._get_signals(start_date, end_date, ticker_filter)
        
        logger.info(f"Found {len(signals)} signals to analyze")
        
        # Analyze each signal
        self.results = []
        for signal in signals:
            result = await self._analyze_signal(signal)
            if result:
                self.results.append(result)
        
        # Generate report
        return self._generate_report(signals)
    
    async def _get_signals(
        self,
        start_date: date,
        end_date: date,
        ticker_filter: str = None
    ) -> List[dict]:
        """Get signals from database."""
        # This would query the actual database
        # For now, return empty list - implement actual query
        import aiosqlite
        from utils.database import DATABASE_PATH
        
        try:
            async with aiosqlite.connect(DATABASE_PATH) as conn:
                conn.row_factory = aiosqlite.Row
                
                query = """
                    SELECT * FROM signals 
                    WHERE date(created_at) BETWEEN ? AND ?
                """
                params = [start_date.isoformat(), end_date.isoformat()]
                
                if ticker_filter:
                    query += " AND ticker = ?"
                    params.append(ticker_filter)
                
                query += " ORDER BY created_at DESC"
                
                cursor = await conn.execute(query, params)
                rows = await cursor.fetchall()
                
                return [dict(row) for row in rows]
        except Exception as e:
            logger.error(f"Error fetching signals: {e}")
            return []
    
    async def _analyze_signal(self, signal: dict) -> Optional[BacktestResult]:
        """Analyze a single signal's outcome."""
        ticker = signal.get('ticker')
        if not ticker:
            return None
        
        signal_type = signal.get('signal_type')
        entry_price = signal.get('entry_price')
        
        # Try to get trade data for this signal
        trade = await self._get_trade_for_signal(signal.get('id'))
        
        if trade:
            exit_price = trade.get('current_price') or trade.get('entry_price')
            entry_price = trade.get('entry_price')
            
            if entry_price and exit_price:
                pnl_pct = (exit_price - entry_price) / entry_price
                outcome = 'win' if pnl_pct > 0 else 'loss'
            else:
                pnl_pct = None
                outcome = 'unknown'
            
            return BacktestResult(
                signal_id=signal.get('id'),
                ticker=ticker,
                signal_type=signal_type,
                entry_date=date.fromisoformat(signal.get('created_at')[:10]),
                entry_price=entry_price or 0,
                exit_date=date.today(),  # Simplified
                exit_price=exit_price,
                pnl_pct=pnl_pct,
                outcome=outcome
            )
        
        # Signal wasn't traded
        return BacktestResult(
            signal_id=signal.get('id'),
            ticker=ticker,
            signal_type=signal_type,
            entry_date=date.fromisoformat(signal.get('created_at')[:10]),
            entry_price=entry_price or 0,
            exit_date=None,
            exit_price=None,
            pnl_pct=None,
            outcome='open'
        )
    
    async def _get_trade_for_signal(self, signal_id: int) -> Optional[dict]:
        """Get trade record for a signal."""
        import aiosqlite
        from utils.database import DATABASE_PATH
        
        try:
            async with aiosqlite.connect(DATABASE_PATH) as conn:
                conn.row_factory = aiosqlite.Row
                cursor = await conn.execute(
                    "SELECT * FROM trades WHERE signal_id = ?",
                    (signal_id,)
                )
                row = await cursor.fetchone()
                return dict(row) if row else None
        except Exception:
            return None
    
    def _generate_report(self, signals: List[dict]) -> BacktestReport:
        """Generate summary report."""
        # Count outcomes
        wins = [r for r in self.results if r.outcome == 'win']
        losses = [r for r in self.results if r.outcome == 'loss']
        traded = [r for r in self.results if r.outcome in ('win', 'loss')]
        
        # Calculate metrics
        total_pnl = sum(r.pnl_pct or 0 for r in traded)
        avg_pnl = total_pnl / len(traded) if traded else 0
        
        win_pnls = [r.pnl_pct for r in wins if r.pnl_pct]
        loss_pnls = [r.pnl_pct for r in losses if r.pnl_pct]
        
        # By ticker breakdown
        by_ticker = defaultdict(lambda: {'count': 0, 'wins': 0, 'losses': 0, 'pnl': 0})
        for r in self.results:
            by_ticker[r.ticker]['count'] += 1
            if r.outcome == 'win':
                by_ticker[r.ticker]['wins'] += 1
            elif r.outcome == 'loss':
                by_ticker[r.ticker]['losses'] += 1
            by_ticker[r.ticker]['pnl'] += r.pnl_pct or 0
        
        # By confidence breakdown
        by_confidence = defaultdict(lambda: {'count': 0, 'wins': 0, 'losses': 0})
        for signal in signals:
            conf = signal.get('confidence', 'unknown')
            by_confidence[conf]['count'] += 1
        
        return BacktestReport(
            total_signals=len(signals),
            actionable_signals=len([s for s in signals if s.get('signal_type') in ('options_call', 'options_put', 'stock_buy')]),
            traded_signals=len(traded),
            wins=len(wins),
            losses=len(losses),
            win_rate=len(wins) / len(traded) if traded else 0,
            total_pnl_pct=total_pnl,
            avg_pnl_pct=avg_pnl,
            max_win_pct=max(win_pnls) if win_pnls else 0,
            max_loss_pct=min(loss_pnls) if loss_pnls else 0,
            by_ticker=dict(by_ticker),
            by_confidence=dict(by_confidence)
        )
    
    def print_report(self, report: BacktestReport):
        """Print formatted report."""
        print("\n" + "=" * 60)
        print("BACKTEST REPORT")
        print("=" * 60)
        
        print(f"\nSignals: {report.total_signals} total, {report.actionable_signals} actionable, {report.traded_signals} traded")
        print(f"Win Rate: {report.win_rate:.1%} ({report.wins}W / {report.losses}L)")
        print(f"Total P&L: {report.total_pnl_pct:.1%}")
        print(f"Average P&L: {report.avg_pnl_pct:.1%}")
        print(f"Max Win: {report.max_win_pct:.1%}")
        print(f"Max Loss: {report.max_loss_pct:.1%}")
        
        if report.by_ticker:
            print("\nBy Ticker:")
            for ticker, data in sorted(report.by_ticker.items(), key=lambda x: -x[1]['count'])[:10]:
                print(f"  {ticker}: {data['count']} signals, {data['wins']}W/{data['losses']}L, {data['pnl']:.1%} P&L")
        
        print("=" * 60 + "\n")


async def run_backtest():
    """Run backtesting from command line."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Backtest trading signals")
    parser.add_argument("--days", type=int, default=30, help="Days to look back")
    parser.add_argument("--ticker", type=str, help="Filter by ticker")
    
    args = parser.parse_args()
    
    backtester = Backtester()
    
    start_date = date.today() - timedelta(days=args.days)
    
    report = await backtester.run(
        start_date=start_date,
        ticker_filter=args.ticker
    )
    
    backtester.print_report(report)


if __name__ == "__main__":
    asyncio.run(run_backtest())
