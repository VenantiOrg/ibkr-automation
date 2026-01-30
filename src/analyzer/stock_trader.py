"""
AI Stock Trader - Autonomous stock trading for S&P 100.

Uses DeepSeek to analyze market data and make trading decisions.
"""
import asyncio
import json
import html
from datetime import datetime, time
from typing import List, Dict, Optional
from dataclasses import dataclass, field

from openai import AsyncOpenAI

from config import get_settings
from utils.logger import get_logger
from utils import database as db
from market_data.market_context import get_market_context_provider, SP500_TICKERS

logger = get_logger("ai_stock_trader")


# US Market hours (Eastern Time)
MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)

# Extended hours
PREMARKET_OPEN = time(4, 0)   # Pre-market starts 4:00 AM ET
AFTERHOURS_CLOSE = time(20, 0)  # After-hours ends 8:00 PM ET


def is_market_open(extended_hours: bool = False) -> bool:
    """
    Check if US stock market is currently open.
    
    Args:
        extended_hours: If True, includes pre-market (4AM) and after-hours (8PM)
    
    Uses pytz if available, falls back to manual UTC offset.
    """
    try:
        # Try pytz first (more accurate for DST)
        try:
            import pytz
            eastern = pytz.timezone('US/Eastern')
            now_eastern = datetime.now(eastern)
        except ImportError:
            # Fallback: assume EST (-5) or EDT (-4) based on month
            from datetime import timezone, timedelta
            now_utc = datetime.now(timezone.utc)
            # Simple DST check: March-November = EDT (-4), else EST (-5)
            month = now_utc.month
            offset = -4 if 3 <= month <= 11 else -5
            eastern_tz = timezone(timedelta(hours=offset))
            now_eastern = now_utc.astimezone(eastern_tz)
        
        # Check weekday (0=Monday, 6=Sunday)
        if now_eastern.weekday() >= 5:  # Weekend
            return False
        
        current_time = now_eastern.time()
        
        if extended_hours:
            # Extended hours: 4:00 AM - 8:00 PM ET
            return PREMARKET_OPEN <= current_time <= AFTERHOURS_CLOSE
        else:
            # Regular hours: 9:30 AM - 4:00 PM ET
            return MARKET_OPEN <= current_time <= MARKET_CLOSE
        
    except Exception as e:
        logger.warning(f"Could not determine market hours: {e}")
        return True  # Assume open if can't determine


@dataclass
class StockDecision:
    """A trading decision from the AI."""
    ticker: str
    action: str  # BUY only
    confidence: int  # 0-100
    reasoning: str
    suggested_shares: int = 0
    executed: bool = False
    execution_cost: float = 0.0


class AIStockTrader:
    """
    Autonomous AI stock trader for S&P 100.
    
    Analyzes market data using DeepSeek and places trades via IBKR.
    
    Budget: Uses real IBKR available cash, capped at $300 total AI trades
    Per-trade limit: $30
    """
    
    ANALYSIS_PROMPT = """You are a quantitative stock analyst. Analyze the S&P 100 market data below and identify BUY opportunities.

## TRADING CONSTRAINTS:
- Available budget: ${available_budget:.2f}
- Maximum per trade: ${max_per_trade:.2f}
- You can only recommend S&P 100 stocks
- Focus on VALUE and MOMENTUM signals
- Avoid stocks that are up >5% (chasing pumps)
- **Only recommend BUY actions** - we do not support SELL at this time
- **Avoid stocks priced above ${max_per_trade:.2f}** (we need at least 1 share)

## CURRENT PORTFOLIO:
{portfolio_str}

## RECENTLY TRADED (avoid duplicates):
{recent_trades}

## MARKET DATA (S&P 100):
{market_data}

## ANALYSIS GUIDELINES:
1. Look for stocks trading BELOW their 50-day SMA (potential bounce)
2. Look for reasonable daily moves (-3% to +3% = normal volatility)
3. Consider stocks with price above 200-day SMA (long-term uptrend intact)
4. Diversify - don't recommend buying stocks we already hold
5. Prefer lower-priced stocks where we can buy whole shares

## OUTPUT FORMAT:
Return ONLY valid JSON with this structure:
```json
{{
  "analysis_summary": "Brief market overview",
  "decisions": [
    {{
      "ticker": "AAPL",
      "action": "BUY",
      "confidence": 75,
      "reasoning": "Trading 2% below 50 SMA, strong support at $175"
    }}
  ]
}}
```

If no good opportunities exist, return empty decisions array.
Limit to max 3 recommendations per analysis.
Only recommend BUY if confidence >= 65%.
"""

    def __init__(
        self,
        ibkr_client=None,
        telegram_bot=None,
        total_budget: float = 300.0,
        max_per_trade: float = 30.0,
        min_confidence: int = 65,
        cooldown_hours: int = 24
    ):
        self.ibkr = ibkr_client
        self.telegram = telegram_bot
        self.total_budget = total_budget
        self.max_per_trade = max_per_trade
        self.min_confidence = min_confidence
        self.cooldown_hours = cooldown_hours  # Configurable cooldown
        
        # Store settings for risk checks
        self.settings = get_settings()
        
        # DeepSeek client
        self.client = AsyncOpenAI(
            api_key=self.settings.deepseek.api_key,
            base_url=self.settings.deepseek.base_url
        )
        self.model = self.settings.deepseek.model
        
        # Market data provider
        self.market_provider = get_market_context_provider(self.settings.finnhub.api_key)
        
        self._last_analysis_time: Optional[datetime] = None
        
        logger.info(f"AIStockTrader initialized (budget=${total_budget}, max/trade=${max_per_trade}, cooldown={cooldown_hours}h)")
    
    async def analyze_and_trade(self) -> List[StockDecision]:
        """
        Main analysis loop: fetch market data, get AI decisions, execute trades.
        
        Returns list of decisions made.
        """
        logger.info("🤖 Starting AI stock analysis...")
        
        decisions = []
        
        # Pre-flight checks
        if not await self._preflight_checks():
            return []
        
        try:
            # Step 1: Get available budget from IBKR
            available_budget = await self._get_trading_budget()
            
            if available_budget < 10:  # Minimum meaningful trade
                logger.info(f"💰 Insufficient budget: ${available_budget:.2f} available")
                return []
            
            logger.info(f"💰 Available budget: ${available_budget:.2f}")
            
            # Step 2: Get current AI positions and recent trades
            positions = await db.get_ai_stock_positions()
            portfolio_str = self._format_portfolio(positions) if positions else "No current positions"
            
            recent_trades = await self._get_recent_trades()
            recent_str = ", ".join(recent_trades) if recent_trades else "None"
            
            # Step 3: Get market data
            market_context = await self.market_provider.get_cached_context()
            
            if not market_context:
                logger.warning("No market data available")
                return []
            
            # Step 4: Send to DeepSeek for analysis
            prompt = self.ANALYSIS_PROMPT.format(
                available_budget=available_budget,
                max_per_trade=self.max_per_trade,
                portfolio_str=portfolio_str,
                recent_trades=recent_str,
                market_data=market_context
            )
            
            ai_response = await self._get_ai_analysis(prompt)
            
            if not ai_response:
                logger.warning("No AI response received")
                return []
            
            # Step 5: Parse decisions
            decisions = self._parse_decisions(ai_response)
            
            if not decisions:
                logger.info("📊 No trading opportunities identified")
                return []  # Skip notification for empty results
            
            logger.info(f"📊 AI identified {len(decisions)} opportunities")
            
            # Step 6: Execute qualifying trades (with running budget)
            remaining_budget = available_budget
            for decision in decisions:
                if decision.confidence >= self.min_confidence:
                    if remaining_budget < 10:
                        logger.info(f"⏭️ Skipping {decision.ticker}: budget exhausted")
                        continue
                    
                    # Check for recent duplicate trades
                    if decision.ticker in recent_trades:
                        logger.info(f"⏭️ Skipping {decision.ticker}: traded recently (cooldown)")
                        continue
                    
                    cost = await self._execute_decision(decision, remaining_budget)
                    if cost > 0:
                        remaining_budget -= cost
                        decision.executed = True
                        decision.execution_cost = cost
                else:
                    logger.info(f"⏭️ Skipping {decision.ticker}: confidence {decision.confidence}% < {self.min_confidence}%")
            
            # Step 7: Notify via Telegram
            await self._send_notification(decisions, available_budget)
            
            self._last_analysis_time = datetime.now()
            
        except Exception as e:
            logger.error(f"Error in AI analysis: {e}", exc_info=True)
        
        return decisions
    
    async def _preflight_checks(self) -> bool:
        """Run pre-flight checks before analysis."""
        # Check IBKR connection (with auto-reconnect)
        if not self.ibkr:
            logger.warning("❌ No IBKR client configured - cannot trade")
            return False
        
        # Use ensure_connected for auto-reconnect
        if not await self.ibkr.ensure_connected():
            logger.warning("❌ IBKR not connected and reconnect failed - skipping analysis")
            return False
        
        # Check market hours
        if not is_market_open():
            logger.info("🕐 Market closed - skipping analysis")
            return False
        
        # Check daily loss limit
        daily_pnl = await db.get_daily_pnl()
        daily_loss_limit = self.settings.risk.daily_loss_limit_usd
        if daily_pnl < -daily_loss_limit:
            logger.warning(f"🛑 Daily loss limit exceeded (${daily_pnl:.2f} < -${daily_loss_limit:.2f}) - halting trading")
            return False
        
        return True
    
    async def _get_trading_budget(self) -> float:
        """
        Get available trading budget.
        
        Uses the lesser of:
        - IBKR available cash
        - Configured total budget minus already invested in AI trades
        """
        try:
            # Get real IBKR cash
            ibkr_cash = await self.ibkr.get_available_cash()
            
            # Get already invested in AI trades
            ai_invested = await db.get_ai_trader_budget_used()
            
            # Available is: min(IBKR cash, remaining budget allocation)
            budget_remaining = self.total_budget - ai_invested
            available = min(ibkr_cash, budget_remaining)
            
            logger.info(f"Budget calc: IBKR=${ibkr_cash:.2f}, AI invested=${ai_invested:.2f}, "
                       f"remaining allocation=${budget_remaining:.2f}, available=${available:.2f}")
            
            return max(0, available)
            
        except Exception as e:
            logger.error(f"Error calculating budget: {e}")
            return 0.0
    
    async def _get_recent_trades(self) -> List[str]:
        """Get tickers traded within cooldown period."""
        try:
            async with db.aiosqlite.connect(db.DATABASE_PATH) as conn:
                cursor = await conn.execute(
                    """
                    SELECT DISTINCT ticker FROM ai_stock_trades 
                    WHERE created_at > datetime('now', ?)
                    """,
                    (f'-{self.cooldown_hours} hours',)
                )
                rows = await cursor.fetchall()
                return [row[0] for row in rows]
        except Exception as e:
            logger.error(f"Error getting recent trades: {e}")
            return []
    
    def _format_portfolio(self, positions: List[Dict]) -> str:
        """Format current positions for prompt."""
        lines = []
        for pos in positions:
            lines.append(
                f"  {pos['ticker']}: {pos['total_shares']} shares @ ${pos['avg_price']:.2f} "
                f"(invested: ${pos['total_invested']:.2f})"
            )
        return "\n".join(lines) if lines else "No current positions"
    
    async def _get_ai_analysis(self, prompt: str) -> Optional[str]:
        """Get analysis from DeepSeek."""
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a quantitative stock analyst. Respond only with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=1500
            )
            
            content = response.choices[0].message.content
            logger.debug(f"AI response: {content[:500]}...")
            return content
            
        except Exception as e:
            logger.error(f"DeepSeek API error: {e}")
            return None
    
    def _parse_decisions(self, response: str) -> List[StockDecision]:
        """Parse AI response into structured decisions."""
        decisions = []
        
        try:
            # Extract JSON from response
            json_str = response
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                json_str = response.split("```")[1].split("```")[0]
            
            data = json.loads(json_str.strip())
            
            for d in data.get("decisions", []):
                ticker = d.get("ticker", "").upper()
                action = d.get("action", "BUY").upper()
                
                # Only accept BUY actions and valid S&P 100 tickers
                if ticker in SP500_TICKERS and action == "BUY":
                    decisions.append(StockDecision(
                        ticker=ticker,
                        action=action,
                        confidence=int(d.get("confidence", 0)),
                        reasoning=d.get("reasoning", "")
                    ))
            
            logger.info(f"Parsed {len(decisions)} valid BUY decisions from AI response")
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse AI response as JSON: {e}")
        except Exception as e:
            logger.error(f"Error parsing decisions: {e}")
        
        return decisions
    
    async def _execute_decision(self, decision: StockDecision, available_budget: float) -> float:
        """
        Execute a trading decision via IBKR.
        
        Returns the actual cost of the trade, or 0 if not executed.
        """
        try:
            # Calculate shares to buy (max $30 per trade)
            trade_amount = min(self.max_per_trade, available_budget)
            
            # Get current price from IBKR (more accurate than Finnhub for trading)
            price = await self.ibkr.get_stock_price(decision.ticker)
            
            if not price or price <= 0:
                logger.warning(f"Could not get price for {decision.ticker}")
                return 0.0
            
            shares = int(trade_amount / price)
            
            if shares < 1:
                logger.info(f"Cannot afford any shares of {decision.ticker} at ${price:.2f}")
                return 0.0
            
            actual_cost = shares * price
            
            logger.info(
                f"🎯 Executing: BUY {shares}x {decision.ticker} @ ${price:.2f} "
                f"(total: ${actual_cost:.2f}, confidence: {decision.confidence}%)"
            )
            
            # Place the order
            trade = await self.ibkr.place_stock_order(
                symbol=decision.ticker,
                quantity=shares,
                action="BUY",
                order_type="MKT"
            )
            
            if trade:
                # Save to database
                trade_id = await db.save_ai_stock_trade(
                    ticker=decision.ticker,
                    action="BUY",
                    shares=shares,
                    price=price,
                    confidence=decision.confidence,
                    reasoning=decision.reasoning,
                    ibkr_order_id=trade.order.orderId
                )
                
                decision.suggested_shares = shares
                
                logger.info(f"✅ Trade submitted: {decision.ticker} (DB ID: {trade_id}, IBKR ID: {trade.order.orderId})")
                return actual_cost
            else:
                logger.error(f"❌ Failed to place order for {decision.ticker}")
                return 0.0
                
        except Exception as e:
            logger.error(f"Error executing trade for {decision.ticker}: {e}", exc_info=True)
            return 0.0
    
    async def _send_notification(self, decisions: List[StockDecision], starting_budget: float):
        """Send Telegram notification about decisions."""
        if not self.telegram:
            return
        
        try:
            if not decisions:
                # No opportunities notification
                lines = ["<b>🤖 AI Stock Analysis Complete</b>\n"]
                lines.append("No trading opportunities identified this cycle.")
            else:
                lines = ["<b>🤖 AI Stock Analysis Complete</b>\n"]
                
                for d in decisions:
                    emoji = "✅" if d.executed else "⏭️"
                    shares_info = f" - {d.suggested_shares} shares (${d.execution_cost:.2f})" if d.executed else ""
                    # Escape HTML in reasoning to prevent parse errors
                    safe_reasoning = html.escape(d.reasoning[:100])
                    lines.append(
                        f"{emoji} <b>{d.ticker}</b>: {d.action} ({d.confidence}% conf){shares_info}\n"
                        f"   <i>{safe_reasoning}</i>"
                    )
            
            # Get budget status
            used = await db.get_ai_trader_budget_used()
            available = self.total_budget - used
            lines.append(f"\n💰 Budget: ${used:.2f} invested / ${available:.2f} remaining of ${self.total_budget:.2f}")
            
            message = "\n".join(lines)
            
            settings = get_settings()
            await self.telegram.bot.send_message(
                chat_id=settings.notifications.telegram_chat_id,
                text=message,
                parse_mode="HTML"
            )
            
            logger.info("Sent Telegram notification")
            
        except Exception as e:
            logger.error(f"Failed to send Telegram notification: {e}")


# Global instance
_trader: Optional[AIStockTrader] = None


def get_ai_stock_trader(
    ibkr_client=None,
    telegram_bot=None
) -> AIStockTrader:
    """Get or create the AI stock trader."""
    global _trader
    if _trader is None:
        settings = get_settings()
        _trader = AIStockTrader(
            ibkr_client=ibkr_client,
            telegram_bot=telegram_bot,
            total_budget=settings.ai_stock_trader.total_budget,
            max_per_trade=settings.ai_stock_trader.max_per_trade,
            min_confidence=settings.ai_stock_trader.min_confidence
        )
    return _trader


async def test_ai_stock_trader():
    """Test the AI stock trader (without IBKR execution)."""
    print("Testing market hours check...")
    print(f"  Market open: {is_market_open()}")
    
    trader = AIStockTrader()
    print("\nTesting analysis (no IBKR connected, will skip execution)...")
    decisions = await trader.analyze_and_trade()
    
    print(f"\n=== AI Stock Trader Test ===")
    print(f"Decisions: {len(decisions)}")
    for d in decisions:
        print(f"  {d.ticker}: {d.action} ({d.confidence}%) - {d.reasoning[:80]}")


if __name__ == "__main__":
    asyncio.run(test_ai_stock_trader())
