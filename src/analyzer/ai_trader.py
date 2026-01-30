"""
Gemini-powered price analyzer for autonomous trading decisions.

Sends live price data to Gemini and receives trading decisions:
- BUY: Go long on the stock
- SELL: Close position or go short
- HOLD: No action
"""
import asyncio
import json
from datetime import datetime
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from enum import Enum

import google.generativeai as genai

from config import get_settings
from models import TradingSignal, SignalType, ConfidenceLevel
from utils.logger import get_logger
from utils.rate_limiter import RateLimiters, retry_with_backoff, RetryConfigs

logger = get_logger("ai_trader")


class AIDecision(Enum):
    """AI trading decision."""
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"


@dataclass
class TradingDecision:
    """Result of AI analysis."""
    decision: AIDecision
    confidence: float  # 0.0 to 1.0
    reasoning: str
    entry_price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    position_size_pct: float = 1.0  # Percentage of max position


AI_TRADING_PROMPT = """You are an expert quantitative trader. Analyze the following real-time price data and make a trading decision.

**Stock:** {symbol}
**Current Price:** ${current_price:.2f}
**Price History (last 5 minutes, oldest to newest):**
{price_history}

**Recent Price Statistics:**
- High: ${high:.2f}
- Low: ${low:.2f}
- Change: {change_pct:.2%}
- Volatility: {volatility:.2%}
- Trend: {trend}

**Your Task:**
Analyze the price action and decide whether to:
- **BUY**: Enter a long position (price likely to go up)
- **SELL**: Exit or short (price likely to go down)
- **HOLD**: No action (uncertain or sideways)

Consider:
1. Price momentum and trend direction
2. Support/resistance levels in the data
3. Volatility and risk
4. Entry timing

Respond in JSON format:
{{
    "decision": "BUY" | "SELL" | "HOLD",
    "confidence": 0.0-1.0,
    "reasoning": "Brief explanation of your analysis",
    "entry_price": null or ideal entry price,
    "stop_loss": null or suggested stop loss,
    "take_profit": null or suggested target,
    "position_size_pct": 0.25-1.0 (how much of max position to use based on confidence)
}}

Be conservative. Only recommend BUY/SELL with high confidence (>0.7) and clear signals.
"""


class GeminiPriceAnalyzer:
    """Uses Gemini to analyze prices and make trading decisions."""
    
    # Compact prompt (fewer tokens)
    COMPACT_PROMPT = """Trading decision for {symbol}:

Price: ${current:.2f} | Open: ${open:.2f} | High: ${high:.2f} | Low: ${low:.2f}
Change: {change_pct}% | Trend: {trend_score} | Vol: {volatility}% | Mom: {momentum}%
Segment trends: {segments}

Respond JSON only:
{{"decision":"BUY|SELL|HOLD","confidence":0.0-1.0,"reasoning":"brief","stop_loss":null,"take_profit":null}}

Rules: confidence>0.7 for action, be conservative."""

    def __init__(self):
        settings = get_settings()
        genai.configure(api_key=settings.gemini.api_key)
        
        self.model = genai.GenerativeModel(
            model_name=settings.gemini.model,
            generation_config={
                "temperature": 0.2,
                "top_p": 0.8,
                "max_output_tokens": 200,  # Reduced from 500
            }
        )
        
        self.min_confidence = 0.7
        self.decision_cooldown = 60  # Seconds between calls per symbol
        self._last_decision: Dict[str, datetime] = {}
        self._last_summary: Dict[str, Dict] = {}  # Cache to detect unchanged data
    
    async def analyze_from_summary(
        self,
        summary: Dict[str, Any]
    ) -> Optional[TradingDecision]:
        """
        Analyze from pre-computed summary (more efficient).
        
        Args:
            summary: Output from PriceHistoryStore.get_price_summary()
            
        Returns:
            TradingDecision or None
        """
        if "error" in summary:
            return None
        
        symbol = summary["symbol"]
        
        # Check cooldown
        if symbol in self._last_decision:
            elapsed = (datetime.now() - self._last_decision[symbol]).total_seconds()
            if elapsed < self.decision_cooldown:
                return None
        
        # Skip if data hasn't meaningfully changed
        if symbol in self._last_summary:
            old = self._last_summary[symbol]
            if (abs(summary["current"] - old.get("current", 0)) < 0.01 and
                abs(summary["change_pct"] - old.get("change_pct", 0)) < 0.1):
                logger.debug(f"Skipping {symbol} - no meaningful change")
                return None
        
        self._last_summary[symbol] = summary.copy()
        
        # Interpret trend score
        ts = summary["trend_score"]
        if ts > 0.005:
            trend = f"UP({ts:.3f})"
        elif ts < -0.005:
            trend = f"DOWN({ts:.3f})"
        else:
            trend = f"FLAT({ts:.3f})"
        
        prompt = self.COMPACT_PROMPT.format(
            symbol=symbol,
            current=summary["current"],
            open=summary["open"],
            high=summary["high"],
            low=summary["low"],
            change_pct=summary["change_pct"],
            trend_score=trend,
            volatility=summary["volatility"],
            momentum=summary["momentum"],
            segments=summary.get("segment_trend", [])
        )
        
        try:
            await RateLimiters.gemini.acquire()
            
            async def call_api():
                return self.model.generate_content(prompt)
            
            response = await retry_with_backoff(call_api, RetryConfigs.api)
            
            # Parse response
            text = response.text.strip()
            # Handle markdown code blocks
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            
            result = json.loads(text)
            
            decision = TradingDecision(
                decision=AIDecision(result["decision"].lower()),
                confidence=float(result.get("confidence", 0.5)),
                reasoning=result.get("reasoning", ""),
                entry_price=summary["current"],
                stop_loss=result.get("stop_loss"),
                take_profit=result.get("take_profit"),
                position_size_pct=min(result.get("confidence", 0.5), 1.0)
            )
            
            self._last_decision[symbol] = datetime.now()
            
            logger.info(
                f"🤖 {symbol}: {decision.decision.value.upper()} "
                f"({decision.confidence:.0%}) - {decision.reasoning[:50]}"
            )
            
            return decision
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e}")
            return None
        except Exception as e:
            logger.error(f"AI error: {e}")
            return None
    
    async def analyze(
        self,
        symbol: str,
        current_price: float,
        price_history: List[float],
    ) -> Optional[TradingDecision]:
        """Legacy method - builds summary internally."""
        if len(price_history) < 30:
            return None
        
        # Build summary
        prices = price_history
        high = max(prices)
        low = min(prices)
        open_price = prices[0]
        change_pct = (current_price - open_price) / open_price * 100 if open_price else 0
        
        mean = sum(prices) / len(prices)
        variance = sum((p - mean) ** 2 for p in prices) / len(prices)
        volatility = (variance ** 0.5) / mean * 100 if mean else 0
        
        momentum = (prices[-1] - prices[-30]) / prices[-30] * 100 if prices[-30] else 0
        
        seg_size = len(prices) // 5
        segments = [prices[i*seg_size:(i+1)*seg_size] for i in range(5)]
        seg_avgs = [sum(s)/len(s) if s else 0 for s in segments]
        trend_score = (seg_avgs[-1] - seg_avgs[0]) / seg_avgs[0] if seg_avgs[0] else 0
        
        summary = {
            "symbol": symbol,
            "current": current_price,
            "open": open_price,
            "high": high,
            "low": low,
            "change_pct": round(change_pct, 2),
            "trend_score": round(trend_score, 4),
            "volatility": round(volatility, 2),
            "momentum": round(momentum, 2),
            "segment_trend": [round((seg_avgs[i+1] - seg_avgs[i]) / seg_avgs[i] * 100, 2) 
                            if seg_avgs[i] else 0 for i in range(len(seg_avgs)-1)]
        }
        
        return await self.analyze_from_summary(summary)
    
    def decision_to_signal(
        self,
        symbol: str,
        decision: TradingDecision,
        current_price: float
    ) -> Optional[TradingSignal]:
        """Convert AI decision to a TradingSignal."""
        if decision.decision == AIDecision.HOLD:
            return None
        
        if decision.confidence < self.min_confidence:
            logger.info(f"Confidence too low ({decision.confidence:.0%}), holding")
            return None
        
        signal_type = SignalType.STOCK_BUY if decision.decision == AIDecision.BUY else SignalType.STOCK_SELL
        
        # Map confidence to level
        if decision.confidence >= 0.9:
            conf_level = ConfidenceLevel.HIGH
        elif decision.confidence >= 0.7:
            conf_level = ConfidenceLevel.MEDIUM
        else:
            conf_level = ConfidenceLevel.LOW
        
        return TradingSignal(
            tweet_id=f"ai_{symbol}_{int(datetime.now().timestamp())}",
            raw_tweet=f"AI Decision: {decision.decision.value.upper()} {symbol}",
            signal_type=signal_type,
            ticker=symbol,
            entry_price=decision.entry_price or current_price,
            stop_loss=decision.stop_loss,
            take_profit=decision.take_profit,
            confidence=conf_level,
            reasoning=decision.reasoning
        )


# Global analyzer
_analyzer = None


def get_ai_analyzer():
    """
    Get or create the AI analyzer based on config.
    
    Supports: "gemini", "deepseek"
    """
    global _analyzer
    if _analyzer is not None:
        return _analyzer
    
    settings = get_settings()
    provider = getattr(settings, 'ai_provider', 'gemini')
    
    if provider == "deepseek":
        try:
            from .deepseek import get_deepseek_client
            _analyzer = DeepSeekAdapter(get_deepseek_client())
            logger.info("Using DeepSeek AI provider")
        except ImportError as e:
            logger.error(f"DeepSeek unavailable: {e}. Falling back to Gemini.")
            _analyzer = GeminiPriceAnalyzer()
    else:
        _analyzer = GeminiPriceAnalyzer()
        logger.info("Using Gemini AI provider")
    
    return _analyzer


class DeepSeekAdapter:
    """Adapter to make DeepSeek client compatible with GeminiPriceAnalyzer interface."""
    
    def __init__(self, client):
        self.client = client
        self.min_confidence = 0.7
    
    async def analyze_from_summary(self, summary: Dict[str, Any]) -> Optional[TradingDecision]:
        """Analyze using DeepSeek and return TradingDecision."""
        result = await self.client.analyze_from_summary(summary)
        
        if not result:
            return None
        
        return TradingDecision(
            decision=AIDecision(result.get("decision", "hold").lower()),
            confidence=float(result.get("confidence", 0.5)),
            reasoning=result.get("reasoning", ""),
            entry_price=summary.get("current"),
            stop_loss=result.get("stop_loss"),
            take_profit=result.get("take_profit"),
            position_size_pct=min(result.get("confidence", 0.5), 1.0)
        )
    
    async def analyze(self, symbol: str, current_price: float, price_history: List[float]) -> Optional[TradingDecision]:
        """Legacy analyze method - builds summary internally."""
        if len(price_history) < 30:
            return None
        
        # Build summary
        prices = price_history
        high = max(prices)
        low = min(prices)
        open_price = prices[0]
        change_pct = (current_price - open_price) / open_price * 100 if open_price else 0
        
        mean = sum(prices) / len(prices)
        variance = sum((p - mean) ** 2 for p in prices) / len(prices)
        volatility = (variance ** 0.5) / mean * 100 if mean else 0
        
        momentum = (prices[-1] - prices[-30]) / prices[-30] * 100 if prices[-30] else 0
        
        seg_size = len(prices) // 5
        segments = [prices[i*seg_size:(i+1)*seg_size] for i in range(5)]
        seg_avgs = [sum(s)/len(s) if s else 0 for s in segments]
        trend_score = (seg_avgs[-1] - seg_avgs[0]) / seg_avgs[0] if seg_avgs[0] else 0
        
        summary = {
            "symbol": symbol,
            "current": current_price,
            "open": open_price,
            "high": high,
            "low": low,
            "change_pct": round(change_pct, 2),
            "trend_score": round(trend_score, 4),
            "volatility": round(volatility, 2),
            "momentum": round(momentum, 2),
            "segment_trend": [round((seg_avgs[i+1] - seg_avgs[i]) / seg_avgs[i] * 100, 2) 
                            if seg_avgs[i] else 0 for i in range(len(seg_avgs)-1)]
        }
        
        return await self.analyze_from_summary(summary)
    
    def decision_to_signal(self, symbol: str, decision: TradingDecision, current_price: float) -> Optional[TradingSignal]:
        """Convert decision to TradingSignal (same as Gemini)."""
        if decision.decision == AIDecision.HOLD:
            return None
        
        if decision.confidence < self.min_confidence:
            return None
        
        signal_type = SignalType.STOCK_BUY if decision.decision == AIDecision.BUY else SignalType.STOCK_SELL
        
        if decision.confidence >= 0.9:
            conf_level = ConfidenceLevel.HIGH
        elif decision.confidence >= 0.7:
            conf_level = ConfidenceLevel.MEDIUM
        else:
            conf_level = ConfidenceLevel.LOW
        
        return TradingSignal(
            tweet_id=f"deepseek_{symbol}_{int(datetime.now().timestamp())}",
            raw_tweet=f"DeepSeek: {decision.decision.value.upper()} {symbol}",
            signal_type=signal_type,
            ticker=symbol,
            entry_price=decision.entry_price or current_price,
            stop_loss=decision.stop_loss,
            take_profit=decision.take_profit,
            confidence=conf_level,
            reasoning=decision.reasoning
        )


async def test_analyzer():
    """Test the AI analyzer."""
    analyzer = GeminiPriceAnalyzer()
    
    # Simulate price data (upward trend)
    prices = [100.0 + i * 0.1 + (i % 3) * 0.05 for i in range(60)]
    current = prices[-1]
    
    print(f"Testing with {len(prices)} price points, current: ${current:.2f}")
    
    decision = await analyzer.analyze("TEST", current, prices)
    
    if decision:
        print(f"Decision: {decision.decision.value}")
        print(f"Confidence: {decision.confidence:.0%}")
        print(f"Reasoning: {decision.reasoning}")
        print(f"Entry: {decision.entry_price}, SL: {decision.stop_loss}, TP: {decision.take_profit}")
    else:
        print("No decision (cooldown or error)")


if __name__ == "__main__":
    asyncio.run(test_analyzer())
