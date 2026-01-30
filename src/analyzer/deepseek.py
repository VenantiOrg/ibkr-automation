"""
DeepSeek AI client for trading decisions.

Uses OpenAI-compatible API with DeepSeek base URL.
"""
import asyncio
import json
from datetime import datetime
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

from openai import AsyncOpenAI

from config import get_settings
from utils.logger import get_logger
from utils.rate_limiter import RateLimiters, retry_with_backoff, RetryConfigs

logger = get_logger("deepseek")


# Compact prompt (same as AI trader)
DEEPSEEK_TRADING_PROMPT = """Trading decision for {symbol}:

Price: ${current:.2f} | Open: ${open:.2f} | High: ${high:.2f} | Low: ${low:.2f}
Change: {change_pct}% | Trend: {trend_score} | Vol: {volatility}% | Mom: {momentum}%
Segment trends: {segments}

Respond JSON only:
{{"decision":"BUY|SELL|HOLD","confidence":0.0-1.0,"reasoning":"brief","stop_loss":null,"take_profit":null}}

Rules: confidence>0.7 for action, be conservative."""


class DeepSeekClient:
    """DeepSeek AI client using OpenAI-compatible API."""
    
    def __init__(self):
        import os
        settings = get_settings()
        
        # Get DeepSeek config (Pydantic model)
        ds_config = settings.deepseek
        
        # Get API key - try settings first, then env var
        api_key = ds_config.api_key or os.getenv('DEEPSEEK_API_KEY', '')
        if not api_key:
            raise ValueError(
                "DeepSeek API key not configured. "
                "Set DEEPSEEK_API_KEY environment variable or in settings.yaml"
            )
        
        base_url = ds_config.base_url
        self.model = ds_config.model
        
        # Initialize OpenAI client with DeepSeek base URL
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url
        )
        
        # Settings
        self.min_confidence = 0.7
        self.decision_cooldown = 60
        self._last_decision: Dict[str, datetime] = {}
        self._last_summary: Dict[str, Dict] = {}
        
        logger.info(f"DeepSeek client initialized (model: {self.model})")
    
    async def analyze_from_summary(
        self,
        summary: Dict[str, Any]
    ) -> Optional[Dict]:
        """
        Analyze price summary and return trading decision.
        
        Args:
            summary: Price summary from PriceHistoryStore
            
        Returns:
            Dict with decision, confidence, reasoning, or None
        """
        if "error" in summary:
            return None
        
        symbol = summary["symbol"]
        
        # Check cooldown
        if symbol in self._last_decision:
            elapsed = (datetime.now() - self._last_decision[symbol]).total_seconds()
            if elapsed < self.decision_cooldown:
                return None
        
        # Skip if data hasn't changed
        if symbol in self._last_summary:
            old = self._last_summary[symbol]
            if (abs(summary["current"] - old.get("current", 0)) < 0.01 and
                abs(summary["change_pct"] - old.get("change_pct", 0)) < 0.1):
                return None
        
        self._last_summary[symbol] = summary.copy()
        
        # Format trend
        ts = summary["trend_score"]
        if ts > 0.005:
            trend = f"UP({ts:.3f})"
        elif ts < -0.005:
            trend = f"DOWN({ts:.3f})"
        else:
            trend = f"FLAT({ts:.3f})"
        
        prompt = DEEPSEEK_TRADING_PROMPT.format(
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
            await RateLimiters.gemini.acquire()  # Reuse rate limiter
            
            async def call_api():
                return await self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a quantitative trading AI. Respond only in JSON."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.2,
                    max_tokens=200
                )
            
            response = await retry_with_backoff(call_api, RetryConfigs.api)
            
            # Parse response
            text = response.choices[0].message.content.strip()
            
            # Handle markdown code blocks
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            
            result = json.loads(text)
            
            self._last_decision[symbol] = datetime.now()
            
            logger.info(
                f"🧠 DeepSeek {symbol}: {result.get('decision', 'HOLD')} "
                f"({result.get('confidence', 0):.0%}) - {result.get('reasoning', '')[:50]}"
            )
            
            return result
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e}")
            return None
        except Exception as e:
            logger.error(f"DeepSeek error: {e}")
            return None


# Global instance
_client: Optional[DeepSeekClient] = None


def get_deepseek_client() -> DeepSeekClient:
    """Get or create the DeepSeek client."""
    global _client
    if _client is None:
        _client = DeepSeekClient()
    return _client


async def test_deepseek():
    """Test DeepSeek client."""
    client = DeepSeekClient()
    
    summary = {
        "symbol": "TEST",
        "current": 185.50,
        "open": 184.00,
        "high": 186.00,
        "low": 183.50,
        "change_pct": 0.82,
        "trend_score": 0.008,
        "volatility": 0.5,
        "momentum": 1.2,
        "segment_trend": [0.1, 0.2, 0.3, 0.1]
    }
    
    result = await client.analyze_from_summary(summary)
    print(f"Result: {result}")


if __name__ == "__main__":
    asyncio.run(test_deepseek())
