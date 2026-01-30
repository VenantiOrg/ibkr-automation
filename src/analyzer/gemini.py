"""
Gemini API integration for extracting trading signals from tweets.
"""
import json
import re
from datetime import datetime, date
from typing import Optional

import google.generativeai as genai

from config import get_settings
from models import Tweet, TradingSignal, SignalType, ConfidenceLevel
from utils.logger import get_logger
from utils.rate_limiter import RateLimiters, retry_with_backoff, RetryConfigs

logger = get_logger("gemini")


# JSON schema for structured output
TRADING_SIGNAL_SCHEMA = {
    "type": "object",
    "properties": {
        "signal_type": {
            "type": "string",
            "enum": ["options_call", "options_put", "stock_buy", "stock_sell", "sentiment", "ignore"],
            "description": "Type of trading signal"
        },
        "ticker": {
            "type": "string",
            "description": "Stock ticker symbol (e.g., DJT, BYND, GME)"
        },
        "strike_price": {
            "type": "number",
            "description": "Option strike price"
        },
        "expiry_date": {
            "type": "string",
            "description": "Option expiration date in YYYY-MM-DD format"
        },
        "option_type": {
            "type": "string",
            "enum": ["call", "put"],
            "description": "Option type"
        },
        "entry_price": {
            "type": "number",
            "description": "Suggested entry price"
        },
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"],
            "description": "Confidence level of the signal"
        },
        "reasoning": {
            "type": "string",
            "description": "Explanation of the signal extraction"
        }
    },
    "required": ["signal_type", "confidence", "reasoning"]
}


ANALYSIS_PROMPT = """You are a trading signal extractor. Analyze the following tweet from a trading account and extract any actionable trading signals.

**Tweet:**
{tweet_text}

**Instructions:**
1. Identify if this contains a specific options or stock trade recommendation
2. Look for option patterns like "$TICKER Strike Call/Put MM/DD" 
   - Example: "$DJT 12 Call 12/5" means DJT, strike 12, call option, expires Dec 5
   - Example: "$BYND 7.5 Put 12/20" means BYND, strike 7.5, put option, expires Dec 20
3. Extract entry price if mentioned (e.g., "at 0.09" means $0.09)
4. Determine confidence based on language:
   - "High Confidence 🚨" or explicit high confidence mentions = high
   - Standard trade callouts = medium
   - Sentiment or speculation = low
5. Mark as "ignore" if it's:
   - A giveaway or contest ("giving away", "like & comment")
   - Engagement bait ("comment Ready", "must be following")
   - Past results or brags without actionable info
   - General market sentiment without specific trades

**For the expiry date:**
- If year is not specified, assume the current year ({current_year})
- If the expiry would be in the past, assume next year
- Convert to YYYY-MM-DD format

**Examples:**
- "$DJT 12 Call 12/5 at 0.09 🚨" → options_call, ticker: DJT, strike: 12, expiry: 2024-12-05, entry: 0.09, confidence: medium
- "High Confidence 🚨 $DJT 12 Call 12/5" → options_call, ticker: DJT, strike: 12, confidence: high
- "GIVING AWAY 1000 $BYND SHARES" → ignore (giveaway)
- "OMG $BYND IS GOING PARABOLIC" → sentiment, ticker: BYND, confidence: low

Return a JSON object matching the schema."""


class GeminiAnalyzer:
    """Analyzes tweets using Gemini API to extract trading signals."""
    
    def __init__(self):
        settings = get_settings()
        
        if not settings.gemini.api_key:
            raise ValueError(
                "Gemini API key not configured. "
                "Set GEMINI_API_KEY environment variable or in settings.yaml"
            )
        
        genai.configure(api_key=settings.gemini.api_key)
        
        self.model = genai.GenerativeModel(
            model_name=settings.gemini.model,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                response_schema=TRADING_SIGNAL_SCHEMA
            )
        )
        
        logger.info(f"Initialized Gemini analyzer with model: {settings.gemini.model}")
    
    async def analyze_tweet(self, tweet: Tweet) -> TradingSignal:
        """
        Analyze a tweet and extract trading signal.
        
        Args:
            tweet: The tweet to analyze
            
        Returns:
            TradingSignal with extracted information
        """
        prompt = ANALYSIS_PROMPT.format(
            tweet_text=tweet.full_text,  # Use full_text to include quoted content
            current_year=datetime.now().year
        )
        
        try:
            # Apply rate limiting
            await RateLimiters.gemini.acquire()
            
            # Retry with backoff on transient errors
            async def call_gemini():
                return self.model.generate_content(prompt)
            
            response = await retry_with_backoff(call_gemini, RetryConfigs.api)
            
            # Parse the JSON response
            result = json.loads(response.text)
            
            # Convert to TradingSignal
            signal = self._parse_result(result, tweet)
            
            logger.info(
                f"Analyzed tweet {tweet.tweet_id}: "
                f"{signal.signal_type.value} "
                f"(confidence: {signal.confidence.value})"
            )
            
            return signal
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Gemini response: {e}")
            return self._create_fallback_signal(tweet, str(e))
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            return self._create_fallback_signal(tweet, str(e))
    
    def _parse_result(self, result: dict, tweet: Tweet) -> TradingSignal:
        """Parse Gemini result into TradingSignal."""
        # Parse expiry date if present
        expiry_date = None
        if result.get("expiry_date"):
            try:
                expiry_date = date.fromisoformat(result["expiry_date"])
            except ValueError:
                # Try parsing common formats
                expiry_date = self._parse_date(result["expiry_date"])
        
        return TradingSignal(
            signal_type=SignalType(result.get("signal_type", "ignore")),
            ticker=result.get("ticker"),
            strike_price=result.get("strike_price"),
            expiry_date=expiry_date,
            option_type=result.get("option_type"),
            entry_price=result.get("entry_price"),
            confidence=ConfidenceLevel(result.get("confidence", "low")),
            reasoning=result.get("reasoning", "No reasoning provided"),
            raw_tweet=tweet.text,
            tweet_id=tweet.tweet_id
        )
    
    def _parse_date(self, date_str: str) -> Optional[date]:
        """Parse various date formats."""
        formats = [
            "%Y-%m-%d",
            "%m/%d/%Y",
            "%m/%d/%y",
            "%m/%d",
        ]
        
        for fmt in formats:
            try:
                parsed = datetime.strptime(date_str, fmt)
                if parsed.year == 1900:  # No year in format
                    parsed = parsed.replace(year=datetime.now().year)
                return parsed.date()
            except ValueError:
                continue
        
        return None
    
    def _create_fallback_signal(self, tweet: Tweet, error: str) -> TradingSignal:
        """Create a fallback signal when parsing fails."""
        return TradingSignal(
            signal_type=SignalType.IGNORE,
            confidence=ConfidenceLevel.LOW,
            reasoning=f"Failed to analyze: {error}",
            raw_tweet=tweet.text,
            tweet_id=tweet.tweet_id
        )


async def test_analyzer():
    """Test the Gemini analyzer with sample tweets."""
    import os
    
    # Sample tweets from @vulturetrades
    test_tweets = [
        Tweet(
            tweet_id="1",
            text="$DJT 12 Call 12/5 at 0.09 🚨",
            author="vulturetrades",
            timestamp=datetime.now(),
            url="https://x.com/vulturetrades/status/1"
        ),
        Tweet(
            tweet_id="2",
            text="High Confidence 🚨 Quote: $DJT 12 Call 12/5 at 0.09 🚨",
            author="vulturetrades",
            timestamp=datetime.now(),
            url="https://x.com/vulturetrades/status/2"
        ),
        Tweet(
            tweet_id="3",
            text="GIVING AWAY 1000 $BYND SHARES TO SOMEONE WHO LIKES THIS POST. LIKE & COMMENT \"$BYND\" (Must be following to DM) 👇",
            author="vulturetrades",
            timestamp=datetime.now(),
            url="https://x.com/vulturetrades/status/3"
        ),
    ]
    
    analyzer = GeminiAnalyzer()
    
    for tweet in test_tweets:
        print(f"\n{'='*50}")
        print(f"Tweet: {tweet.text[:80]}...")
        signal = await analyzer.analyze_tweet(tweet)
        print(f"Signal Type: {signal.signal_type.value}")
        print(f"Ticker: {signal.ticker}")
        if signal.is_option:
            print(f"Strike: {signal.strike_price}")
            print(f"Expiry: {signal.expiry_date}")
            print(f"Type: {signal.option_type}")
        print(f"Entry: {signal.entry_price}")
        print(f"Confidence: {signal.confidence.value}")
        print(f"Reasoning: {signal.reasoning}")


if __name__ == "__main__":
    import asyncio
    asyncio.run(test_analyzer())
