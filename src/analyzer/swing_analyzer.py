"""
Swing Trade Analyzer using DeepSeek + Finnhub.

Analyzes tweets from Tampermonkey to identify optionable stocks with swing potential.
"""
import asyncio
import json
import httpx
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from openai import AsyncOpenAI

from config import get_settings
from utils.logger import get_logger
from utils.telegram_bot import create_telegram_bot
from market_data.market_context import get_market_context_provider

logger = get_logger("swing_analyzer")


@dataclass
class SwingCandidate:
    """A potential swing trade candidate."""
    ticker: str
    direction: str  # CALL or PUT
    confidence: int  # 0-100
    entry_reason: str
    current_price: Optional[float] = None
    price_change_pct: Optional[float] = None
    sma_50: Optional[float] = None
    sma_200: Optional[float] = None
    verdict: Optional[str] = None
    strike: Optional[float] = None  # Explicit strike from tweet, or None for ATM
    expiry_date: Optional[str] = None  # Explicit expiry from tweet (YYYYMMDD), or None for 45 DTE



class SwingAnalyzer:
    """Analyzes tweets for swing trade opportunities using DeepSeek + Finnhub."""
    
    ANALYSIS_PROMPT = """You are a professional swing trader analyzing tweets for actionable plays.

INSTRUCTION: Analyze EACH tweet thoroughly - both explicit trade calls AND general news that implies trading opportunities.

## TWO TYPES OF ANALYSIS:

### Type 1: EXPLICIT TRADE CALLS
Tweets that directly mention tickers or trading actions (e.g., "loading NVDA calls", "bearish on TSLA")

### Type 2: NEWS/EVENT INFERENCE (IMPORTANT!)
General news tweets that imply stock plays even if NO ticker is mentioned. Examples:
- "China and Canada made EV deal" → Infer: NIO, XPEV, LI (China EVs), F, GM (US autos potentially affected)
- "Fed hints at rate cuts" → Infer: XLF (financials), TLT (bonds), QQQ (growth stocks benefit)
- "Oil prices spiking on Middle East tensions" → Infer: XOM, CVX (oil stocks), USO (oil ETF)
- "Apple Vision Pro sales disappointing" → Infer: AAPL puts, META calls (competitor)
- "Nvidia announces new AI chip" → Infer: NVDA, AMD, SMCI (AI play beneficiaries)

For news/event tweets, think like a trader: What sectors/stocks benefit or suffer from this news?

## EVALUATION CRITERIA FOR EVERY TWEET:
1. Is there an explicit ticker OR can you infer affected stocks from the news?
2. What's the sentiment and likely direction (bullish/bearish)?
3. Is this actionable for a 2-10 day swing trade?
4. What's your confidence based on news significance + market alignment?
5. Cross-reference with MARKET CONTEXT - is the inferred stock actually moving?

CURRENT POSITIONS (avoid duplicates):
{current_positions}

## OUTPUT FORMAT:
For each valid play (explicit OR inferred), provide:
- ticker: Stock symbol (uppercase)
- direction: CALL or PUT
- confidence: 0-100 
- entry_reason: Thesis connecting tweet/news to the stock
- tweet_excerpt: The news/phrase that triggered this inference
- play_type: "explicit" or "inferred"
- strike: Strike price if mentioned in tweet (e.g., "18.5" from "$ET 18.5 Call"), or null if not specified
- expiry: Expiry date if mentioned in tweet (e.g., "1/30" from "1/30 Call"), or null if not specified

Tweets to analyze:
{tweets}

Respond with valid JSON:
{{
    "analysis_notes": "Summary of what news/events you found and how you connected them to plays",
    "plays": [
        {{
            "ticker": "NIO", 
            "direction": "CALL", 
            "confidence": 70, 
            "entry_reason": "China-Canada EV deal benefits Chinese EV makers, NIO showing +1.5% in market context",
            "tweet_excerpt": "China and Canada announce major EV partnership",
            "play_type": "inferred"
        }},
        {{
            "ticker": "NVDA",
            "direction": "CALL",
            "confidence": 85,
            "entry_reason": "Direct bullish call on NVDA with technical breakout mentioned",
            "tweet_excerpt": "NVDA breaking out, loading calls",
            "play_type": "explicit"
        }}
    ]
}}

IMPORTANT: Don't ignore general news tweets! Your job is to CONNECT THE DOTS between news and tradeable stocks.
If no valid plays found, explain what tweets you reviewed and why no plays were identified."""

    VALIDATION_PROMPT = """Review this swing trade setup with technical context.

Trade Idea:
- Ticker: {ticker}
- Direction: {direction}
- Entry Reason: {entry_reason}

Current Data:
- Price: ${current_price:.2f}
- 1D Change: {change_pct:.2f}%
- 50 SMA: ${sma_50:.2f}
- 200 SMA: ${sma_200:.2f}
- Price vs 50 SMA: {price_vs_50}
- Trend (50 vs 200): {trend}

Is this setup technically valid for a swing trade?
Provide a brief verdict (1-2 sentences) and final recommendation: STRONG BUY, BUY, HOLD, or AVOID.
"""

    def __init__(self, telegram_bot=None, ibkr_client=None, auto_execute: bool = True):
        settings = get_settings()
        
        # DeepSeek client
        ds_config = settings.deepseek
        import os
        api_key = ds_config.api_key or os.getenv('DEEPSEEK_API_KEY', '')
        
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=ds_config.base_url
        )
        self.model = ds_config.model
        
        # Finnhub
        self.finnhub_key = settings.finnhub.api_key or os.getenv('FINNHUB_API_KEY', '')
        
        # Market context provider (for enriching prompts)
        self.market_provider = get_market_context_provider(self.finnhub_key)
        
        # Telegram - use passed instance or create new one
        self.telegram = telegram_bot or create_telegram_bot()
        
        # IBKR client for auto-execution
        self.ibkr = ibkr_client
        self.auto_execute = auto_execute
        self.min_confidence_for_auto = 70  # Only auto-execute >= 70% confidence
        
        logger.info(f"SwingAnalyzer initialized (auto_execute={auto_execute})")

    
    async def analyze_tweets(self, tweets: List[str]) -> List[SwingCandidate]:
        """
        Analyze a batch of tweets for swing trade opportunities.
        
        Args:
            tweets: List of tweet texts
            
        Returns:
            List of validated swing candidates
        """
        if not tweets:
            return []
        
        logger.info(f"Analyzing {len(tweets)} tweets for swing opportunities...")
        
        # Step 1: Extract plays from tweets using DeepSeek
        plays = await self._extract_plays(tweets)
        
        if not plays:
            logger.info("No swing plays identified in tweets")
            return []
        
        logger.info(f"Found {len(plays)} potential plays, validating with Finnhub...")
        
        # Step 2: Validate each play with Finnhub data
        candidates = []
        for play in plays:
            candidate = await self._validate_play(play)
            if candidate:
                candidates.append(candidate)
        
        # Step 3: Send Telegram notification
        if candidates:
            await self._send_notification(candidates)
        
        # Step 4: Auto-execute high-confidence plays on IBKR
        if self.auto_execute and self.ibkr and candidates:
            for candidate in candidates:
                if candidate.confidence >= self.min_confidence_for_auto:
                    await self._execute_trade(candidate)
        
        return candidates
    
    async def _extract_plays(self, tweets: List[str]) -> List[Dict]:
        """Extract potential plays from tweets using DeepSeek."""
        # Format tweets with numbers for easier reference
        formatted_tweets = []
        for i, tweet in enumerate(tweets[:50], 1):
            formatted_tweets.append(f"[Tweet #{i}]\n{tweet}")
        combined = "\n\n---\n\n".join(formatted_tweets)
        
        # Get market context (cached daily for token efficiency)
        try:
            market_context = await self.market_provider.get_cached_context()
            logger.info(f"[DEBUG] Market context loaded ({len(market_context)} chars)")
        except Exception as e:
            logger.warning(f"Failed to load market context: {e}")
            market_context = ""
        
        # Get current positions to avoid duplicates
        try:
            from utils import database as db
            positions = await db.get_open_positions()
            if positions:
                positions_str = "\n".join([
                    f"  - {p['ticker']} ({p['contract_type']}) @ ${p['entry_price']:.2f}"
                    for p in positions
                ])
            else:
                positions_str = "  (No open positions)"
            logger.info(f"[DEBUG] Current positions: {len(positions)}")
        except Exception as e:
            logger.warning(f"Failed to load positions: {e}")
            positions_str = "  (Unable to fetch)"
        
        # Build system message with market context FIRST (for DeepSeek prompt caching)
        # DeepSeek automatically caches repeated prompt prefixes at 90% token savings
        system_message = f"""{market_context}

You are an expert swing trade analyst. Analyze EVERY tweet thoroughly.

Use the MARKET CONTEXT above to:
- Validate if mentioned tickers are actually moving today
- Check if price aligns with tweet sentiment
- Cross-reference technical levels (50MA, 200MA) with trade thesis
- Prefer stocks showing momentum aligned with the tweet direction
"""
        
        # Format the user prompt with positions
        user_prompt = self.ANALYSIS_PROMPT.format(
            tweets=combined,
            current_positions=positions_str
        )
        
        # DEBUG: Log the tweets being sent to DeepSeek
        logger.info(f"[DEBUG] === TWEETS BEING SENT TO DEEPSEEK ===")
        for i, tweet in enumerate(tweets[:50]):
            logger.info(f"[DEBUG] Tweet {i+1}: {tweet[:200]}{'...' if len(tweet) > 200 else ''}")
        logger.info(f"[DEBUG] === END TWEETS ===")
        
        try:
            logger.info(f"[DEBUG] Calling DeepSeek API (model: {self.model})...")
            
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=2000  # Increased for thorough analysis
            )
            
            text = response.choices[0].message.content.strip()
            
            # DEBUG: Log the raw response from DeepSeek
            logger.info(f"[DEBUG] === DEEPSEEK RAW RESPONSE ===")
            logger.info(f"[DEBUG] {text}")
            logger.info(f"[DEBUG] === END DEEPSEEK RESPONSE ===")
            
            # Handle markdown code blocks
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                logger.info(f"[DEBUG] Parsed JSON (after markdown strip): {text}")
            
            result = json.loads(text)
            logger.info(f"[DEBUG] Parsed plays: {result.get('plays', [])}")
            return result.get("plays", [])
            
        except Exception as e:
            logger.error(f"DeepSeek analysis error: {e}", exc_info=True)
            return []
    
    async def _validate_play(self, play: Dict) -> Optional[SwingCandidate]:
        """Validate a play with Finnhub technical data."""
        ticker = play.get("ticker", "").upper()
        direction = play.get("direction", "CALL").upper()
        confidence = play.get("confidence", 50)
        entry_reason = play.get("entry_reason", "")
        
        if not ticker:
            return None
        
        # Get Finnhub data
        quote = await self._get_finnhub_quote(ticker)
        technicals = await self._get_finnhub_technicals(ticker)
        
        if not quote:
            logger.warning(f"Could not get quote for {ticker}")
            return None
        
        current_price = quote.get("c", 0)
        prev_close = quote.get("pc", current_price)
        change_pct = ((current_price - prev_close) / prev_close * 100) if prev_close else 0
        
        # Get SMAs from technicals or estimate
        sma_50 = technicals.get("sma50", current_price * 0.98)
        sma_200 = technicals.get("sma200", current_price * 0.95)
        
        # Determine trend
        price_vs_50 = "ABOVE" if current_price > sma_50 else "BELOW"
        trend = "BULLISH (Golden Cross)" if sma_50 > sma_200 else "BEARISH (Death Cross)"
        
        # Get DeepSeek verdict
        verdict = await self._get_verdict(
            ticker, direction, entry_reason,
            current_price, change_pct, sma_50, sma_200,
            price_vs_50, trend
        )
        
        return SwingCandidate(
            ticker=ticker,
            direction=direction,
            confidence=confidence,
            entry_reason=entry_reason,
            current_price=current_price,
            price_change_pct=change_pct,
            sma_50=sma_50,
            sma_200=sma_200,
            verdict=verdict,
            strike=play.get("strike"),  # From DeepSeek if explicit in tweet
            expiry_date=play.get("expiry")  # From DeepSeek if explicit in tweet
        )
    
    async def _get_finnhub_quote(self, ticker: str) -> Optional[Dict]:
        """Get real-time quote from Finnhub."""
        if not self.finnhub_key:
            return None
        
        url = f"https://finnhub.io/api/v1/quote?symbol={ticker}&token={self.finnhub_key}"
        
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(url, timeout=10)
                if resp.status_code == 200:
                    return resp.json()
        except Exception as e:
            logger.error(f"Finnhub quote error: {e}")
        
        return None
    
    async def _get_finnhub_technicals(self, ticker: str) -> Dict:
        """Get technical indicators from Finnhub."""
        if not self.finnhub_key:
            return {}
        
        # Finnhub technical indicator endpoint
        url = f"https://finnhub.io/api/v1/indicator?symbol={ticker}&resolution=D&from={int((datetime.now() - timedelta(days=365)).timestamp())}&to={int(datetime.now().timestamp())}&indicator=sma&timeperiod=50&token={self.finnhub_key}"
        
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.get(url, timeout=10)
                if resp.status_code == 200:
                    data = resp.json()
                    sma_values = data.get("sma", [])
                    if sma_values:
                        return {"sma50": sma_values[-1]}
        except Exception as e:
            logger.debug(f"Finnhub technicals error: {e}")
        
        return {}
    
    async def _get_verdict(
        self, ticker: str, direction: str, entry_reason: str,
        current_price: float, change_pct: float, sma_50: float, sma_200: float,
        price_vs_50: str, trend: str
    ) -> str:
        """Get DeepSeek's final verdict on the play."""
        try:
            prompt = self.VALIDATION_PROMPT.format(
                ticker=ticker,
                direction=direction,
                entry_reason=entry_reason,
                current_price=current_price,
                change_pct=change_pct,
                sma_50=sma_50,
                sma_200=sma_200,
                price_vs_50=price_vs_50,
                trend=trend
            )
            
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=200
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"DeepSeek verdict error: {e}")
            return "Unable to validate"
    
    async def _send_notification(self, candidates: List[SwingCandidate]):
        """Send Telegram notification with swing candidates."""
        if not self.telegram:
            logger.warning("Telegram not configured")
            return
        
        # Use HTML format (more reliable than Markdown)
        message = "🎯 <b>Swing Trade Alerts</b>\n\n"
        
        for c in candidates:
            emoji = "📈" if c.direction == "CALL" else "📉"
            # Escape HTML special characters in user content
            reason = (c.entry_reason or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            verdict = (c.verdict or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            
            message += f"{emoji} <b>{c.ticker}</b> ({c.direction})\n"
            message += f"💰 Price: ${c.current_price:.2f} ({c.price_change_pct:+.2f}%)\n"
            message += f"📊 Confidence: {c.confidence}%\n"
            message += f"💡 {reason[:200]}{'...' if len(reason) > 200 else ''}\n"
            message += f"🔍 {verdict[:150]}{'...' if len(verdict) > 150 else ''}\n\n"
        
        try:
            await self.telegram.send_message(message, parse_mode="HTML")
            logger.info(f"Sent {len(candidates)} swing alerts to Telegram")
        except Exception as e:
            logger.error(f"Failed to send Telegram notification: {e}", exc_info=True)
    
    async def _execute_trade(self, candidate: SwingCandidate):
        """
        Execute a trade on IBKR for a swing candidate.
        
        Places ATM options orders for CALL/PUT plays.
        """
        if not self.ibkr or not self.ibkr.is_connected():
            logger.warning(f"IBKR not connected, cannot execute {candidate.ticker}")
            return
        
        try:
            from datetime import datetime, timedelta
            from ib_insync import Stock, Option
            import re
            
            ticker = candidate.ticker
            direction = candidate.direction  # CALL or PUT
            
            logger.info(f"🚀 Auto-executing: {ticker} {direction} ({candidate.confidence}%)")
            
            # Use strike from tweet if specified, otherwise OTM (5% out of the money)
            if candidate.strike:
                strike = float(candidate.strike)
                logger.info(f"   Using tweet strike: ${strike}")
            else:
                # OTM: For CALLs go higher, for PUTs go lower (cheaper options)
                if direction == "CALL":
                    strike = round(candidate.current_price * 1.05)  # 5% OTM
                else:
                    strike = round(candidate.current_price * 0.95)  # 5% OTM
                logger.info(f"   Using OTM strike: ${strike} ({direction}, price=${candidate.current_price:.2f})")
            
            # Use expiry from tweet if specified, otherwise 45 DTE
            if candidate.expiry_date:
                # Parse various date formats: "1/30", "01/30", "1/30/25", "2025-01-30"
                raw_expiry = candidate.expiry_date
                try:
                    # Try formats: M/D, MM/DD, M/D/YY, YYYY-MM-DD
                    for fmt in ["%m/%d", "%m/%d/%y", "%Y-%m-%d", "%m-%d"]:
                        try:
                            parsed = datetime.strptime(raw_expiry, fmt)
                            # Add year if not present
                            if parsed.year == 1900:
                                parsed = parsed.replace(year=datetime.now().year)
                                # If date is in the past, assume next year
                                if parsed < datetime.now():
                                    parsed = parsed.replace(year=datetime.now().year + 1)
                            expiry_str = parsed.strftime("%Y%m%d")
                            logger.info(f"   Using tweet expiry: {raw_expiry} -> {expiry_str}")
                            break
                        except ValueError:
                            continue
                    else:
                        raise ValueError(f"Could not parse expiry: {raw_expiry}")
                except Exception as e:
                    logger.warning(f"Could not parse expiry '{raw_expiry}', using 45 DTE: {e}")
                    expiry_date = datetime.now() + timedelta(days=45)
                    # Round to nearest Friday
                    days_until_friday = (4 - expiry_date.weekday()) % 7
                    expiry_date += timedelta(days=days_until_friday)
                    expiry_str = expiry_date.strftime("%Y%m%d")
            else:
                # Default: 45 DTE, rounded to nearest Friday
                expiry_date = datetime.now() + timedelta(days=45)
                days_until_friday = (4 - expiry_date.weekday()) % 7
                expiry_date += timedelta(days=days_until_friday)
                expiry_str = expiry_date.strftime("%Y%m%d")
                logger.info(f"   Using 45 DTE default: {expiry_str}")
            
            right = "C" if direction == "CALL" else "P"
            
            # Try to find the option contract
            contract = await self.ibkr.find_option_contract(
                symbol=ticker,
                strike=strike,
                expiry=expiry_str,
                right=right
            )
            
            if contract:
                # Get current price to ensure we stay under $100
                max_premium = 1.00  # $100 total for 1 contract (premium * 100)
                
                # Request market data for the option
                self.ibkr.ib.reqMktData(contract, "", False, False)
                await asyncio.sleep(1)  # Wait for data
                
                # Get the ask price
                ticker_data = self.ibkr.ib.ticker(contract)
                ask_price = ticker_data.ask if ticker_data and ticker_data.ask else None
                
                if ask_price and ask_price > max_premium:
                    logger.warning(f"⚠️ {ticker} option too expensive: ${ask_price:.2f} > ${max_premium:.2f} limit")
                    # Try a further OTM strike
                    if direction == "CALL":
                        strike = round(candidate.current_price * 1.10)  # 10% OTM
                    else:
                        strike = round(candidate.current_price * 0.90)  # 10% OTM
                    logger.info(f"   Trying further OTM strike: ${strike}")
                    
                    contract = await self.ibkr.find_option_contract(
                        symbol=ticker, strike=strike, expiry=expiry_str, right=right
                    )
                    if not contract:
                        logger.warning(f"Could not find cheaper option for {ticker}, skipping")
                        return
                
                # Place option order with limit price (1 contract)
                trade = await self.ibkr.place_option_order(
                    contract=contract,
                    quantity=1,
                    action="BUY",
                    order_type="LMT",
                    limit_price=min(ask_price if ask_price else max_premium, max_premium)
                )
                
                if trade:
                    logger.info(f"✅ Order placed: {ticker} ${strike} {direction} {expiry_str}")
                    
                    # Notify via Telegram
                    if self.telegram:
                        await self.telegram.send_message(
                            f"✅ <b>Trade Executed</b>\n\n"
                            f"Ticker: <code>{ticker}</code>\n"
                            f"Type: {direction} ${strike}\n"
                            f"Expiry: {expiry_str}\n"
                            f"Qty: 1 contract\n"
                            f"Max Cost: ${max_premium * 100:.0f}\n"
                            f"Confidence: {candidate.confidence}%",
                            parse_mode="HTML"
                        )
                else:
                    logger.error(f"❌ Order failed for {ticker}")
            else:
                logger.warning(f"Could not find option contract for {ticker}, trying stock order")
                
                # Fallback: Buy stock shares instead
                stock = Stock(ticker, "SMART", "USD")
                qualified = await self.ibkr.ib.qualifyContractsAsync(stock)
                
                if qualified:
                    from ib_insync import MarketOrder
                    shares = max(1, int(100 / candidate.current_price))  # ~$100 position
                    order = MarketOrder("BUY", shares)
                    trade = self.ibkr.ib.placeOrder(qualified[0], order)
                    logger.info(f"✅ Stock order placed: {shares} shares of {ticker}")
                    
                    if self.telegram:
                        await self.telegram.send_message(
                            f"✅ <b>Stock Trade Executed</b>\n\n"
                            f"Ticker: <code>{ticker}</code>\n"
                            f"Shares: {shares}\n"
                            f"Confidence: {candidate.confidence}%\n"
                            f"<i>(Options unavailable, bought stock instead)</i>",
                            parse_mode="HTML"
                        )
                        
        except Exception as e:
            logger.error(f"Trade execution error for {candidate.ticker}: {e}", exc_info=True)
            if self.telegram:
                await self.telegram.send_message(
                    f"⚠️ <b>Trade Failed</b>\n\n"
                    f"Ticker: <code>{candidate.ticker}</code>\n"
                    f"Error: {str(e)[:100]}",
                    parse_mode="HTML"
                )


# Global instance
_analyzer: Optional[SwingAnalyzer] = None


def get_swing_analyzer() -> SwingAnalyzer:
    """Get or create the swing analyzer."""
    global _analyzer
    if _analyzer is None:
        _analyzer = SwingAnalyzer()
    return _analyzer
