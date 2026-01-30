"""
Main orchestration loop for the trading agent.
"""
import asyncio
import signal
import sys
import uvicorn
import logging
from datetime import datetime
from threading import Thread

from config import get_settings, load_settings
from models import SignalType, Tweet, TradingSignal, ConfidenceLevel
from scraper import TwitterScraper
from analyzer import GeminiAnalyzer
from trader import IBKRClient, RiskManager
from trader.validator import get_validator
from trader.monitor import PositionMonitor
from utils.logger import setup_logging, get_logger
from utils import database as db
from utils.notifications import (
    send_notification, 
    notify_signal, 
    notify_trade, 
    notify_error
)
from utils.telegram_bot import create_telegram_bot
from dashboard.app import app as dashboard_app, set_agent_ref
from market_data.price_monitor import create_price_monitor

logger = None


def create_analyzer(settings):
    """Create the appropriate analyzer based on ai_provider setting."""
    provider = settings.ai_provider
    
    if provider == "deepseek":
        from analyzer.deepseek import DeepSeekClient
        
        # Create a simple adapter that matches GeminiAnalyzer interface
        class DeepSeekAnalyzerAdapter:
            def __init__(self):
                self.client = DeepSeekClient()
            
            async def analyze_tweet(self, tweet: Tweet) -> TradingSignal:
                # DeepSeek is for price analysis, not tweet analysis
                # Return ignore signal for tweets
                return TradingSignal(
                    signal_type=SignalType.IGNORE,
                    confidence=ConfidenceLevel.LOW,
                    reasoning="DeepSeek is configured for price-based trading, not tweet analysis",
                    raw_tweet=tweet.text,
                    tweet_id=tweet.tweet_id
                )
        
        logger.info("Using DeepSeek AI provider")
        return DeepSeekAnalyzerAdapter()
    else:
        logger.info("Using Gemini AI provider")
        return GeminiAnalyzer()


class TradingAgent:
    """Main trading agent orchestrating all components."""
    
    def __init__(self):
        self.settings = get_settings()
        self.scraper = TwitterScraper()
        self.analyzer = create_analyzer(self.settings)
        self.ibkr = IBKRClient()
        self.risk_manager = RiskManager()
        self.validator = get_validator()
        
        # Optional components
        self.telegram = create_telegram_bot()
        self.monitor = PositionMonitor(self.ibkr, self.telegram)
        
        # Swing analyzer for automatic tweet analysis with auto-execution
        from analyzer.swing_analyzer import SwingAnalyzer
        try:
            self.swing_analyzer = SwingAnalyzer(
                telegram_bot=self.telegram,
                ibkr_client=self.ibkr,
                auto_execute=True  # Auto-execute high-confidence plays
            )
            logger.info("Swing analyzer enabled with auto-execution")
        except Exception as e:
            logger.warning(f"Swing analyzer not available: {e}")
            self.swing_analyzer = None
        
        # AI Stock Trader for autonomous S&P 100 trading
        from analyzer.stock_trader import AIStockTrader
        from analyzer.position_monitor import AIPositionMonitor
        
        if self.settings.ai_stock_trader.enabled:
            try:
                self.ai_stock_trader = AIStockTrader(
                    ibkr_client=self.ibkr,
                    telegram_bot=self.telegram,
                    total_budget=self.settings.ai_stock_trader.total_budget,
                    max_per_trade=self.settings.ai_stock_trader.max_per_trade,
                    min_confidence=self.settings.ai_stock_trader.min_confidence
                )
                self._last_ai_analysis = None
                self._ai_analysis_interval = self.settings.ai_stock_trader.analysis_interval
                
                # Position monitor for P&L and exits
                self.ai_position_monitor = AIPositionMonitor(
                    ibkr_client=self.ibkr,
                    telegram_bot=self.telegram,
                    stop_loss_pct=self.settings.ai_stock_trader.stop_loss_pct,
                    take_profit_pct=self.settings.ai_stock_trader.take_profit_pct
                )
                self._last_position_check = None
                self._position_check_interval = 300  # Check every 5 minutes
                
                logger.info(f"AI Stock Trader enabled (budget=${self.settings.ai_stock_trader.total_budget})")
            except Exception as e:
                logger.warning(f"AI Stock Trader not available: {e}")
                self.ai_stock_trader = None
                self.ai_position_monitor = None
        else:
            self.ai_stock_trader = None
            self.ai_position_monitor = None
        
        # Finnhub price monitoring
        finnhub_key = self.settings.finnhub.api_key if self.settings.finnhub else None
        if not finnhub_key:
            import os
            finnhub_key = os.getenv('FINNHUB_API_KEY')
        
        if finnhub_key:
            self.price_monitor = create_price_monitor(finnhub_key)
            self.price_monitor.on_signal = self._handle_price_signal
        else:
            self.price_monitor = None
        
        self._running = False
        self._shutdown_event = asyncio.Event()
        self.last_update_iso = None
    
    async def start(self):
        """Start the trading agent."""
        logger.info("=" * 50)
        logger.info("Starting IBKR Trading Agent v2.0")
        logger.info("=" * 50)
        
        # Initialize database
        await db.init_database()
        logger.info("Database initialized")
        
        # Start Telegram bot if enabled
        if self.telegram:
            await self.telegram.start()
            logger.info("Telegram bot started")
        
        # Start browser/scraper
        await self.scraper.start()
        
        # Connect to IBKR
        if not await self.ibkr.connect():
            logger.error("Failed to connect to IBKR. Is TWS/Gateway running?")
            await send_notification(
                "⚠️ IBKR Connection Failed",
                "Could not connect to TWS/Gateway. Please ensure it's running."
            )
        else:
            # Start position monitor if connected
            await self.monitor.start()
        
        # Start Finnhub price monitor
        if self.price_monitor:
            await self.price_monitor.start()
            logger.info("Finnhub price monitor started")
        
        await send_notification(
            "🚀 Trading Agent Started",
            f"Monitoring @{self.settings.scraper.target_account}\n"
            f"Poll interval: {self.settings.scraper.poll_interval_seconds}s\n"
            f"Auto-execute: {self.settings.trading.auto_execute}\n"
            f"Dashboard: http://localhost:8000"
        )
        
        self._running = True
        logger.info("Trading agent started successfully")
    
    async def stop(self):
        """Stop the trading agent gracefully."""
        logger.info("Stopping trading agent...")
        self._running = False
        self._shutdown_event.set()
        
        if self.price_monitor:
            await self.price_monitor.stop()
        
        await self.monitor.stop()
        await self.scraper.stop()
        await self.ibkr.disconnect()
        
        if self.telegram:
            await self.telegram.stop()
        
        await send_notification("🛑 Trading Agent Stopped", "Agent has been shut down.")
        logger.info("Trading agent stopped")
    
    async def _handle_price_signal(self, signal):
        """Handle trading signal from Finnhub price monitor."""
        logger.info(f"Price signal: {signal.ticker} {signal.signal_type.value}")
        
        # Save signal
        await db.save_signal(signal)
        
        # Notify
        await notify_signal(signal)
        
        # Risk check
        can_trade, reason = await self.risk_manager.can_trade(signal)
        if not can_trade:
            logger.info(f"Price signal blocked: {reason}")
            return
        
        # Request Telegram approval if available
        if self.telegram:
            quantity = self.risk_manager.calculate_position_size(signal)
            result = await self.telegram.request_approval(signal, quantity, timeout=120)
            if result and result.get("approved"):
                quantity = result.get("quantity", quantity)
                if self.ibkr.is_connected():
                    trade = await self.ibkr.execute_signal(signal, quantity)
                    if trade:
                        await db.save_trade(trade)
                        await notify_trade(trade)
                        logger.info(f"Price trade executed: {trade.ticker}")    
    async def run(self):
        """Main event loop."""
        # Start dashboard in background task
        dashboard_task = asyncio.create_task(self._run_dashboard())
        
        await self.start()
        
        poll_interval = self.settings.scraper.poll_interval_seconds
        
        try:
            while self._running:
                self.last_update_iso = datetime.now().isoformat()
                try:
                    await self._process_cycle()
                    
                    # AI Stock Trader periodic analysis
                    if self.ai_stock_trader:
                        await self._run_ai_stock_analysis()
                    
                    # AI Position monitoring (P&L, fills, exits)
                    if self.ai_position_monitor:
                        await self._run_position_check()
                        
                except Exception as e:
                    logger.error(f"Error in main loop: {e}", exc_info=True)
                    await notify_error(str(e))
                    await asyncio.sleep(60)
                    continue
                
                # Wait for next cycle or shutdown
                try:
                    await asyncio.wait_for(
                        self._shutdown_event.wait(),
                        timeout=poll_interval
                    )
                    break
                except asyncio.TimeoutError:
                    pass
                    
        finally:
            await self.stop()
            dashboard_task.cancel()
    
    async def _run_ai_stock_analysis(self):
        """Run AI stock analysis if interval has elapsed."""
        from datetime import datetime
        
        now = datetime.now()
        
        # Check if enough time has passed since last analysis
        if self._last_ai_analysis:
            elapsed = (now - self._last_ai_analysis).total_seconds()
            if elapsed < self._ai_analysis_interval:
                return  # Not time yet
        
        logger.info("⏰ Running scheduled AI stock analysis...")
        
        try:
            decisions = await self.ai_stock_trader.analyze_and_trade()
            self._last_ai_analysis = now
            
            if decisions:
                logger.info(f"📊 AI analysis complete: {len(decisions)} decisions")
        except Exception as e:
            logger.error(f"Error in AI stock analysis: {e}", exc_info=True)
    
    async def _run_position_check(self):
        """Check AI stock positions for P&L updates and exit triggers."""
        from datetime import datetime
        
        now = datetime.now()
        
        # Check if enough time has passed since last check
        if self._last_position_check:
            elapsed = (now - self._last_position_check).total_seconds()
            if elapsed < self._position_check_interval:
                return  # Not time yet
        
        try:
            # Check order fills first
            await self.ai_position_monitor.check_order_fills()
            
            # Then check positions for P&L and exit triggers
            statuses = await self.ai_position_monitor.check_and_update_positions()
            self._last_position_check = now
            
            if statuses:
                exits = [s for s in statuses if s.action_taken]
                if exits:
                    logger.info(f"📊 Position check: {len(exits)} exits triggered")
                    
        except Exception as e:
            logger.error(f"Error in position check: {e}", exc_info=True)
    
    async def _run_dashboard(self):
        """Run the dashboard server."""
        # Inject agent reference into dashboard
        set_agent_ref(self)
        
        config = uvicorn.Config(
            dashboard_app, 
            host="0.0.0.0", 
            port=8000, 
            log_level="warning"
        )
        server = uvicorn.Server(config)
        logger.info("Starting dashboard at http://localhost:8000")
        try:
            await server.serve()
        except asyncio.CancelledError:
            logger.info("Dashboard stopped")
    
    async def _process_cycle(self):
        """Process one cycle of tweet checking and trading."""
        logger.debug("Starting processing cycle...")
        
        # Step 1: Get new tweets
        tweets = await self.scraper.get_new_tweets()
        
        if not tweets:
            return
        
        logger.info(f"Processing {len(tweets)} new tweets")
        
        # Step 1.5: Run swing analysis on all tweets (automatic, 24/7)
        if self.swing_analyzer:
            try:
                tweet_texts = [t.text for t in tweets]
                # Run in background to not block the main loop
                asyncio.create_task(self.swing_analyzer.analyze_tweets(tweet_texts))
            except Exception as e:
                logger.error(f"Swing analysis error: {e}")
        
        for tweet in tweets:
            try:
                # Save tweet
                await db.save_tweet(tweet)
                
                # Step 2: Analyze with Gemini
                signal = await self.analyzer.analyze_tweet(tweet)
                
                # Process potential exit signals through monitor
                if self.monitor:
                    await self.monitor.process_exit_signal(signal)
                
                # Save signal
                signal_id = await db.save_signal(signal)
                
                # Step 3: Check if actionable
                if not signal.is_actionable:
                    continue
                
                # Step 4: Validate signal (Market hours, expiry, etc)
                is_valid, msg = self.validator.validate_signal(signal)
                if not is_valid:
                    logger.info(f"Signal validation failed: {msg}")
                    continue
                
                # Step 5: Risk check
                can_trade, reason = await self.risk_manager.can_trade(signal)
                if not can_trade:
                    logger.info(f"Trade blocked by risk manager: {reason}")
                    continue
                
                # Notify about signal
                await notify_signal(signal)
                
                # Check liquidity if we got this far
                if self.ibkr.is_connected() and signal.is_option:
                    # Construct contract first (mock for now as logic is inside execute)
                    # Ideally execute_signal handles this check
                    pass

                quantity = self.risk_manager.calculate_position_size(signal)
                
                # Step 6: Approval flow
                approved = False
                
                # Auto-execute check
                if self.settings.trading.auto_execute:
                    approved = True
                
                # Telegram interactive approval
                elif self.telegram and self.risk_manager.should_require_approval(signal):
                    logger.info(f"Requesting Telegram approval for {signal.ticker}")
                    result = await self.telegram.request_approval(signal, quantity)
                    if result and result.get("approved"):
                        approved = True
                        quantity = result.get("quantity", quantity)
                        logger.info(f"Trade approved via Telegram: {quantity}x {signal.ticker}")
                
                else:
                    # Fallback to pure notification manual approval
                    logger.info(f"Manual execution required for {signal.ticker}")
                    await send_notification(
                        f"🔔 Approval Required: {signal.ticker}",
                        f"Details: {signal.option_details or signal.signal_type}\n"
                        "Check TWS to execute manually."
                    )
                    continue

                # Step 7: Execute trade
                if approved:
                    if self.ibkr.is_connected():
                        trade = await self.ibkr.execute_signal(signal, quantity)
                        
                        if trade:
                            await db.save_trade(trade)
                            await notify_trade(trade)
                            if self.telegram:
                                await self.telegram.notify_trade_executed(
                                    trade.ticker, trade.quantity, trade.entry_price
                                )
                            logger.info(f"Trade executed: {trade.ticker}")
                        else:
                            logger.error(f"Failed to execute trade for {signal.ticker}")
                    else:
                        logger.warning("IBKR not connected - skipping execution")
                    
            except Exception as e:
                logger.error(f"Error processing tweet {tweet.tweet_id}: {e}", exc_info=True)
                continue


def setup_signal_handlers(agent: TradingAgent):
    """Set up signal handlers for graceful shutdown."""
    def handle_signal(signum, frame):
        logger.info(f"Received signal {signum}, shutting down...")
        # Set the shutdown event - this is thread-safe
        agent._shutdown_event.set()
        agent._running = False
    
    try:
        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)
    except ValueError:
        pass  # Signal handlers only work in main thread


async def main():
    """Main entry point."""
    global logger
    
    load_settings()
    setup_logging()
    logger = get_logger("main")
    
    agent = TradingAgent()
    setup_signal_handlers(agent)
    
    await agent.run()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
