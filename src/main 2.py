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
from models import SignalType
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


class TradingAgent:
    """Main trading agent orchestrating all components."""
    
    def __init__(self):
        self.settings = get_settings()
        self.scraper = TwitterScraper()
        self.analyzer = GeminiAnalyzer()
        self.ibkr = IBKRClient()
        self.risk_manager = RiskManager()
        self.validator = get_validator()
        
        # Optional components
        self.telegram = create_telegram_bot()
        self.monitor = PositionMonitor(self.ibkr, self.telegram)
        
        # Finnhub price monitoring
        finnhub_key = getattr(self.settings, 'finnhub', {}).get('api_key') if hasattr(self.settings, 'finnhub') else None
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
        asyncio.create_task(agent.stop())
    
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
