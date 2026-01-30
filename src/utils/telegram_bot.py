"""
Telegram bot for interactive trade approvals.

Sends trade signals to Telegram and allows users to:
- Approve/reject trades
- Modify quantity
- View positions
"""
import asyncio
from typing import Optional, Dict, Callable, Any
from datetime import datetime

from config import get_settings
from models import TradingSignal
from utils.logger import get_logger

logger = get_logger("telegram")

# Check if telegram library is available
try:
    from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
    from telegram.ext import (
        Application, 
        CommandHandler, 
        CallbackQueryHandler,
        ContextTypes
    )
    TELEGRAM_AVAILABLE = True
except ImportError:
    TELEGRAM_AVAILABLE = False
    logger.warning("python-telegram-bot not installed. Telegram features disabled.")


class TelegramTradeBot:
    """Telegram bot for trade approval workflow."""
    
    def __init__(self, token: str, chat_id: str):
        if not TELEGRAM_AVAILABLE:
            raise RuntimeError(
                "python-telegram-bot not installed. "
                "Install with: pip install python-telegram-bot"
            )
        
        self.token = token
        self.chat_id = chat_id
        self.app: Optional[Application] = None
        self.pending_approvals: Dict[str, asyncio.Future] = {}
        self._running = False
        
        # Callbacks for trade execution
        self.on_approve: Optional[Callable] = None
        self.on_reject: Optional[Callable] = None
    
    async def start(self):
        """Start the Telegram bot."""
        self.app = Application.builder().token(self.token).build()
        
        # Add handlers
        self.app.add_handler(CommandHandler("start", self._cmd_start))
        self.app.add_handler(CommandHandler("status", self._cmd_status))
        self.app.add_handler(CommandHandler("positions", self._cmd_positions))
        self.app.add_handler(CallbackQueryHandler(self._handle_callback))
        
        # Start polling in background
        await self.app.initialize()
        await self.app.start()
        await self.app.updater.start_polling()
        
        self._running = True
        logger.info("Telegram bot started")
        
        # Send startup message
        await self.send_message("🤖 Trading bot connected and ready!")
    
    async def stop(self):
        """Stop the Telegram bot."""
        if self.app and self._running:
            await self.app.updater.stop()
            await self.app.stop()
            await self.app.shutdown()
            self._running = False
            logger.info("Telegram bot stopped")
    
    async def send_message(
        self, 
        text: str, 
        reply_markup: Any = None,
        parse_mode: str = "Markdown"
    ):
        """Send a message to the configured chat."""
        if not self.app:
            return
        
        await self.app.bot.send_message(
            chat_id=self.chat_id,
            text=text,
            parse_mode=parse_mode,
            reply_markup=reply_markup
        )
    
    async def request_approval(
        self, 
        signal: TradingSignal,
        quantity: int = 1,
        timeout: int = 300
    ) -> Optional[Dict[str, Any]]:
        """
        Request trade approval via Telegram.
        
        Returns:
            Dict with approval details if approved, None if rejected/timeout
        """
        signal_id = signal.tweet_id
        
        # Create approval buttons
        keyboard = [
            [
                InlineKeyboardButton("✅ Approve", callback_data=f"approve:{signal_id}:{quantity}"),
                InlineKeyboardButton("❌ Reject", callback_data=f"reject:{signal_id}")
            ],
            [
                InlineKeyboardButton(f"📈 2x ({quantity * 2})", callback_data=f"approve:{signal_id}:{quantity * 2}"),
                InlineKeyboardButton(f"📉 0.5x ({max(1, quantity // 2)})", callback_data=f"approve:{signal_id}:{max(1, quantity // 2)}")
            ]
        ]
        
        # Format signal details
        details = f"*${signal.strike_price} {signal.option_type}*" if signal.is_option else ""
        expiry = f"\nExpiry: `{signal.expiry_date}`" if signal.expiry_date else ""
        entry = f"\nEntry: `${signal.entry_price}`" if signal.entry_price else ""
        
        message = f"""
🚨 *New Trade Signal*

*Ticker:* `{signal.ticker}`
*Type:* {signal.signal_type.value}
{details}{expiry}{entry}
*Confidence:* {signal.confidence.value}
*Quantity:* {quantity} contract(s)

_Reply within {timeout // 60} minutes or auto-reject._
"""
        
        await self.send_message(message, reply_markup=InlineKeyboardMarkup(keyboard))
        
        # Wait for response
        loop = asyncio.get_event_loop()
        future = loop.create_future()
        self.pending_approvals[signal_id] = future
        
        try:
            result = await asyncio.wait_for(future, timeout=timeout)
            return result
        except asyncio.TimeoutError:
            logger.info(f"Approval timeout for {signal_id}")
            await self.send_message(f"⏰ Approval timeout for {signal.ticker}. Trade rejected.")
            return None
        finally:
            self.pending_approvals.pop(signal_id, None)
    
    async def _handle_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle button callbacks."""
        query = update.callback_query
        await query.answer()
        
        data = query.data.split(":")
        action = data[0]
        signal_id = data[1]
        
        if signal_id not in self.pending_approvals:
            await query.edit_message_text("⚠️ This trade is no longer pending.")
            return
        
        future = self.pending_approvals[signal_id]
        
        if action == "approve":
            quantity = int(data[2]) if len(data) > 2 else 1
            await query.edit_message_text(
                f"✅ *Approved* - Executing {quantity} contract(s)...",
                parse_mode="Markdown"
            )
            future.set_result({"approved": True, "quantity": quantity})
            
        elif action == "reject":
            await query.edit_message_text("❌ *Rejected* - Trade cancelled.", parse_mode="Markdown")
            future.set_result(None)
    
    async def _cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /start command."""
        await update.message.reply_text(
            "🤖 *IBKR Trading Bot*\n\n"
            "Commands:\n"
            "/status - Bot status\n"
            "/positions - View open positions\n\n"
            "Trade signals will appear here for approval.",
            parse_mode="Markdown"
        )
    
    async def _cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /status command."""
        pending = len(self.pending_approvals)
        await update.message.reply_text(
            f"🟢 Bot is running\n"
            f"Pending approvals: {pending}",
            parse_mode="Markdown"
        )
    
    async def _cmd_positions(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /positions command."""
        # This would need to be connected to IBKR
        await update.message.reply_text(
            "📊 *Positions*\n\n"
            "_Connect to IBKR to view positions._",
            parse_mode="Markdown"
        )
    
    async def notify_trade_executed(self, ticker: str, quantity: int, price: float):
        """Notify about executed trade."""
        await self.send_message(
            f"✅ *Trade Executed*\n\n"
            f"Ticker: `{ticker}`\n"
            f"Quantity: {quantity}\n"
            f"Price: ${price:.2f}"
        )
    
    async def notify_error(self, error: str):
        """Notify about an error."""
        await self.send_message(f"⚠️ *Error*\n\n{error}")


# Factory function
def create_telegram_bot() -> Optional[TelegramTradeBot]:
    """Create Telegram bot from settings if configured."""
    settings = get_settings()
    
    if not settings.notifications.telegram_token:
        return None
    
    if not settings.notifications.telegram_chat_id:
        return None
    
    return TelegramTradeBot(
        token=settings.notifications.telegram_token,
        chat_id=settings.notifications.telegram_chat_id
    )


async def test_telegram():
    """Test Telegram bot."""
    import os
    
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    
    if not token or not chat_id:
        print("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID environment variables")
        return
    
    bot = TelegramTradeBot(token, chat_id)
    
    try:
        await bot.start()
        await bot.send_message("🧪 Test message from trading bot!")
        
        # Keep running
        print("Bot is running. Press Ctrl+C to stop.")
        while True:
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        await bot.stop()


if __name__ == "__main__":
    asyncio.run(test_telegram())
