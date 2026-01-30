"""
Notification system for alerts.
"""
import asyncio
import subprocess
from typing import Optional

from config import get_settings
from utils.logger import get_logger

logger = get_logger("notifications")


async def send_notification(
    title: str,
    message: str,
    notification_type: str = "info"
) -> bool:
    """
    Send a notification to the configured channel.
    
    Args:
        title: Notification title
        message: Notification body
        notification_type: One of 'info', 'success', 'warning', 'error'
    
    Returns:
        True if notification was sent successfully
    """
    settings = get_settings()
    
    if not settings.notifications.enabled:
        logger.debug(f"Notifications disabled, skipping: {title}")
        return False
    
    try:
        match settings.notifications.type:
            case "desktop":
                return await _send_desktop_notification(title, message)
            case "telegram":
                return await _send_telegram_notification(title, message, settings)
            case "discord":
                return await _send_discord_notification(title, message, settings)
            case _:
                logger.warning(f"Unknown notification type: {settings.notifications.type}")
                return False
    except Exception as e:
        logger.error(f"Failed to send notification: {e}")
        return False


async def _send_desktop_notification(title: str, message: str) -> bool:
    """Send macOS desktop notification."""
    # Sanitize inputs to prevent AppleScript injection
    def sanitize(s: str) -> str:
        # Escape backslashes and double quotes for AppleScript string
        return s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', ' ')
    
    safe_title = sanitize(title)
    safe_message = sanitize(message)
    
    script = f'''
    display notification "{safe_message}" with title "{safe_title}"
    '''
    
    try:
        process = await asyncio.create_subprocess_exec(
            "osascript", "-e", script,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL
        )
        await process.wait()
        logger.debug(f"Desktop notification sent: {title}")
        return True
    except Exception as e:
        logger.error(f"Desktop notification failed: {e}")
        return False


async def _send_telegram_notification(title: str, message: str, settings) -> bool:
    """Send Telegram notification."""
    try:
        import httpx
        
        token = settings.notifications.telegram_token
        chat_id = settings.notifications.telegram_chat_id
        
        if not token or not chat_id:
            logger.warning("Telegram not configured")
            return False
        
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": f"*{title}*\n\n{message}",
            "parse_mode": "Markdown"
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
        
        logger.debug(f"Telegram notification sent: {title}")
        return True
    except ImportError:
        logger.error("httpx not installed for Telegram notifications")
        return False
    except Exception as e:
        logger.error(f"Telegram notification failed: {e}")
        return False


async def _send_discord_notification(title: str, message: str, settings) -> bool:
    """Send Discord webhook notification."""
    try:
        import httpx
        
        webhook_url = settings.notifications.discord_webhook
        
        if not webhook_url:
            logger.warning("Discord webhook not configured")
            return False
        
        payload = {
            "embeds": [{
                "title": title,
                "description": message,
                "color": 0x00ff00  # Green
            }]
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.post(webhook_url, json=payload)
            response.raise_for_status()
        
        logger.debug(f"Discord notification sent: {title}")
        return True
    except ImportError:
        logger.error("httpx not installed for Discord notifications")
        return False
    except Exception as e:
        logger.error(f"Discord notification failed: {e}")
        return False


# Convenience functions
async def notify_signal(signal) -> bool:
    """Notify about a new trading signal."""
    title = f"🚨 New Signal: {signal.ticker}"
    message = (
        f"Type: {signal.signal_type.value}\n"
        f"Confidence: {signal.confidence.value}\n"
    )
    if signal.is_option:
        message += f"Details: ${signal.strike_price} {signal.option_type} {signal.expiry_date}\n"
    if signal.entry_price:
        message += f"Entry: ${signal.entry_price}\n"
    message += f"\nReason: {signal.reasoning}"
    
    return await send_notification(title, message, "info")


async def notify_trade(trade) -> bool:
    """Notify about a trade execution."""
    title = f"✅ Trade Executed: {trade.ticker}"
    message = (
        f"Type: {trade.contract_type}\n"
        f"Quantity: {trade.quantity}\n"
        f"Price: ${trade.entry_price}\n"
        f"Status: {trade.status.value}"
    )
    
    return await send_notification(title, message, "success")


async def notify_error(error: str) -> bool:
    """Notify about an error."""
    return await send_notification("⚠️ Trading Agent Error", error, "error")
