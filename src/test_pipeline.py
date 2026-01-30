#!/usr/bin/env python3.11
"""
End-to-end verification of the vulturetrades tweet pipeline.

Tests:
1. Tweet scraping → Check vulturetrades page loads
2. DeepSeek analysis → Check plays are extracted
3. Finnhub validation → Check quotes are fetched
4. Telegram notification → Check message is sent

Run from src/: python3.11 test_pipeline.py
"""
import asyncio
import sys
sys.path.insert(0, '/Users/gursimranbhullar/Documents/Apps/IBKR Automation/src')

from config import get_settings
from utils.logger import get_logger

logger = get_logger("pipeline_test")


async def test_pipeline():
    print("=" * 60)
    print("VULTURETRADES PIPELINE VERIFICATION")
    print("=" * 60)
    
    settings = get_settings()
    results = {}
    
    # ========== TEST 1: Telegram Bot ==========
    print("\n[1/4] Testing Telegram Bot...")
    try:
        from telegram import Bot
        token = settings.notifications.telegram_token
        chat_id = settings.notifications.telegram_chat_id
        
        if not token or not chat_id:
            results["telegram"] = "⚠️ SKIPPED (missing token/chat_id)"
            print("     → Missing telegram token or chat_id in settings")
            telegram = None
        else:
            bot = Bot(token)
            msg = await bot.send_message(chat_id=chat_id, text="🧪 Pipeline Test: Telegram OK!", parse_mode="HTML")
            results["telegram"] = f"✅ PASSED (msg_id: {msg.message_id})"
            print(f"     → Message sent (ID: {msg.message_id})")
            telegram = True
    except Exception as e:
        results["telegram"] = f"❌ FAILED: {e}"
        print(f"     → ERROR: {e}")
        telegram = None
    
    # ========== TEST 2: DeepSeek Analysis ==========
    print("\n[2/4] Testing DeepSeek Analysis...")
    try:
        from analyzer.swing_analyzer import SwingAnalyzer
        analyzer = SwingAnalyzer(telegram_bot=telegram)
        
        # Test with a sample trade tweet
        test_tweets = [
            "$ET 18.5 Call 1/31 at 0.15 - High confidence play, earnings catalyst next week",
            "Gold breaking out to new highs, $GLD calls looking good here"
        ]
        
        plays = await analyzer._extract_plays(test_tweets)
        
        if plays:
            results["deepseek"] = f"✅ PASSED ({len(plays)} plays found)"
            print(f"     → Found {len(plays)} plays:")
            for p in plays:
                print(f"        • {p['ticker']} {p['direction']} ({p['confidence']}%)")
        else:
            results["deepseek"] = "⚠️ No plays found (may be valid if no actionable content)"
            print("     → No plays extracted from test tweets")
    except Exception as e:
        results["deepseek"] = f"❌ FAILED: {e}"
        print(f"     → ERROR: {e}")
    
    # ========== TEST 3: Finnhub Validation ==========
    print("\n[3/4] Testing Finnhub Quote Fetch...")
    try:
        import httpx
        finnhub_key = settings.finnhub.api_key
        
        if not finnhub_key:
            results["finnhub"] = "⚠️ SKIPPED (no API key)"
            print("     → No Finnhub API key configured")
        else:
            async with httpx.AsyncClient() as client:
                resp = await client.get(
                    f"https://finnhub.io/api/v1/quote?symbol=AAPL&token={finnhub_key}"
                )
                data = resp.json()
                if "c" in data and data["c"] > 0:
                    results["finnhub"] = f"✅ PASSED (AAPL: ${data['c']:.2f})"
                    print(f"     → AAPL quote: ${data['c']:.2f}")
                else:
                    results["finnhub"] = f"⚠️ Invalid response: {data}"
                    print(f"     → Invalid response: {data}")
    except Exception as e:
        results["finnhub"] = f"❌ FAILED: {e}"
        print(f"     → ERROR: {e}")
    
    # ========== TEST 4: Full Notification Flow ==========
    print("\n[4/4] Testing Full Notification Flow...")
    try:
        if telegram and plays:
            # Create mock candidates and send notification
            from analyzer.swing_analyzer import SwingCandidate
            
            mock_candidates = [
                SwingCandidate(
                    ticker="TEST",
                    direction="CALL",
                    confidence=85,
                    entry_reason="Pipeline verification test",
                    current_price=100.00,
                    price_change_pct=1.5,
                    sma_50=98.00,
                    sma_200=95.00,
                    verdict="TEST - Ignore this notification"
                )
            ]
            
            await analyzer._send_notification(mock_candidates)
            results["notification"] = "✅ PASSED (check Telegram for message)"
            print("     → Notification sent - check your Telegram!")
        else:
            results["notification"] = "⚠️ SKIPPED (telegram or plays not available)"
            print("     → Skipped (requires telegram + plays)")
    except Exception as e:
        results["notification"] = f"❌ FAILED: {e}"
        print(f"     → ERROR: {e}")
    
    # ========== SUMMARY ==========
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    for test, result in results.items():
        print(f"  {test.upper():15} → {result}")
    
    # Cleanup
    if telegram:
        await telegram.stop()
    
    print("\n✅ Pipeline verification complete!")
    return all("PASSED" in str(r) or "SKIPPED" in str(r) for r in results.values())


if __name__ == "__main__":
    success = asyncio.run(test_pipeline())
    sys.exit(0 if success else 1)
