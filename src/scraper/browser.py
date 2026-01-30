"""
Playwright browser management with anti-detection measures.
"""
import asyncio
import random
from pathlib import Path
from typing import Optional, List, Dict, Any

from playwright.async_api import async_playwright, Browser, BrowserContext, Page

from config import get_settings
from utils.logger import get_logger
from .cookies import load_cookies

logger = get_logger("browser")


async def human_delay(min_seconds: float = 0.5, max_seconds: float = 2.0):
    """Add a random human-like delay."""
    delay = random.uniform(min_seconds, max_seconds)
    await asyncio.sleep(delay)


async def human_type(page: Page, selector: str, text: str, delay_per_char: float = 0.05):
    """Type text with human-like delays between characters."""
    element = await page.query_selector(selector)
    if element:
        for char in text:
            await element.type(char, delay=random.uniform(delay_per_char * 0.5, delay_per_char * 1.5))
            if random.random() < 0.1:  # 10% chance of small pause
                await asyncio.sleep(random.uniform(0.1, 0.3))


class BrowserManager:
    """Manages Playwright browser lifecycle with stealth settings."""
    
    def __init__(self):
        self._playwright = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None
    
    async def start(self) -> Page:
        """Start the browser and return the main page."""
        if self._page:
            return self._page
        
        settings = get_settings()
        
        logger.info("Starting browser...")
        self._playwright = await async_playwright().start()
        
        # Use Chromium with stealth settings
        self._browser = await self._playwright.chromium.launch(
            headless=True,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-features=IsolateOrigins,site-per-process",
                "--no-sandbox",
                "--disable-setuid-sandbox",
            ]
        )
        
        # Create context with realistic settings
        self._context = await self._browser.new_context(
            viewport={"width": 1920, "height": 1080},
            user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            locale="en-US",
            timezone_id="America/Los_Angeles",
        )
        
        # Add stealth scripts
        await self._add_stealth_scripts()
        
        # Load cookies for authentication
        await self._load_cookies(settings.scraper.cookies_file)
        
        # Create main page
        self._page = await self._context.new_page()
        
        # Add additional stealth to page
        await self._page.add_init_script("""
            // Remove webdriver property
            Object.defineProperty(navigator, 'webdriver', {
                get: () => undefined
            });
            
            // Override plugins
            Object.defineProperty(navigator, 'plugins', {
                get: () => [1, 2, 3, 4, 5]
            });
            
            // Override languages
            Object.defineProperty(navigator, 'languages', {
                get: () => ['en-US', 'en']
            });
        """)
        
        logger.info("Browser started successfully")
        return self._page
    
    async def _add_stealth_scripts(self):
        """Add scripts to avoid detection."""
        if not self._context:
            return
        
        # Hide automation indicators
        await self._context.add_init_script("""
            // Pass webdriver check
            Object.defineProperty(navigator, 'webdriver', {
                get: () => false,
            });
            
            // Pass Chrome check
            window.chrome = {
                runtime: {},
            };
            
            // Pass permissions check
            const originalQuery = window.navigator.permissions.query;
            window.navigator.permissions.query = (parameters) => (
                parameters.name === 'notifications' ?
                    Promise.resolve({ state: Notification.permission }) :
                    originalQuery(parameters)
            );
        """)
    
    async def _load_cookies(self, cookies_file: str):
        """Load cookies into browser context."""
        if not self._context:
            return
        
        try:
            cookies = load_cookies(cookies_file)
            await self._context.add_cookies(cookies)
            logger.info(f"Loaded {len(cookies)} cookies into browser")
        except FileNotFoundError:
            logger.warning(
                f"Cookies file not found: {cookies_file}. "
                "You may need to log in manually."
            )
        except Exception as e:
            logger.error(f"Failed to load cookies: {e}")
    
    async def stop(self):
        """Stop the browser."""
        if self._page:
            await self._page.close()
            self._page = None
        
        if self._context:
            await self._context.close()
            self._context = None
        
        if self._browser:
            await self._browser.close()
            self._browser = None
        
        if self._playwright:
            await self._playwright.stop()
            self._playwright = None
        
        logger.info("Browser stopped")
    
    async def refresh_cookies(self):
        """Refresh cookies from the current session."""
        if not self._context:
            return
        
        cookies = await self._context.cookies()
        logger.info(f"Refreshed {len(cookies)} cookies from session")
        return cookies
    
    @property
    def page(self) -> Optional[Page]:
        """Get the current page."""
        return self._page
    
    async def new_page(self) -> Page:
        """Create a new page in the same context."""
        if not self._context:
            raise RuntimeError("Browser not started")
        return await self._context.new_page()


# Global browser manager instance
_browser_manager: Optional[BrowserManager] = None


async def get_browser() -> BrowserManager:
    """Get the global browser manager instance."""
    global _browser_manager
    if _browser_manager is None:
        _browser_manager = BrowserManager()
    return _browser_manager
