"""
Twitter scraper for extracting tweets from multiple sources.

Supports:
- Home feed (all followed accounts)
- Specific trader accounts (@vulturetrades)
- News/explore tabs
"""
import asyncio
import re
from datetime import datetime
from typing import List, Optional
from itertools import cycle

from playwright.async_api import Page, TimeoutError as PlaywrightTimeout

from config import get_settings
from models import Tweet
from utils.logger import get_logger
from utils import database as db
from .browser import BrowserManager, get_browser

logger = get_logger("twitter")


class TwitterScraper:
    """Scrapes tweets from multiple Twitter/X sources."""
    
    TWITTER_URL = "https://x.com"
    
    # Sources to scrape (rotates through these)
    # Note: home feed disabled - only monitoring vulturetrades for options
    SOURCES = [
        ("vulturetrades", "/vulturetrades"),  # Specific account for options
        ("explore", "/explore"),              # Trending/news
    ]
    
    def __init__(self, target_account: str = None):
        settings = get_settings()
        self.target_account = target_account or settings.scraper.target_account
        
        # Build sources list including any custom accounts from settings
        self._sources = list(self.SOURCES)
        
        # Add accounts from settings if configured
        if hasattr(settings.scraper, 'accounts'):
            for acc in settings.scraper.accounts:
                if acc.enabled and acc.username != 'vulturetrades':
                    self._sources.append((acc.username, f"/{acc.username}"))
        
        self._source_cycle = cycle(self._sources)
        self._current_source = next(self._source_cycle)
        
        self._browser_manager: Optional[BrowserManager] = None
        self._last_tweet_id: Optional[str] = None
        
        logger.info(f"Twitter scraper configured with {len(self._sources)} sources: {[s[0] for s in self._sources]}")
    
    async def start(self):
        """Initialize the browser and navigate to the first source."""
        self._browser_manager = await get_browser()
        await self._browser_manager.start()
        
        page = self._browser_manager.page
        
        # Start with first source in the list
        source_name, source_path = self._sources[0] if self._sources else ("vulturetrades", "/vulturetrades")
        url = f"{self.TWITTER_URL}{source_path}"
        logger.info(f"Navigating to {url}")
        await page.goto(url, wait_until="domcontentloaded", timeout=60000)
        
        # Wait for tweets to load
        await self._wait_for_tweets(page)
        
        logger.info("Twitter scraper initialized (multi-source mode)")
    
    async def _wait_for_tweets(self, page: Page, timeout: int = 10000):
        """Wait for tweet elements to appear."""
        try:
            # Wait for the tweet container
            await page.wait_for_selector(
                'article[data-testid="tweet"]',
                timeout=timeout
            )
        except PlaywrightTimeout:
            logger.warning("Timeout waiting for tweets - page may require login")
            # Check if we hit a login wall
            if await self._is_login_required(page):
                raise RuntimeError(
                    "Twitter requires login. Please update cookies.json with "
                    "fresh cookies from a logged-in browser session."
                )
    
    async def _is_login_required(self, page: Page) -> bool:
        """Check if the page is showing a login prompt."""
        try:
            login_prompt = await page.query_selector('text="Sign in"')
            return login_prompt is not None
        except Exception:
            return False
    
    async def get_new_tweets(self) -> List[Tweet]:
        """
        Fetch new tweets from the current source, then rotate to next.
        
        Rotates through: home feed → vulturetrades → explore → (repeat)
        Returns only tweets newer than the last seen tweet AND within 15 minutes.
        """
        if not self._browser_manager or not self._browser_manager.page:
            await self.start()
        
        page = self._browser_manager.page
        
        # Navigate to current source
        source_name, source_path = self._current_source
        url = f"{self.TWITTER_URL}{source_path}"
        
        logger.info(f"Scraping source: {source_name} ({url})")
        
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            await self._wait_for_tweets(page)
        except Exception as e:
            logger.warning(f"Failed to load {source_name}: {e}")
            # Move to next source anyway
            self._current_source = next(self._source_cycle)
            return []
        
        # Small delay for dynamic content
        await asyncio.sleep(2)
        
        # Extract tweets
        tweets = await self._extract_tweets(page)
        
        # Rotate to next source for next cycle
        self._current_source = next(self._source_cycle)
        logger.debug(f"Next source will be: {self._current_source[0]}")
        
        # Filter to only new AND recent tweets (within 15 minutes)
        new_tweets = []
        from datetime import timezone
        now = datetime.now(timezone.utc)
        max_age_minutes = 15
        
        for tweet in tweets:
            # Skip if already processed
            exists = await db.tweet_exists(tweet.tweet_id)
            if exists:
                logger.info(f"[DEBUG] Tweet {tweet.tweet_id} already exists in DB, skipping")
                continue
            
            # Skip if tweet is too old (older than 15 minutes)
            # Ensure both datetimes are timezone-aware (UTC)
            tweet_ts = tweet.timestamp
            if tweet_ts.tzinfo is None:
                tweet_ts = tweet_ts.replace(tzinfo=timezone.utc)
            tweet_age = now - tweet_ts
            age_minutes = tweet_age.total_seconds() / 60
            
            if age_minutes > max_age_minutes:
                logger.info(f"[DEBUG] Tweet {tweet.tweet_id} is {age_minutes:.0f}m old (>15m), skipping")
                continue
            
            logger.info(f"[DEBUG] NEW tweet {tweet.tweet_id} ({age_minutes:.0f}m old) from @{tweet.author}: {tweet.text[:100]}...")
            new_tweets.append(tweet)
        
        if new_tweets:
            logger.info(f"Found {len(new_tweets)} new tweets")
            # Update last seen
            if new_tweets:
                self._last_tweet_id = new_tweets[0].tweet_id
        else:
            logger.info(f"[DEBUG] All {len(tweets)} tweets already processed or too old")
        
        return new_tweets
    
    async def _extract_tweets(self, page: Page, limit: int = 10) -> List[Tweet]:
        """Extract tweet data from the page."""
        tweets = []
        
        try:
            # Find all tweet articles
            tweet_elements = await page.query_selector_all(
                'article[data-testid="tweet"]'
            )
            
            logger.info(f"[DEBUG] Found {len(tweet_elements)} tweet elements on page, processing up to {limit}")
            
            for element in tweet_elements[:limit]:
                try:
                    tweet = await self._parse_tweet_element(element)
                    if tweet:
                        tweets.append(tweet)
                        logger.info(f"[DEBUG] Extracted tweet ID {tweet.tweet_id}: {tweet.text[:80]}...")
                except Exception as e:
                    logger.debug(f"Failed to parse tweet element: {e}")
                    continue
            
        except Exception as e:
            logger.error(f"Error extracting tweets: {e}")
        
        logger.info(f"[DEBUG] Total extracted: {len(tweets)} tweets")
        return tweets
    
    async def _parse_tweet_element(self, element, is_quote: bool = False) -> Optional[Tweet]:
        """Parse a single tweet element."""
        try:
            # Get tweet text - for quotes, we need to be more specific
            text_elements = await element.query_selector_all('div[data-testid="tweetText"]')
            if not text_elements:
                return None
            
            # First text element is the main tweet text
            text = await text_elements[0].inner_text()
            
            # Get tweet link (contains tweet ID)
            link_elements = await element.query_selector_all('a[href*="/status/"]')
            tweet_url = None
            tweet_id = None
            
            for link in link_elements:
                href = await link.get_attribute("href")
                if href and "/status/" in href:
                    tweet_url = f"{self.TWITTER_URL}{href}"
                    # Extract tweet ID from URL
                    match = re.search(r'/status/(\d+)', href)
                    if match:
                        tweet_id = match.group(1)
                    break
            
            if not tweet_id:
                return None
            
            # Get timestamp
            time_element = await element.query_selector("time")
            timestamp = datetime.now()
            if time_element:
                datetime_attr = await time_element.get_attribute("datetime")
                if datetime_attr:
                    timestamp = datetime.fromisoformat(
                        datetime_attr.replace("Z", "+00:00")
                    )
            
            # Extract quoted tweet if present (and not already parsing a quote)
            quoted_tweet = None
            if not is_quote:
                # Look for quote tweet container
                quote_container = await element.query_selector(
                    '[data-testid="quoteTweet"], [role="link"][href*="/status/"]'
                )
                if quote_container:
                    # Try to find nested tweet structure for quote
                    quote_text_el = await quote_container.query_selector('div[data-testid="tweetText"]')
                    if quote_text_el:
                        quote_text = await quote_text_el.inner_text()
                        # Extract author from quote
                        quote_author_el = await quote_container.query_selector('[data-testid="User-Name"] a')
                        quote_author = self.target_account
                        if quote_author_el:
                            author_href = await quote_author_el.get_attribute("href")
                            if author_href:
                                quote_author = author_href.strip("/")
                        
                        # Extract quote tweet ID
                        quote_link = await quote_container.query_selector('a[href*="/status/"]')
                        quote_id = None
                        if quote_link:
                            quote_href = await quote_link.get_attribute("href")
                            quote_match = re.search(r'/status/(\d+)', quote_href)
                            if quote_match:
                                quote_id = quote_match.group(1)
                        
                        if quote_text:
                            quoted_tweet = Tweet(
                                tweet_id=quote_id or f"quote_{tweet_id}",
                                text=quote_text.strip(),
                                author=quote_author,
                                timestamp=timestamp,
                                url=f"{self.TWITTER_URL}/{quote_author}/status/{quote_id}" if quote_id else ""
                            )
                            logger.debug(f"Found quoted tweet: {quote_text[:50]}...")
            
            # Check if this is a reply
            reply_to_id = None
            reply_indicator = await element.query_selector('[data-testid="reply"]')
            if reply_indicator:
                # This tweet is part of a reply chain
                reply_link = await element.query_selector('a[href*="/status/"][role="link"]')
                if reply_link:
                    reply_href = await reply_link.get_attribute("href")
                    if reply_href and tweet_id not in reply_href:
                        reply_match = re.search(r'/status/(\d+)', reply_href)
                        if reply_match:
                            reply_to_id = reply_match.group(1)
            
            return Tweet(
                tweet_id=tweet_id,
                text=text.strip(),
                author=self.target_account,
                timestamp=timestamp,
                url=tweet_url or f"{self.profile_url}/status/{tweet_id}",
                quoted_tweet=quoted_tweet,
                reply_to_id=reply_to_id
            )
            
        except Exception as e:
            logger.debug(f"Error parsing tweet: {e}")
            return None
    
    async def scroll_for_more(self, scroll_count: int = 2):
        """Scroll down to load more tweets."""
        if not self._browser_manager or not self._browser_manager.page:
            return
        
        page = self._browser_manager.page
        
        for i in range(scroll_count):
            await page.evaluate("window.scrollBy(0, window.innerHeight)")
            await asyncio.sleep(1)
    
    async def stop(self):
        """Stop the scraper and clean up."""
        if self._browser_manager:
            await self._browser_manager.stop()
            self._browser_manager = None
        logger.info("Twitter scraper stopped")


async def test_scraper():
    """Test the Twitter scraper."""
    scraper = TwitterScraper()
    
    try:
        await scraper.start()
        tweets = await scraper.get_new_tweets()
        
        print(f"\nFound {len(tweets)} tweets:\n")
        for tweet in tweets:
            print(f"ID: {tweet.tweet_id}")
            print(f"Time: {tweet.timestamp}")
            print(f"Text: {tweet.text[:100]}...")
            print("-" * 50)
    
    finally:
        await scraper.stop()


if __name__ == "__main__":
    asyncio.run(test_scraper())
