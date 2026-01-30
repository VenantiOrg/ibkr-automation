"""
Rate limiting and retry utilities.
"""
import asyncio
import random
import time
from functools import wraps
from typing import Callable, Any, TypeVar, Optional
from collections import deque

from utils.logger import get_logger

logger = get_logger("rate_limiter")

T = TypeVar("T")


class RateLimiter:
    """
    Token bucket rate limiter.
    
    Limits requests to max_requests per period_seconds.
    """
    
    def __init__(self, max_requests: int, period_seconds: float):
        self.max_requests = max_requests
        self.period = period_seconds
        self.timestamps: deque = deque()
        self._lock = asyncio.Lock()
    
    async def acquire(self):
        """Wait if rate limit would be exceeded."""
        async with self._lock:
            now = time.time()
            
            # Remove timestamps outside the window
            while self.timestamps and now - self.timestamps[0] > self.period:
                self.timestamps.popleft()
            
            # Check if we're at the limit
            if len(self.timestamps) >= self.max_requests:
                # Calculate wait time
                oldest = self.timestamps[0]
                wait_time = self.period - (now - oldest) + 0.1  # Small buffer
                
                if wait_time > 0:
                    logger.debug(f"Rate limit reached, waiting {wait_time:.2f}s")
                    await asyncio.sleep(wait_time)
            
            # Record this request
            self.timestamps.append(time.time())
    
    async def __aenter__(self):
        await self.acquire()
        return self
    
    async def __aexit__(self, *args):
        pass


class RetryConfig:
    """Configuration for retry behavior."""
    
    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0,
        jitter: bool = True,
        retryable_exceptions: tuple = (Exception,)
    ):
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.exponential_base = exponential_base
        self.jitter = jitter
        self.retryable_exceptions = retryable_exceptions


async def retry_with_backoff(
    func: Callable[[], T],
    config: Optional[RetryConfig] = None,
    on_retry: Optional[Callable[[Exception, int], None]] = None
) -> T:
    """
    Retry an async function with exponential backoff.
    
    Args:
        func: Async function to retry
        config: Retry configuration
        on_retry: Optional callback called on each retry with (exception, attempt)
    
    Returns:
        Result of the function
        
    Raises:
        The last exception if all retries fail
    """
    if config is None:
        config = RetryConfig()
    
    last_exception = None
    
    for attempt in range(config.max_retries + 1):
        try:
            return await func()
        except config.retryable_exceptions as e:
            last_exception = e
            
            if attempt == config.max_retries:
                logger.error(f"All {config.max_retries} retries failed: {e}")
                raise
            
            # Calculate delay with exponential backoff
            delay = min(
                config.base_delay * (config.exponential_base ** attempt),
                config.max_delay
            )
            
            # Add jitter to prevent thundering herd
            if config.jitter:
                delay += random.uniform(0, delay * 0.1)
            
            logger.warning(
                f"Attempt {attempt + 1}/{config.max_retries + 1} failed: {e}. "
                f"Retrying in {delay:.2f}s..."
            )
            
            if on_retry:
                on_retry(e, attempt)
            
            await asyncio.sleep(delay)
    
    raise last_exception  # Should not reach here


def with_retry(config: Optional[RetryConfig] = None):
    """Decorator for adding retry behavior to async functions."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs):
            async def call():
                return await func(*args, **kwargs)
            return await retry_with_backoff(call, config)
        return wrapper
    return decorator


# Pre-configured rate limiters
class RateLimiters:
    """Collection of rate limiters for different services."""
    
    # Gemini API: 60 requests per minute for free tier
    gemini = RateLimiter(max_requests=50, period_seconds=60)
    
    # Twitter scraping: Be conservative to avoid detection
    twitter = RateLimiter(max_requests=10, period_seconds=60)
    
    # IBKR API: 50 messages per second limit
    ibkr = RateLimiter(max_requests=40, period_seconds=1)


# Pre-configured retry configs
class RetryConfigs:
    """Collection of retry configurations."""
    
    # API calls - quick retries
    api = RetryConfig(
        max_retries=3,
        base_delay=1.0,
        max_delay=30.0,
        jitter=True
    )
    
    # Browser operations - slower, more retries
    browser = RetryConfig(
        max_retries=5,
        base_delay=2.0,
        max_delay=60.0,
        jitter=True
    )
    
    # Network operations - aggressive retry
    network = RetryConfig(
        max_retries=5,
        base_delay=0.5,
        max_delay=30.0,
        jitter=True
    )
