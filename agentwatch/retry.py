"""Retry helper for API calls (Groq free tier returns HTTP 429 when you go too fast)."""
import time

RETRYABLE = ("rate limit", "rate_limit", "429", "503", "overloaded", "timeout", "temporarily")


def with_retry(fn, tries: int = 6, first_wait: float = 2.0):
    wait = first_wait
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if attempt == tries - 1 or not any(k in str(e).lower() for k in RETRYABLE):
                raise
            print(f"  (API busy, waiting {wait:.0f}s and retrying...)")
            time.sleep(wait)
            wait = min(wait * 2, 60)
