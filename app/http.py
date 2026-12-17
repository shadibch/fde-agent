"""Retry policy shared by every outbound HTTP call.

Retry only what is safe to retry: network errors, 429 and 5xx.
Never blindly retry a 4xx - it will fail the same way again.
"""

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS
    return isinstance(exc, httpx.TransportError)


# Usage: decorate an `async def` that calls `response.raise_for_status()`.
with_retries = retry(
    retry=retry_if_exception(_is_retryable),
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(multiplier=0.5, max=8),
    reraise=True,
)
