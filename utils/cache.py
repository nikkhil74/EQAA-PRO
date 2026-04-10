"""
Caching Utility
----------------
Simple in-memory TTL cache for expensive computations.
"""

import time
from functools import wraps

_cache = {}


def ttl_cache(ttl_seconds: int = 900):
    """Decorator: cache function results for `ttl_seconds`."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            key = (fn.__name__, args, tuple(sorted(kwargs.items())))
            now = time.time()
            if key in _cache:
                val, ts = _cache[key]
                if now - ts < ttl_seconds:
                    return val
            result = fn(*args, **kwargs)
            _cache[key] = (result, now)
            return result
        return wrapper
    return decorator


def clear_cache():
    """Clear the entire in-memory cache."""
    _cache.clear()
