"""
Stops one visitor from using up the free AI quota.

Counts live in this instance's memory, so this is a speed bump and not a
guarantee: Vercel can run several instances. The provider's own limit is the
hard stop, and the app still shows figures and pages when that is reached.
"""
import os
import time
from collections import deque
from typing import Any, Deque, Dict, Optional

WINDOW = 3600
_asked: Dict[str, Deque[float]] = {}


def too_many_questions(request: Any, now: Optional[float] = None) -> Optional[str]:
    visitor = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    if not visitor:
        return None  # running locally, with no proxy in front
    limit = int(os.getenv("QUESTIONS_PER_HOUR", "20"))
    now = now or time.time()
    if len(_asked) > 5000:
        for k in [k for k, q in _asked.items() if not q or now - q[-1] > WINDOW]:
            del _asked[k]
    asked = _asked.setdefault(visitor, deque())
    while asked and now - asked[0] > WINDOW:
        asked.popleft()
    if len(asked) >= limit:
        minutes = int((WINDOW - (now - asked[0])) // 60) + 1
        return f"You've asked {limit} questions this hour, which is the limit for this free app. Try again in {minutes} minute{'s' if minutes != 1 else ''}."
    asked.append(now)
    return None
