"""In-process async event bus.

Producers (router, quota manager, browser agent, recipe runner...) publish
small JSON-safe events; the dashboard and tests subscribe. Subscribers get a
bounded queue: a slow consumer drops its *oldest* events instead of growing
memory without limit or blocking producers.

``publish`` must be called from the thread that runs the event loop.
"""

from __future__ import annotations

import asyncio
import itertools
from collections import deque
from collections.abc import Iterable
from enum import StrEnum
from types import TracebackType
from typing import Any

from pydantic import BaseModel, ConfigDict

from sub_agent_os.core.clock import Clock, SystemClock


class EventKind(StrEnum):
    QUOTA = "quota"
    ROUTE = "route"
    DAG = "dag"
    BROWSER = "browser"
    WORKFLOW = "workflow"
    TOOL = "tool"
    CONFIRMATION = "confirmation"
    LOG = "log"


class Event(BaseModel):
    model_config = ConfigDict(frozen=True)

    seq: int
    kind: EventKind
    name: str
    ts: float
    data: dict[str, Any]


class Subscription:
    """A filtered, bounded view of the bus. Use as a context manager."""

    def __init__(self, bus: EventBus, kinds: frozenset[EventKind] | None, maxsize: int) -> None:
        self._bus = bus
        self.kinds = kinds
        self.queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)
        self.dropped = 0
        self.closed = False

    def matches(self, event: Event) -> bool:
        return self.kinds is None or event.kind in self.kinds

    def offer(self, event: Event) -> None:
        if self.queue.full():
            self.queue.get_nowait()
            self.dropped += 1
        self.queue.put_nowait(event)

    async def get(self) -> Event:
        return await self.queue.get()

    def get_nowait(self) -> Event | None:
        try:
            return self.queue.get_nowait()
        except asyncio.QueueEmpty:
            return None

    def drain(self) -> list[Event]:
        events: list[Event] = []
        while (event := self.get_nowait()) is not None:
            events.append(event)
        return events

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._bus.unsubscribe(self)

    def __aiter__(self) -> Subscription:
        return self

    async def __anext__(self) -> Event:
        if self.closed:
            raise StopAsyncIteration
        return await self.get()

    def __enter__(self) -> Subscription:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class EventBus:
    def __init__(
        self, *, history_size: int = 2000, queue_size: int = 1000, clock: Clock | None = None
    ) -> None:
        self._clock: Clock = clock or SystemClock()
        self._history: deque[Event] = deque(maxlen=history_size)
        self._subscribers: list[Subscription] = []
        self._queue_size = queue_size
        self._seq = itertools.count(1)

    def publish(self, kind: EventKind, name: str, /, **data: Any) -> Event:
        event = Event(seq=next(self._seq), kind=kind, name=name, ts=self._clock.now(), data=data)
        self._history.append(event)
        for subscription in list(self._subscribers):
            if subscription.matches(event):
                subscription.offer(event)
        return event

    def subscribe(
        self, kinds: Iterable[EventKind] | None = None, *, maxsize: int | None = None
    ) -> Subscription:
        subscription = Subscription(
            self, frozenset(kinds) if kinds is not None else None, maxsize or self._queue_size
        )
        self._subscribers.append(subscription)
        return subscription

    def unsubscribe(self, subscription: Subscription) -> None:
        if subscription in self._subscribers:
            self._subscribers.remove(subscription)

    def history(
        self, kinds: Iterable[EventKind] | None = None, *, limit: int | None = None
    ) -> list[Event]:
        wanted = frozenset(kinds) if kinds is not None else None
        events = [e for e in self._history if wanted is None or e.kind in wanted]
        return events[-limit:] if limit else events

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)
