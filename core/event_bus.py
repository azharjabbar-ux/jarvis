"""Event Bus — Pub/sub messaging between all JARVIS modules"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — EVENT BUS                                        ║
║                core/event_bus.py                                             ║
║                                                                              ║
║  High-performance async pub/sub event bus for agent-to-agent messaging.      ║
║  All JARVIS modules communicate through this central event backbone.         ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import logging
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine, Dict, List, Optional, AsyncIterator

logger = logging.getLogger("JARVIS.EventBus")


# ══════════════════════════════════════════════════════════════════════════════
#  EVENT DATACLASS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Event:
    """Represents a single event flowing through the JARVIS event bus."""
    topic: str
    data: Dict[str, Any] = field(default_factory=dict)
    source: str = "system"
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    priority: int = 5                       # 1=highest, 10=lowest
    reply_to: Optional[str] = None
    ttl: Optional[float] = None            # seconds until expiry

    def is_expired(self) -> bool:
        if self.ttl is None:
            return False
        return (time.time() - self.timestamp) > self.ttl

    def to_dict(self) -> dict:
        return {
            "topic": self.topic,
            "data": self.data,
            "source": self.source,
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "priority": self.priority,
        }


# ══════════════════════════════════════════════════════════════════════════════
#  SUBSCRIPTION
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Subscription:
    """Represents an active subscription to one or more topics."""
    sub_id: str
    topic_pattern: str                      # supports wildcards: "agent.*", "*"
    callback: Callable[[Event], Coroutine]
    subscriber_name: str
    created_at: float = field(default_factory=time.time)
    call_count: int = 0
    filter_fn: Optional[Callable[[Event], bool]] = None

    def matches(self, topic: str) -> bool:
        if self.topic_pattern == "*":
            return True
        if self.topic_pattern == topic:
            return True
        parts_p = self.topic_pattern.split(".")
        parts_t = topic.split(".")
        for pp, tp in zip(parts_p, parts_t):
            if pp == "*":
                continue
            if pp != tp:
                return False
        if parts_p[-1] == "*":
            return True
        return len(parts_p) == len(parts_t)


# ══════════════════════════════════════════════════════════════════════════════
#  EVENT BUS
# ══════════════════════════════════════════════════════════════════════════════

class EventBus:
    """
    Async publish-subscribe event bus.
    Features: wildcard topics, priority queue, request-reply,
    dead letter queue, event history, async iterator stream.
    """

    def __init__(self, history_size: int = 500):
        self._subscriptions: Dict[str, Subscription] = {}
        self._queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._running = False
        self._processor_task: Optional[asyncio.Task] = None
        self._history: List[Event] = []
        self._history_size = history_size
        self._dead_letter: List[tuple] = []
        self._pending_replies: Dict[str, asyncio.Future] = {}
        self._all_subscribers: List[asyncio.Queue] = []
        self._stats = defaultdict(int)
        logger.info("EventBus initialized")

    # ── LIFECYCLE ─────────────────────────────────────────────────────────────

    async def start(self):
        self._running = True
        self._processor_task = asyncio.create_task(self._process_loop())
        logger.info("EventBus started")

    async def stop(self):
        self._running = False
        if self._processor_task:
            self._processor_task.cancel()
            try:
                await self._processor_task
            except asyncio.CancelledError:
                pass
        logger.info(f"EventBus stopped | stats={dict(self._stats)}")

    # ── PUBLISH ───────────────────────────────────────────────────────────────

    async def publish(
        self,
        topic: str,
        data: Dict[str, Any] = None,
        source: str = "system",
        priority: int = 5,
        ttl: Optional[float] = None,
    ) -> str:
        event = Event(topic=topic, data=data or {}, source=source, priority=priority, ttl=ttl)
        await self._queue.put((priority, time.time(), event))
        self._stats["published"] += 1
        logger.debug(f"Published [{topic}] from [{source}]")
        return event.event_id

    async def publish_event(self, event: Event) -> str:
        await self._queue.put((event.priority, time.time(), event))
        self._stats["published"] += 1
        return event.event_id

    async def request(
        self,
        topic: str,
        data: Dict[str, Any] = None,
        source: str = "system",
        timeout: float = 10.0,
    ) -> Optional[Dict[str, Any]]:
        """Publish and wait for reply (request-reply pattern)."""
        event_id = str(uuid.uuid4())
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        self._pending_replies[event_id] = future
        event = Event(topic=topic, data=data or {}, source=source, event_id=event_id, reply_to=event_id)
        await self.publish_event(event)
        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning(f"Request timeout for [{topic}]")
            return None
        finally:
            self._pending_replies.pop(event_id, None)

    async def reply(self, original_event_id: str, data: Dict[str, Any]):
        future = self._pending_replies.get(original_event_id)
        if future and not future.done():
            future.set_result(data)

    # ── SUBSCRIBE ─────────────────────────────────────────────────────────────

    def subscribe(
        self,
        topic_pattern: str,
        callback: Callable[[Event], Coroutine],
        subscriber_name: str = "unknown",
        filter_fn: Optional[Callable[[Event], bool]] = None,
    ) -> str:
        sub_id = str(uuid.uuid4())
        self._subscriptions[sub_id] = Subscription(
            sub_id=sub_id,
            topic_pattern=topic_pattern,
            callback=callback,
            subscriber_name=subscriber_name,
            filter_fn=filter_fn,
        )
        logger.debug(f"Subscribed [{subscriber_name}] to [{topic_pattern}]")
        return sub_id

    def unsubscribe(self, sub_id: str):
        if sub_id in self._subscriptions:
            s = self._subscriptions.pop(sub_id)
            logger.debug(f"Unsubscribed [{s.subscriber_name}]")

    async def subscribe_all(self) -> AsyncIterator[Event]:
        """Async generator yielding every event — used by master_brain."""
        q: asyncio.Queue = asyncio.Queue()
        self._all_subscribers.append(q)
        try:
            while self._running:
                try:
                    event = await asyncio.wait_for(q.get(), timeout=1.0)
                    yield event
                except asyncio.TimeoutError:
                    continue
        finally:
            if q in self._all_subscribers:
                self._all_subscribers.remove(q)

    async def wait_for(
        self,
        topic: str,
        timeout: float = 10.0,
        filter_fn: Optional[Callable[[Event], bool]] = None,
    ) -> Optional[Event]:
        """Block until a specific event fires."""
        future: asyncio.Future = asyncio.get_event_loop().create_future()

        async def _h(event: Event):
            if not future.done():
                future.set_result(event)

        sub_id = self.subscribe(topic, _h, "wait_for_temp", filter_fn=filter_fn)
        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            self.unsubscribe(sub_id)

    # ── PROCESSING ────────────────────────────────────────────────────────────

    async def _process_loop(self):
        logger.info("Event processing loop running")
        while self._running:
            try:
                try:
                    _, _, event = await asyncio.wait_for(self._queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue

                if event.is_expired():
                    self._stats["expired"] += 1
                    continue

                self._history.append(event)
                if len(self._history) > self._history_size:
                    self._history.pop(0)

                for q in self._all_subscribers:
                    await q.put(event)

                await self._dispatch(event)
                self._stats["processed"] += 1
                self._queue.task_done()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Event loop error: {e}", exc_info=True)
                self._stats["errors"] += 1

    async def _dispatch(self, event: Event):
        tasks = []
        for sub in self._subscriptions.values():
            if not sub.matches(event.topic):
                continue
            if sub.filter_fn and not sub.filter_fn(event):
                continue
            tasks.append(self._invoke(sub, event))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _invoke(self, sub: Subscription, event: Event):
        try:
            sub.call_count += 1
            await sub.callback(event)
        except Exception as e:
            self._dead_letter.append((event, str(e)))
            logger.error(f"Callback error in [{sub.subscriber_name}]: {e}")

    # ── UTILITIES ─────────────────────────────────────────────────────────────

    def get_history(self, topic: Optional[str] = None, limit: int = 50) -> List[Event]:
        events = self._history
        if topic:
            events = [e for e in events if topic in e.topic]
        return events[-limit:]

    def get_stats(self) -> dict:
        return {
            **dict(self._stats),
            "subscriptions": len(self._subscriptions),
            "history": len(self._history),
            "dead_letters": len(self._dead_letter),
            "queue_size": self._queue.qsize(),
        }

    def __repr__(self):
        return f"<EventBus subs={len(self._subscriptions)} q={self._queue.qsize()}>"