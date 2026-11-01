import asyncio
import socket
from collections.abc import AsyncIterator

import pytest

from ricky.config import listening_socket_path
from ricky.dashboard.listening import (
    SUBSCRIPTION_LIMIT,
    WINDOW_NS,
    ListeningFeed,
    ListeningSubscription,
)
from ricky.listening import ListeningPublisher, ListeningSample


def sample(at_ns: int) -> ListeningSample:
    return ListeningSample(
        at_ns=at_ns,
        probability=0.5,
        rms=0.25,
        is_speech=False,
        threshold=0.6,
        release_threshold=0.3,
        speaker_yaw_from_head=None,
        head_yaw=None,
    )


@pytest.fixture
async def feed() -> AsyncIterator[ListeningFeed]:
    feed = ListeningFeed(listening_socket_path())
    await feed.start()
    yield feed
    feed.stop()


async def publish(feed: ListeningFeed, *samples: ListeningSample) -> None:
    with feed.subscribe() as delivery, ListeningPublisher(listening_socket_path()) as publisher:
        for item in samples:
            publisher.publish(item)
        delivered: list[ListeningSample] = []
        async with asyncio.timeout(5):
            while delivered[-1:] != [samples[-1]]:
                delivered += await delivery.next_batch() or []


async def next_batch(subscription: ListeningSubscription) -> list[ListeningSample] | None:
    async with asyncio.timeout(5):
        return await subscription.next_batch()


async def test_the_feed_keeps_the_published_samples(feed: ListeningFeed) -> None:
    await publish(feed, sample(1), sample(2), sample(3))

    samples = feed.recent()

    assert samples == [sample(1), sample(2), sample(3)]


async def test_the_feed_forgets_samples_older_than_its_window(feed: ListeningFeed) -> None:
    await publish(feed, sample(1), sample(2), sample(2 + WINDOW_NS))

    samples = feed.recent()

    assert samples == [sample(2), sample(2 + WINDOW_NS)]


async def test_a_malformed_datagram_is_dropped(feed: ListeningFeed) -> None:
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
        sender.sendto(b"not json", str(listening_socket_path()))
    await publish(feed, sample(1))

    samples = feed.recent()

    assert samples == [sample(1)]


async def test_the_feed_starts_over_a_stale_socket_file() -> None:
    path = listening_socket_path()
    path.parent.mkdir(parents=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as crashed:
        crashed.bind(str(path))
    feed = ListeningFeed(path)

    await feed.start()
    await publish(feed, sample(1))
    samples = feed.recent()
    feed.stop()

    assert samples == [sample(1)]


async def test_a_subscription_gets_the_samples_published_since_it_started(
    feed: ListeningFeed,
) -> None:
    await publish(feed, sample(1))
    with feed.subscribe() as subscription:
        await publish(feed, sample(2), sample(3))

        batch = await next_batch(subscription)

    assert batch == [sample(2), sample(3)]


async def test_a_slow_subscription_keeps_only_the_newest_samples() -> None:
    subscription = ListeningSubscription()
    published = [sample(at_ns) for at_ns in range(1, SUBSCRIPTION_LIMIT + 11)]
    for item in published:
        subscription.push(item)

    batch = await next_batch(subscription)

    assert batch == published[-SUBSCRIPTION_LIMIT:]


async def test_stopping_the_feed_ends_its_subscriptions_after_their_samples(
    feed: ListeningFeed,
) -> None:
    with feed.subscribe() as subscription:
        await publish(feed, sample(1))

        feed.stop()
        batches = [await next_batch(subscription), await next_batch(subscription)]

    assert batches == [[sample(1)], None]


async def test_a_closed_subscription_without_samples_ends_at_once() -> None:
    subscription = ListeningSubscription()
    subscription.close()

    batches = [await next_batch(subscription), await next_batch(subscription)]

    assert batches == [None, None]


async def test_stopping_the_feed_removes_its_socket() -> None:
    feed = ListeningFeed(listening_socket_path())
    await feed.start()
    existed = listening_socket_path().exists()

    feed.stop()

    assert (existed, listening_socket_path().exists()) == (True, False)
