import asyncio

from ricky.dashboard.subscription import SUBSCRIPTION_LIMIT, Subscription, Topic


async def next_batch(subscription: Subscription[int]) -> list[int] | None:
    async with asyncio.timeout(5):
        return await subscription.next_batch()


async def test_a_waiting_subscription_wakes_up_on_a_push() -> None:
    subscription = Subscription[int]()
    waiting = asyncio.create_task(next_batch(subscription))
    await asyncio.sleep(0)

    subscription.push(1)
    batch = await waiting

    assert batch == [1]


async def test_a_full_subscription_drops_the_oldest_items() -> None:
    subscription = Subscription[int]()
    for item in range(SUBSCRIPTION_LIMIT + 10):
        subscription.push(item)

    batch = await next_batch(subscription)

    assert batch == list(range(10, SUBSCRIPTION_LIMIT + 10))


async def test_a_closed_subscription_hands_out_what_was_queued_then_ends() -> None:
    subscription = Subscription[int]()
    subscription.push(1)
    subscription.push(2)

    subscription.close()
    batches = [await next_batch(subscription), await next_batch(subscription)]

    assert batches == [[1, 2], None]


async def test_closing_a_full_subscription_drops_the_oldest_item_to_end_it() -> None:
    subscription = Subscription[int]()
    for item in range(SUBSCRIPTION_LIMIT):
        subscription.push(item)

    subscription.close()
    batches = [await next_batch(subscription), await next_batch(subscription)]

    assert batches == [list(range(1, SUBSCRIPTION_LIMIT)), None]


async def test_closing_ends_a_waiting_subscription() -> None:
    subscription = Subscription[int]()
    waiting = asyncio.create_task(next_batch(subscription))
    await asyncio.sleep(0)

    subscription.close()
    batch = await waiting

    assert batch is None


async def test_a_push_after_close_is_ignored() -> None:
    subscription = Subscription[int]()
    subscription.close()

    subscription.push(1)
    batches = [await next_batch(subscription), await next_batch(subscription)]

    assert batches == [None, None]


async def test_a_topic_publishes_to_every_subscriber_after_its_backlog() -> None:
    topic = Topic[int]()

    with topic.subscribe(backlog=[1, 2]) as first, topic.subscribe() as second:
        topic.publish(3)
        batches = [await next_batch(first), await next_batch(second)]

    assert batches == [[1, 2, 3], [3]]


async def test_closing_a_topic_ends_every_subscription_after_its_items() -> None:
    topic = Topic[int]()

    with topic.subscribe() as first, topic.subscribe() as second:
        topic.publish(1)
        topic.close()
        batches = [
            await next_batch(first),
            await next_batch(first),
            await next_batch(second),
            await next_batch(second),
        ]

    assert batches == [[1], None, [1], None]


def test_a_topic_is_subscribed_only_while_a_subscription_is_open() -> None:
    topic = Topic[int]()

    before = topic.subscribed
    with topic.subscribe():
        during = topic.subscribed
    after = topic.subscribed

    assert (before, during, after) == (False, True, False)
