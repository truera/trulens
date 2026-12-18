import threading

from trulens.core.utils import containers as container_utils


def test_blocking_set_pop_sets_nonfull_event():
    items = container_utils.BlockingSet[str](max_size=1)
    items.add("a")
    assert not items.event_nonfull.is_set()

    popped = items.pop()
    assert popped == "a"
    assert items.empty()
    assert items.event_nonfull.is_set()

    added = threading.Event()

    def _add_second() -> None:
        items.add("b")
        added.set()

    thread = threading.Thread(target=_add_second, daemon=True)
    thread.start()
    assert added.wait(timeout=1.0), "add() deadlocked after pop()"
    thread.join(timeout=1.0)
    assert "b" in items.content


def test_blocking_set_pop_wakes_blocked_add():
    items = container_utils.BlockingSet[str](max_size=1)
    items.add("a")

    added = threading.Event()

    def _add_second() -> None:
        items.add("b")
        added.set()

    thread = threading.Thread(target=_add_second, daemon=True)
    thread.start()
    assert not added.wait(timeout=0.05)

    assert items.pop() == "a"
    assert added.wait(timeout=1.0), "pop() did not wake blocked add()"
    thread.join(timeout=1.0)
    assert "b" in items.content


def test_blocking_set_remove_sets_nonfull_event():
    items = container_utils.BlockingSet[str](max_size=1)
    items.add("a")
    assert not items.event_nonfull.is_set()

    items.remove("a")
    assert items.empty()
    assert items.event_nonfull.is_set()
