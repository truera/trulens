import asyncio
import subprocess
import sys
import textwrap

import pytest
from trulens.core.utils import asynchro as asynchro_utils


async def _answer() -> int:
    await asyncio.sleep(0)
    return 42


async def _fail() -> int:
    await asyncio.sleep(0)
    raise ValueError("real failure")


def test_sync_runs_coroutine_without_running_loop():
    assert asynchro_utils.sync(_answer) == 42


def test_sync_propagates_exception_without_running_loop():
    with pytest.raises(ValueError, match="real failure"):
        asynchro_utils.sync(_fail)


def test_sync_inside_running_loop():
    async def main():
        assert asynchro_utils.sync(_answer) == 42
        with pytest.raises(ValueError, match="real failure"):
            asynchro_utils.sync(_fail)

    asyncio.run(main())


def test_sync_passes_through_plain_function():
    assert asynchro_utils.sync(lambda x: x + 1, 1) == 2


def test_sync_with_nest_asyncio_propagates_real_exception():
    # nest_asyncio patches the running loop so run_until_complete drives
    # the coroutine in place. sync() must then surface the exception the
    # coroutine raised, not retry the spent coroutine in a new thread and
    # mask it with "cannot reuse already awaited coroutine". Run in a
    # subprocess because nest_asyncio.apply() patches asyncio globally
    # and cannot be undone.
    script = textwrap.dedent(
        """
        import asyncio

        import nest_asyncio

        nest_asyncio.apply()

        from trulens.core.utils import asynchro

        calls = 0


        async def fail():
            global calls
            calls += 1
            await asyncio.sleep(0)
            raise ValueError("real failure")


        async def main():
            try:
                asynchro.sync(fail)
            except ValueError as e:
                print(f"ValueError: {e} calls={calls}")
            except BaseException as e:
                print(f"{type(e).__name__}: {e} calls={calls}")


        asyncio.run(main())
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ValueError: real failure calls=1"
