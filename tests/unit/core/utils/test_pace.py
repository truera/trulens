"""A Pace reused across event loops.

`asyncio.Lock` binds to the first event loop that makes one of its callers
wait, and raises "bound to a different event loop" on any other loop
afterwards. A Pace lives as long as the endpoint that owns it, while
`asyncio.run` builds a new loop per call, so the second call to `amark` used to
fail. Three concurrent marks are what force the wait that does the binding.
"""

import asyncio

from trulens.core.utils import pace as pace_utils


async def _marks(pace: pace_utils.Pace) -> list[float]:
    return await asyncio.gather(pace.amark(), pace.amark(), pace.amark())


def test_amark_survives_successive_event_loops():
    pace = pace_utils.Pace(seconds_per_period=0.1, marks_per_second=10.0)

    for _ in range(3):
        assert len(asyncio.run(_marks(pace))) == 3
