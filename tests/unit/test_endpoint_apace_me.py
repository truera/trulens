"""Tests for Endpoint.apace_me async pacing."""

from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from trulens.core.feedback.endpoint import _WithPost


class _FakeEndpoint(_WithPost):
    def __init__(self, name: str):
        super().__init__(
            name=name,
            post_headers={},
            rpm=100000,
            _register_instance=False,
        )


class TestApaceMe(IsolatedAsyncioTestCase):
    async def test_apace_me_is_awaitable(self):
        endpoint = _FakeEndpoint("apace-me-awaitable")
        elapsed = await endpoint.apace_me()
        self.assertIsInstance(elapsed, float)

    async def test_apost_awaits_apace_me(self):
        endpoint = _FakeEndpoint("apace-me-apost")
        sentinel = object()
        with patch(
            "trulens.core.feedback.endpoint.requests.post",
            return_value=sentinel,
        ) as post:
            result = await endpoint.apost(
                "http://example.invalid", {"hello": "world"}
            )

        self.assertIs(result, sentinel)
        post.assert_called_once()
