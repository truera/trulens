"""Tests for python.with_context/awith_context."""

import contextvars
from unittest import IsolatedAsyncioTestCase
from unittest import TestCase

from trulens.core.utils import python as pu


class TestWithContext(TestCase):
    def test_with_context_sets_and_resets_values(self):
        cv = contextvars.ContextVar("test_with_context", default="before")
        with pu.with_context({cv: "during"}):
            self.assertEqual(cv.get(), "during")
        self.assertEqual(cv.get(), "before")

    def test_with_context_preserves_setup_error(self):
        cv = contextvars.ContextVar("test_unset_with_context")  # no default
        with self.assertRaises(LookupError):
            with pu.with_context([cv]):
                pass


class TestAwithContext(IsolatedAsyncioTestCase):
    async def test_awith_context_sets_and_resets_values(self):
        cv = contextvars.ContextVar("test_awith_context", default="before")
        async with pu.awith_context({cv: "during"}):
            self.assertEqual(cv.get(), "during")
        self.assertEqual(cv.get(), "before")

    async def test_awith_context_preserves_setup_error(self):
        cv = contextvars.ContextVar("test_unset_awith_context")  # no default
        with self.assertRaises(LookupError):
            async with pu.awith_context([cv]):
                pass
