"""Tests for serial.leafs()."""

from unittest import TestCase

from trulens.core.utils import serial


class TestLeafs(TestCase):
    def test_leafs_yields_paths_and_values(self):
        obj = {"a": 1, "b": {"c": 2}, "d": [3, 4]}
        self.assertEqual(
            list(serial.leafs(obj)),
            [("a", 1), ("b.c", 2), ("d[0]", 3), ("d[1]", 4)],
        )

    def test_leafs_scalar(self):
        self.assertEqual(list(serial.leafs(5)), [("", 5)])
