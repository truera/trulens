"""Tests for Method.of_method serialization of classmethods."""

from unittest import TestCase

from trulens.core.utils import pyschema


class _ClassWithClassmethod:
    @classmethod
    def cls_method(cls):
        return 42


class _OtherClassWithClassmethod:
    @classmethod
    def cls_method(cls):
        return 43


class TestMethodOfMethod(TestCase):
    def test_classmethod_uses_defining_class(self):
        ser = pyschema.FunctionOrMethod.of_callable(
            _ClassWithClassmethod.cls_method, loadable=False
        )

        self.assertIsInstance(ser, pyschema.Method)
        self.assertEqual(ser.obj.cls.name, "_ClassWithClassmethod")
        self.assertEqual(ser.obj.cls.module.module_name, __name__)

    def test_classmethods_of_different_classes_differ(self):
        ser_a = pyschema.FunctionOrMethod.of_callable(
            _ClassWithClassmethod.cls_method, loadable=False
        )
        ser_b = pyschema.FunctionOrMethod.of_callable(
            _OtherClassWithClassmethod.cls_method, loadable=False
        )

        self.assertNotEqual(ser_a.obj.cls, ser_b.obj.cls)
