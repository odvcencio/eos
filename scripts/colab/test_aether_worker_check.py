import unittest
from aether_worker_check import valid


class TestAetherWorkerCheck(unittest.TestCase):
    def ok(self, cases):
        for a in cases:
            with self.subTest(args=a):
                self.assertIs(valid(*a), True)

    def bad(self, cases):
        for a in cases:
            with self.subTest(args=a):
                self.assertIs(valid(*a), False)

    def test_accepts(self):
        self.ok(
            [
                ("pine", "x = 42", "x", 42),
                ("pine", "x=0", "x", 0),
                ("pine", "_a1 = 1000", "_a1", 1000),
                ("pine", "a_ = 7", "a_", 7),
                ("pine", "\nx = 42\n", "x", 42),
                ("pine", "x\t=\t42", "x", 42),
                ("ash", "assert x == 42", "x", 42),
                ("ash", "assert x==0", "x", 0),
                ("ash", "assert _a1 == 1000", "_a1", 1000),
                ("ash", "\nassert x == 42\n", "x", 42),
            ]
        )

    def test_pine_rejects(self):
        self.bad(
            [
                ("pine", "y = 42", "x", 42),
                ("pine", "x = 43", "x", 42),
                ("pine", "x = 42.0", "x", 42),
                ("pine", "x = True", "x", 1),
                ("pine", "x = False", "x", 0),
                ("pine", "x = '42'", "x", 42),
                ("pine", "x = 40 + 2", "x", 42),
                ("pine", "x = +42", "x", 42),
                ("pine", "x = int('42')", "x", 42),
                ("pine", "x == 42", "x", 42),
                ("pine", "assert x == 42", "x", 42),
                ("pine", "x += 42", "x", 42),
                ("pine", "x: int = 42", "x", 42),
                ("pine", "x = y = 42", "x", 42),
                ("pine", "y = x = 42", "x", 42),
                ("pine", "(x, y) = (42, 1)", "x", 42),
                ("pine", "(x := 42)", "x", 42),
                ("pine", "x = 1/0", "x", 0),
                ("pine", "42", "x", 42),
                ("pine", "x.q = 42", "x", 42),
            ]
        )

    def test_ash_rejects(self):
        self.bad(
            [
                ("ash", "x = 42", "x", 42),
                ("ash", "assert 42 == x", "x", 42),
                ("ash", "assert x == 42, 'ok'", "x", 42),
                ("ash", "assert x != 42", "x", 42),
                ("ash", "assert x < 43", "x", 42),
                ("ash", "assert x == 42 == x", "x", 42),
                ("ash", "assert x == 42 and x == 42", "x", 42),
                ("ash", "assert not x == 43", "x", 42),
                ("ash", "assert x is 42", "x", 42),
                ("ash", "assert y == 42", "x", 42),
                ("ash", "assert x == 43", "x", 42),
                ("ash", "assert x == 42.0", "x", 42),
                ("ash", "assert x == True", "x", 1),
                ("ash", "assert x == 40 + 2", "x", 42),
                ("ash", "assert x == +42", "x", 42),
                ("ash", "x == 42", "x", 42),
                ("ash", "assert x", "x", 42),
                ("ash", "assert x == 42;", "x", 42),
            ]
        )

    def test_text_rejects(self):
        self.bad(
            [
                ("pine", "", "x", 42),
                ("pine", "   \n ", "x", 42),
                ("pine", "x = 42 # c", "x", 42),
                ("pine", "# c\nx = 42", "x", 42),
                ("pine", "x = 42;", "x", 42),
                ("pine", "x = 42\ny = 42", "x", 42),
                ("pine", "x = 42\r\ny = 42", "x", 42),
                ("ash", "assert x == 42\nassert x == 42", "x", 42),
                ("pine", "```python\nx = 42\n```", "x", 42),
                ("pine", "x = ", "x", 42),
                ("pine", "x = 08", "x", 8),
                ("ash", "assert x ==", "x", 42),
                ("pine", "x = 42 # caf\u00e9", "x", 42),
                ("pine", "\u00e9x = 42", "\u00e9x", 42),
                ("pine", "x\u00a0= 42", "x", 42),
                ("pine", None, "x", 42),
                ("pine", b"x = 42", "x", 42),
                ("ash", 42, "x", 42),
            ]
        )

    def test_bad_role_name_value(self):
        self.bad(
            [
                ("PINE", "x = 42", "x", 42),
                ("Ash", "assert x == 42", "x", 42),
                ("", "x = 42", "x", 42),
                ("pine ", "x = 42", "x", 42),
                (None, "x = 42", "x", 42),
                (123, "x = 42", "x", 42),
                ("pine", "X = 42", "X", 42),
                ("pine", "xY = 42", "xY", 42),
                ("pine", "x = 42", "1x", 42),
                ("pine", "x = 42", "", 42),
                ("pine", "x = 42", "x-y", 42),
                ("pine", "x = 42", "class", 42),
                ("pine", "x = 42", None, 42),
                ("pine", "x = 42", b"x", 42),
                ("pine", "x = 42", "x ", 42),
                ("pine", "x = 1001", "x", 1001),
                ("pine", "x = 42", "x", -1),
                ("pine", "x = 1", "x", True),
                ("pine", "x = 0", "x", False),
                ("pine", "x = 42", "x", 42.0),
                ("pine", "x = 42", "x", "42"),
                ("pine", "x = 42", "x", None),
            ]
        )

    def test_size_limit(self):
        ok256 = "x = " + " " * (256 - len("x = 42")) + "42"
        bad257 = "x = " + " " * (257 - len("x = 42")) + "42"
        self.assertIs(valid("pine", ok256, "x", 42), True)
        self.assertIs(valid("pine", bad257, "x", 42), False)
        self.assertIs(
            valid(
                "ash",
                "assert x == " + " " * (257 - len("assert x == 42")) + "42",
                "x",
                42,
            ),
            False,
        )
