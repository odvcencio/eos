"""Check Mini answers against a tiny Python grammar without running worker code."""

import ast
import keyword
import re


def valid_job(name, value):
    return (
        type(value) is int
        and 0 <= value <= 1000
        and isinstance(name, str)
        and re.fullmatch(r"[a-z_][a-z_0-9]{0,63}", name) is not None
        and not keyword.iskeyword(name)
        and name != "__debug__"
    )


def _int_const(node, value):
    return (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and node.value == value
    )


def valid(role: str, text: str, name: str, value: int) -> bool:
    if role not in ("pine", "ash") or not valid_job(name, value):
        return False
    try:
        if not isinstance(text, str) or not text.isascii():
            return False
        if len(text) > 256:
            return False
        s = text.strip()
        if not s or len(s.splitlines()) != 1 or "#" in s or ";" in s or "`" in s:
            return False
        body = ast.parse(s).body
        if len(body) != 1:
            return False
        node = body[0]
        if role == "pine":
            return (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == name
                and _int_const(node.value, value)
            )
        return (
            isinstance(node, ast.Assert)
            and node.msg is None
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == name
            and len(node.test.ops) == 1
            and isinstance(node.test.ops[0], ast.Eq)
            and len(node.test.comparators) == 1
            and _int_const(node.test.comparators[0], value)
        )
    except (SyntaxError, ValueError):
        return False
