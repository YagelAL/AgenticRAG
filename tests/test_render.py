import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from render import esc, render  # noqa: E402


def test_code_untouched():
    t = "see ```a[0] <b>``` and `x[1]` but [y]"
    assert esc(t) == "see ```a[0] <b>``` and `x[1]` but \\[y\\]"


def test_markdown_link_neutralised():
    out = render("[x](http://evil)", [])
    assert out.startswith("\\[x\\]") and "`http://evil)`" in out


def test_key_linked_and_no_escaped_brackets():
    out = render("fix in [KAFKA-1] and KAFKA-2", ["KAFKA-1"])
    assert out == "fix in [KAFKA-1](https://issues.apache.org/jira/browse/KAFKA-1) and KAFKA-2"


def test_bare_www_link_neutralised():
    assert "`www.evil.com/x`" in render("see www.evil.com/x", [])
