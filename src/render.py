import re

from config import KEY_RE

CODE_RE = re.compile(r"(```.*?```|`[^`\n]*`)", re.S)
URL_RE = re.compile(r"((?:https?://|\bwww\.)\S+)", re.I)
CITE_RE = re.compile(r"\[(KAFKA-\d+)\]", re.I)


def outside_code(text, fn):
    return "".join(p if i % 2 else fn(p) for i, p in enumerate(CODE_RE.split(text)))


def _esc_plain(text):
    parts = URL_RE.split(text)
    return "".join(f"`{p}`" if i % 2 else re.sub(r"([\\\[\]<>])", r"\\\1", p) for i, p in enumerate(parts))


def esc(text):
    return outside_code(text, _esc_plain)


def link(key):
    return f"[{key}](https://issues.apache.org/jira/browse/{key})"


def render(answer, keys):
    def link_keys(text):
        return KEY_RE.sub(lambda m: link(m.group(0).upper()) if m.group(0).upper() in keys else m.group(0), text)

    unbracket = lambda t: CITE_RE.sub(lambda m: m.group(1) if m.group(1).upper() in keys else m.group(0), t)
    return outside_code(outside_code(answer, lambda t: _esc_plain(unbracket(t))), link_keys)
