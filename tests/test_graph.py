import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from agent import LLM, LLMDown, build_graph  # noqa: E402

TICKETS = {f"KAFKA-{i}": {"key": f"KAFKA-{i}", "summary": f"summary {i}", "description": "d", "comments": []}
           for i in (1, 2, 3)}
DOCS = [{**t, "text": t["summary"]} for t in TICKETS.values()]


class StubLLM:
    def __init__(self, keep, down=False):
        self.keep, self.down = keep, down

    def json(self, system, user, schema, name):
        if self.down:
            raise LLMDown()
        return {"route": {"mode": "search", "key": "", "query": "q"}, "grade": {"keep": self.keep},
                "rewrite": {"query": "better"}}[name]

    def text(self, system, user):
        if self.down:
            raise LLMDown()
        return "Answer from [KAFKA-1] and [KAFKA-99]."


def run(llm, search=lambda q, k, c: DOCS):
    g = build_graph(llm, search, TICKETS)
    return g.invoke({"question": "why?", "component": None, "k": 5, "loops": 0, "trace": [], "llm_down": False},
                    config={"recursion_limit": 25})


def test_graph_happy_path_and_rewrite_loop():
    out = run(StubLLM([0, 1]))
    assert [t.split(":")[0] for t in out["trace"]] == ["route", "retrieve", "grade", "generate"]
    assert out["citations"] == ["KAFKA-1"]
    out = run(StubLLM([]))
    assert out["loops"] == 2 and out["answer"] == "No relevant tickets found."


def test_graph_llm_down_gives_retrieval_only():
    out = run(StubLLM([], down=True))
    assert out["llm_down"] and "KAFKA-1" in out["answer"] and out["citations"] == ["KAFKA-1", "KAFKA-2", "KAFKA-3"]


def test_empty_docs_rewrite_until_max_loops():
    out = run(StubLLM([0]), lambda q, k, c: [])
    assert out["loops"] == 2 and out["answer"] == "No relevant tickets found."


def test_llm_json_ignores_non_dict():
    llm = LLM()
    llm._chat = lambda *a, **k: "[1, 2]"
    assert llm.json("s", "u", {}, "n") == {}
    llm._chat = lambda *a, **k: 'x [1] {"keep": [0]}'
    assert llm.json("s", "u", {}, "n") == {"keep": [0]}
