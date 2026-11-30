import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from eval import ci, leaky  # noqa: E402


def test_ci_empty_is_nan():
    assert all(math.isnan(x) for x in ci([], np.random.default_rng(0)))


def test_leaky_flags_key_and_identifier():
    t = {"summary": "poll", "description": "set max.poll.interval.ms higher"}
    assert leaky("what about KAFKA-1?", t)
    assert leaky("why does max.poll.interval.ms matter", t)
    assert not leaky("how do consumers avoid timeouts", t)


def test_leaky_digit_only_token_not_leaky():
    t = {"summary": "s", "description": "version 3 and 2.3.1 and 100 apply"}
    assert not leaky("how do I handle 3 consumers on 100 partitions", t)


def test_leaky_dotted_identifier_and_key():
    t = {"summary": "s", "description": "set max.poll.ms low"}
    assert leaky("why tune max.poll.ms", t)
    assert leaky("explain KAFKA-42", t)
