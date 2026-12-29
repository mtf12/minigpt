"""Regression checks for reporting metrics across language streams."""
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate_model


def test_combined_language_metrics():
    # Each stream has one more input token than prediction targets.
    ar = dict(articles=1, characters=8, tokens=3, targets=2,
              loss=math.log(4), accuracy=0.5)
    en = dict(articles=2, characters=12, tokens=7, targets=6,
              loss=math.log(16), accuracy=1.0)
    both = evaluate_model.combine([ar, en])
    assert both["articles"] == 3
    assert both["characters"] == 20
    assert both["tokens"] == 10
    assert both["targets"] == 8
    # Two targets at 2 bits each plus six at 4 bits each.
    assert math.isclose(both["loss"], 3.5 * math.log(2))
    assert math.isclose(both["accuracy"], 7 / 8)
    assert math.isclose(both["perplexity"], 2 ** 3.5)
    assert math.isclose(both["bits_per_character"], 28 / 20)
