import re
from pathlib import Path

import cwta


def test_exported_names():
    assert set(cwta.__all__) == {
        "AnalysisResult",
        "__version__",
        "analyze",
        "analyze_template",
        "build_states",
        "weighted_logrank_test",
    }
    assert all(hasattr(cwta, name) for name in cwta.__all__)


def test_version_is_a_release_number():
    assert re.fullmatch(r"\d+\.\d+\.\d+", cwta.__version__)


def test_citation_matches_version():
    citation = (Path(__file__).parents[1] / "CITATION.cff").read_text(encoding="utf-8")
    assert f"\nversion: {cwta.__version__}\n" in citation
