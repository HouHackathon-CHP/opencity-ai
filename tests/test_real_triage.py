# SPDX-FileCopyrightText: 2026 HouHackathon-CHP
# SPDX-License-Identifier: Apache-2.0
"""Schema and tensor checks only. The fixtures are never used for training."""

from pathlib import Path
import runpy

import pytest


TRAINER = runpy.run_path(str(Path(__file__).resolve().parents[1] / "training/train_real_triage.py"))


def manifest():
    rows, pairs = [], []
    for split in TRAINER["SPLITS"]:
        ids = []
        for i, category in enumerate(TRAINER["CATEGORIES"]):
            key = f"fixture-{split}-{i}"
            ids.append(key)
            rows.append({"id": key, "source_id": "validator", "source_record_ref": key,
                         "incident_id": f"{split}-{i // 2}", "split": split, "text": key,
                         "category": category, "category_review_ref": "shape-only",
                         "urgency": TRAINER["URGENCY"][i % 3], "urgency_review_ref": "shape-only"})
        for j, verdict in ((1, True), (2, False)):
            pairs.append({"left_id": ids[0], "right_id": ids[j], "duplicate": verdict, "review_ref": "shape-only"})
    return {"schema_version": 2, "sources": [{"id": "validator", "provenance_ref": "shape-only",
            "training_permission_ref": "shape-only", "privacy_review_ref": "shape-only"}],
            "reports": rows, "pairs": pairs}


def test_reviewed_three_task_contract():
    data = manifest()
    # A report can have a reviewed category before its urgency decision.
    data["reports"][-1]["urgency"] = None
    counts = TRAINER["label_counts"](TRAINER["validate"](data))
    assert list(counts["train"]["category"]) == sorted(TRAINER["CATEGORIES"])
    assert set(counts["train"]["category"].values()) == {1}
    assert counts["test"]["urgency"] == {"low": 4, "normal": 4, "high": 3}
    assert counts["test"]["pairs"] == {"distinct": 1, "duplicate": 1}
    data["reports"][0].pop("category_review_ref")
    with pytest.raises(ValueError, match="category_review_ref"):
        TRAINER["validate"](data)


def test_both_reviewed_pair_verdicts_required():
    data = manifest()
    data["pairs"] = [pair for pair in data["pairs"] if pair["duplicate"]]
    with pytest.raises(ValueError, match="both duplicate verdicts"):
        TRAINER["validate"](data)


def test_legacy_and_cross_split_incidents_rejected():
    data = manifest()
    data["schema_version"] = 1
    with pytest.raises(ValueError, match="schema_version 2"):
        TRAINER["validate"](data)
    data["schema_version"] = 2
    data["reports"][-1]["incident_id"] = data["reports"][0]["incident_id"]
    with pytest.raises(ValueError, match="crosses splits"):
        TRAINER["validate"](data)


def test_three_output_shapes_and_symmetric_pair_scores():
    torch = pytest.importorskip("torch")
    model = TRAINER["build_heads"](8, 4)
    vectors = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    with torch.inference_mode():
        assert model(vectors, "category").shape == (4, 12)
        assert model(vectors, "urgency").shape == (4, 3)
        pairs = vectors.reshape(2, 2, 8)
        logits = model(pairs, "pairs")
        assert logits.shape == (2, 2)
        torch.testing.assert_close(logits, model(pairs.flip(1), "pairs"))
