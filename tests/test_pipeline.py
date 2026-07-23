from pathlib import Path

from pipeline import MedcoderPipeline
from utils.audit import AuditTrail
from utils.icd_tree import IcdTree


class FakeLlm:
    model = "test-model"

    def __init__(self) -> None:
        self.events: list[str] = []

    def request_json(self, *, event: str, **_: object) -> dict:
        self.events.append(event)
        if event == "diagnosis_extraction":
            return {
                "diagnoses": [
                    {
                        "diagnosis": "Colles fracture on right forearm",
                        "evidence": "Colles fracture ... right forearm",
                    }
                ],
                "negated_mentions": ["pneumonia"],
            }
        if event == "category_matching":
            return {
                "top_candidates": [
                    {"code": "S52", "confidence": 0.95, "rationale": "Fracture of forearm."}
                ]
            }
        return {
            "selected_code": "S521",
            "confidence": 0.91,
            "rationale": "Colles fracture is a distal radius fracture.",
            "warning": None,
        }


def test_pipeline_stops_at_ambiguous_detail(tmp_path: Path) -> None:
    source = tmp_path / "codes.txt"
    source.write_text(
        "S52101  Colles fracture of right radius, initial encounter\n"
        "S52102  Colles fracture of left radius, initial encounter\n",
        encoding="utf-8",
    )
    audit = AuditTrail()
    fake = FakeLlm()
    pipeline = MedcoderPipeline(IcdTree.from_file(source), fake, audit)

    result = pipeline.run("Patient has a Colles fracture of the radius.")

    diagnosis = result["diagnoses"][0]
    assert diagnosis["selected_code"] == "S521"
    assert diagnosis["warning_messages"]
    assert result["negated_mentions"] == ["pneumonia"]
    assert result["hash"]
    assert fake.events == [
        "diagnosis_extraction",
        "category_matching",
        "tree_traversal",
        "tree_traversal",
    ]
