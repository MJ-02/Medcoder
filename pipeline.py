from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from utils.audit import AuditTrail, integrity_hash, json_safe
from utils.icd_tree import IcdTree
from utils.openai_client import ChatCompletionsJsonClient


EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "diagnoses": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "diagnosis": {"type": "string"},
                    "evidence": {"type": "string"},
                },
                "required": ["diagnosis", "evidence"],
            },
        },
        "negated_mentions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["diagnoses", "negated_mentions"],
}

CATEGORY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "top_candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "code": {"type": "string"},
                    "confidence": {"type": "number"},
                    "rationale": {"type": "string"},
                },
                "required": ["code", "confidence", "rationale"],
            },
        }
    },
    "required": ["top_candidates"],
}

TRAVERSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "selected_code": {"type": ["string", "null"]},
        "confidence": {"type": ["number", "null"]},
        "rationale": {"type": "string"},
        "warning": {"type": ["string", "null"]},
    },
    "required": ["selected_code", "confidence", "rationale", "warning"],
}


@dataclass
class MedcoderPipeline:
    tree: IcdTree
    llm: ChatCompletionsJsonClient
    audit: AuditTrail
    max_candidates: int = 3

    def run(self, note: str) -> dict[str, Any]:
        extraction = self.llm.request_json(
            event="diagnosis_extraction",
            instructions=(
                "You extract diagnoses from medical notes. Return only diagnoses supported by the note. "
                "Do not infer missing laterality, acuity, encounter type, severity, or complications. "
                "Do not return negated, hypothetical, or family-history-only findings as diagnoses. "
                "For every diagnosis, quote the smallest exact evidence span that supports it."
            ),
            prompt=f"Medical note:\n{note}",
            schema_name="diagnosis_extraction",
            schema=EXTRACTION_SCHEMA,
        )
        diagnoses = extraction.get("diagnoses", [])
        negated_mentions = extraction.get("negated_mentions", [])

        results: list[dict[str, Any]] = []
        for diagnosis in diagnoses:
            results.append(self._code_diagnosis(diagnosis))

        payload: dict[str, Any] = {
            "note": note,
            "diagnoses": results,
            "negated_mentions": negated_mentions,
            "model": self.llm.model,
            "configuration": {
                "endpoint": "OpenAI Chat Completions API",
                "reasoning_effort": "low",
                "temperature": 0.1,
                "logprobs": True,
                "top_logprobs": 5,
                "logprobs_available": True,
                "confidence_source": "mean token probability of each structured response",
            },
            "audit_trail": self.audit.as_dict(),
        }
        payload["hash"] = integrity_hash(payload)
        return json_safe(payload)

    def _code_diagnosis(self, diagnosis: dict[str, Any]) -> dict[str, Any]:
        text = str(diagnosis["diagnosis"])
        evidence = str(diagnosis["evidence"])
        warnings: list[str] = []
        categories = self.tree.category_options()
        category_response = self.llm.request_json(
            event="category_matching",
            instructions=(
                "Choose up to three best ICD-10-CM category prefixes for the diagnosis. "
                "Rank them from best to worst. Only use codes from the supplied candidate list. "
                "Do not choose a more specific code yet."
            ),
            prompt=json.dumps(
                {
                    "diagnosis": text,
                    "evidence": evidence,
                    "candidate_categories": self.tree.candidate_context(categories),
                },
                ensure_ascii=False,
            ),
            schema_name="category_matching",
            schema=CATEGORY_SCHEMA,
        )
        requested_categories = category_response.get("top_candidates", [])[: self.max_candidates]
        valid_categories = [
            item
            for item in requested_categories
            if isinstance(item, dict) and self.tree.get_node(str(item.get("code", ""))) in categories
        ]
        if not valid_categories:
            warnings.append("The model did not select a valid top-level category.")
            return self._diagnosis_result(text, evidence, [], None, warnings)

        selected_category = str(valid_categories[0]["code"])
        current = self.tree.get_node(selected_category)
        assert current is not None
        category_logprob_confidence = getattr(self.llm, "last_logprob_confidence", None)
        path: list[dict[str, Any]] = [
            {
                "code": current.code,
                "description": current.description,
                "confidence": (
                    category_logprob_confidence
                    if category_logprob_confidence is not None
                    else valid_categories[0].get("confidence")
                ),
                "confidence_source": (
                    "mean token probability"
                    if category_logprob_confidence is not None
                    else "model-reported fallback"
                ),
            }
        ]

        while current.children:
            children = current.child_list()
            response = self.llm.request_json(
                event="tree_traversal",
                instructions=(
                    "Traverse one ICD-10-CM level. Select one child only when the note explicitly supports "
                    "that detail. If the note is ambiguous or lacks the detail, select null and provide a "
                    "warning asking for clarification. Never assume unspecified laterality, severity, acuity, "
                    "encounter type, or complication."
                ),
                prompt=json.dumps(
                    {
                        "diagnosis": text,
                        "evidence": evidence,
                        "current_node": {
                            "code": current.code,
                            "description": current.description,
                        },
                        "candidate_children": self.tree.candidate_context(children),
                    },
                    ensure_ascii=False,
                ),
                schema_name="tree_traversal",
                schema=TRAVERSAL_SCHEMA,
            )
            selected_code = response.get("selected_code")
            child = next((candidate for candidate in children if candidate.code == selected_code), None)
            if child is None:
                warning = response.get("warning") or (
                    f"Traversal stopped at {current.code}: the note does not support a unique next detail."
                )
                warnings.append(str(warning))
                break
            confidence = response.get("confidence")
            traversal_logprob_confidence = getattr(self.llm, "last_logprob_confidence", None)
            path.append(
                {
                    "code": child.code,
                    "description": child.description,
                    "confidence": (
                        traversal_logprob_confidence
                        if traversal_logprob_confidence is not None
                        else confidence
                    ),
                    "confidence_source": (
                        "mean token probability"
                        if traversal_logprob_confidence is not None
                        else "model-reported fallback"
                    ),
                    "rationale": response.get("rationale", ""),
                }
            )
            current = child

        if current.children and not warnings:
            warnings.append(f"Traversal stopped at {current.code} because the next detail was not selected.")
        return self._diagnosis_result(
            text,
            evidence,
            [
                {
                    "code": item["code"],
                    "confidence": (
                        category_logprob_confidence
                        if category_logprob_confidence is not None
                        else item.get("confidence")
                    ),
                    "rationale": next(
                        (candidate.get("rationale", "") for candidate in valid_categories if candidate.get("code") == item["code"]),
                        "",
                    ),
                }
                for item in valid_categories
            ],
            current.code,
            warnings,
            path,
        )

    @staticmethod
    def _diagnosis_result(
        diagnosis: str,
        evidence: str,
        top_3_codes: list[dict[str, Any]],
        final_code: str | None,
        warnings: list[str],
        path: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return {
            "diagnosis": diagnosis,
            "evidence": evidence,
            "top_3_codes": top_3_codes,
            "selected_code": final_code,
            "warning_messages": warnings,
            "traversal_path": path or [],
        }


def build_pipeline(icd_path: Path, model: str, audit: AuditTrail | None = None) -> MedcoderPipeline:
    audit = audit or AuditTrail()
    tree = IcdTree.from_file(icd_path)
    return MedcoderPipeline(tree=tree, llm=ChatCompletionsJsonClient(model=model, audit=audit), audit=audit)
