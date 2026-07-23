from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

from pipeline import build_pipeline
from utils.audit import AuditTrail, write_output


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_ICD_PATH = PROJECT_ROOT / "ICD-10-codes" / "icd10cm-codes-April-1-2026.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract diagnoses from a medical note and traverse ICD-10-CM candidates."
    )
    parser.add_argument("note", nargs="?", help="Medical note supplied directly as a CLI argument.")
    parser.add_argument("--note-file", type=Path, help="UTF-8 text file containing the medical note.")
    parser.add_argument("--icd-file", type=Path, default=DEFAULT_ICD_PATH)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "output" / "result.json")
    parser.add_argument("--model", help="OpenAI model override; defaults to OPENAI_MODEL or gpt-5.6-luna.")
    return parser.parse_args()


def read_note(args: argparse.Namespace) -> str:
    if args.note and args.note_file:
        raise ValueError("Provide either a positional note or --note-file, not both.")
    if args.note_file:
        note = args.note_file.read_text(encoding="utf-8")
    elif args.note:
        note = args.note
    else:
        raise ValueError("Provide a positional note or --note-file.")
    if not note.strip():
        raise ValueError("The medical note is empty.")
    return note.strip()


def main() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    args = parse_args()
    try:
        note = read_note(args)
        model = args.model or os.environ.get("OPENAI_MODEL", "gpt-5.6-luna")
        audit = AuditTrail()
        pipeline = build_pipeline(args.icd_file, model, audit)
        result = pipeline.run(note)
        write_output(result, args.output)
        print(f"Wrote audited result to {args.output}")
        return 0
    except Exception as exc:
        print(f"medcoder: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
