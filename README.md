# medcoder

Medcoder extracts diagnoses and supporting evidence from medical notes, then traverses the ICD-10-CM hierarchy to select the most specific code supported by the note. It preserves warnings when the note does not provide enough detail.

## Usage

Clone the repo 

```bash
git clone https://github.com/MJ-02/Medcoder.git
```

Set `OPENAI_API_KEY` and `OPENAI_MODEL` in `.env`, then run:

```bash
uv sync
uv run python main.py "Patient has a Colles fracture of the right radius."
```

Or provide a note file:

```bash
uv run python main.py --note-file notes/note1.txt --output output/result.json
```

The JSON output includes extracted diagnoses, evidence, candidate codes, traversal warnings, audit records, logprobs, and an integrity hash.

## Testing

```bash
uv run pytest
```
