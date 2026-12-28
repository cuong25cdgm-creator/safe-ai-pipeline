import json
from pathlib import Path

DEFAULT_LIBRARY_PATH = Path(__file__).resolve().parent.parent / "prompts" / "library.json"


def _load_library(library_path: str | Path | None = None) -> dict:
    path = Path(library_path) if library_path is not None else DEFAULT_LIBRARY_PATH
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_prompt(
    task: str,
    safe_input: str,
    version: str = "v1",
    use_before: bool = False,
    library_path: str | Path | None = None,
) -> dict:
    """Build a prompt from prompts/library.json using R/C/T templates (Step 3 - S7)."""
    if not isinstance(safe_input, str):
        raise ValueError("safe_input must be a string.")

    norm_task = task.strip().lower() if isinstance(task, str) else ""
    library = _load_library(library_path)

    if norm_task not in library:
        raise ValueError(f"Unknown task '{task}'. Available: {', '.join(sorted(library.keys()))}.")

    entry = library[norm_task]
    prompt_id = entry["prompt_id"]

    if use_before:
        template = entry["before"]
        used_version = "before"
    else:
        versions = entry.get("versions", {})
        if version not in versions:
            raise ValueError(
                f"Unknown version '{version}' for task '{norm_task}'. "
                f"Available: {', '.join(sorted(versions.keys()))}."
            )
        template = versions[version]
        used_version = version

    prompt_text = template.replace("{{input}}", safe_input)
    return {
        "prompt_id": prompt_id,
        "version": used_version,
        "prompt_text": prompt_text,
    }
