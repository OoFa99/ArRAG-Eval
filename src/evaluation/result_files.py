"""Local JSON outputs and caches for experiment runners."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


OUTPUTS_DIR = Path("outputs")


def write_results(path: Path, results: list[dict]) -> None:
    """Publish a complete JSON file only after serialization succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            json.dump(results, temporary, indent=2, ensure_ascii=False)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def read_cached_results(path: Path) -> list[dict] | None:
    """Read the requested cache, falling back to the same filename at the root."""
    for candidate in (path, Path(path.name)):
        try:
            with candidate.open(encoding="utf-8") as stream:
                results = json.load(stream)
        except FileNotFoundError:
            continue

        print(f"Reusing cached outputs from {candidate}.")
        return results

    return None
