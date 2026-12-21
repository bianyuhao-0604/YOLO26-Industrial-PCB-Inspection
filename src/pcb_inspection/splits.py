"""Source identity checks before samples are partitioned into tiles."""

from collections.abc import Iterable
from hashlib import file_digest
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def check_source_splits(splits: dict[str, Iterable[Path]]) -> None:
    """Reject cross-split aliases by file identity and exact file content."""
    owners: dict[str, tuple[str, Path]] = {}
    for split, paths in splits.items():
        for path in paths:
            with path.open("rb") as handle:
                digest = file_digest(handle, "sha256").hexdigest()
            for key in (f"path:{path.resolve()}", f"sha256:{digest}"):
                owner = owners.setdefault(key, (split, path))
                if owner[0] != split:
                    raise ValueError(
                        f"Source crosses splits {owner[0]}/{split}: {owner[1]}, {path}"
                    )


def image_paths(folder: Path) -> list[Path]:
    """List supported images without processing their pixels."""
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
