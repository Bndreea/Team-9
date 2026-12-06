"""Store accepted nucleus boundaries in a SQLite archive per annotator."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import NamedTuple


TEAM = ("Andreea", "Seb", "Ehsan", "Olivia")
LEGACY_OUTLINE_FILENAME = "nucleus_outlines.sqlite3"
PROJECT_DIR = Path(__file__).resolve().parents[1]


def team_archive_paths(directory):
    """Return the database path belonging to each team member."""
    return {name: directory / f"{name}_nucleus_outlines.sqlite3" for name in TEAM}


class SavedOutline(NamedTuple):
    image_id: str
    annotator: str
    contours: list


def initialize(path):
    """Create the archive with a unique index on each patch identifier."""
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS outlines (
                number INTEGER PRIMARY KEY,
                image_id TEXT NOT NULL UNIQUE,
                annotator TEXT NOT NULL,
                contours TEXT NOT NULL
            )
        """)


def open_read_only(path):
    """Open the archive for reading without creating a file."""
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def archived_numbers(path):
    """Return the image numbers with accepted contours in the archive."""
    with closing(open_read_only(path)) as connection:
        return {number for number, in connection.execute("SELECT number FROM outlines")}


def team_archived_numbers(archives):
    """Collect saved image numbers and detect overlapping assignments."""
    owners = {}
    for name, path in archives.items():
        for number in archived_numbers(path):
            if number in owners:
                raise ValueError(f"Image {number} is archived by both {owners[number]} and {name}.")
            owners[number] = name
    return set(owners)


def iter_outlines(path):
    """Yield the saved contours and annotator for each image in numeric order."""
    with closing(open_read_only(path)) as connection:
        for number, image_id, annotator, contours in connection.execute(
            "SELECT number, image_id, annotator, contours FROM outlines ORDER BY number"
        ):
            yield number, SavedOutline(image_id, annotator, json.loads(contours))


def load_outline(path, number):
    """Read the accepted boundaries for one image without modifying the archive."""
    with closing(open_read_only(path)) as connection:
        row = connection.execute(
            "SELECT image_id, annotator, contours FROM outlines WHERE number = ?",
            (number,),
        ).fetchone()
    if row is None:
        return None
    image_id, annotator, contours = row
    return SavedOutline(image_id, annotator, json.loads(contours))


def load_team_outline(archives, number):
    """Find a patch in any available team archive."""
    found = None
    for name, path in archives.items():
        if not path.is_file():
            continue
        stored = load_outline(path, number)
        if stored is not None:
            if stored.annotator != name:
                raise ValueError(f"Image {number} belongs to {stored.annotator}, but is in {path.name}.")
            if found is not None:
                raise ValueError(f"Image {number} is archived by both {found.annotator} and {name}.")
            found = stored
    return found


def prepare_team_archives(directory):
    """Set up each archive and migrate the retired shared database by annotator."""
    archives = team_archive_paths(directory)
    for path in archives.values():
        initialize(path)
    legacy = directory / LEGACY_OUTLINE_FILENAME
    if not legacy.exists():
        return archives

    transfers = []
    for number, stored in iter_outlines(legacy):
        if stored.annotator not in archives:
            raise ValueError(f"Unknown annotator {stored.annotator!r} for image {number} in {legacy.name}.")
        existing = load_team_outline(archives, number)
        if existing is None:
            transfers.append((number, stored))
        elif existing.image_id != stored.image_id or existing.annotator != stored.annotator:
            raise ValueError(f"Image {number} disagrees between {legacy.name} and the team archives.")
    for number, stored in transfers:
        insert_outline(archives[stored.annotator], number, stored)
        if load_outline(archives[stored.annotator], number) != stored:
            raise ValueError(f"Could not verify the migrated outline for image {number}.")
    legacy.unlink()
    return archives


def save_outline(path, number, image_id, annotator, contours):
    """Save the exact accepted points before exporting the patch's feature row."""
    insert_outline(path, number, SavedOutline(image_id, annotator, [contour.tolist() for contour in contours]))


def insert_outline(path, number, outline):
    """Insert an outline whose points are standard Python lists."""
    data = json.dumps(outline.contours, allow_nan=False)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "INSERT INTO outlines (number, image_id, annotator, contours) VALUES (?, ?, ?, ?)",
            (number, outline.image_id, outline.annotator, data),
        )


def replace_outline(path, number, image_id, contours):
    """Replace the coordinates of an existing archive entry."""
    data = json.dumps([contour.tolist() for contour in contours], allow_nan=False)
    with closing(sqlite3.connect(path)) as connection, connection:
        changed = connection.execute(
            "UPDATE outlines SET contours = ? WHERE number = ? AND image_id = ?",
            (data, number, image_id),
        )
        if changed.rowcount != 1:
            raise ValueError(f"No matching archive entry for image {number}.")
