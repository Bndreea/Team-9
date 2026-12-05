"""Store accepted nucleus boundaries in a shared SQLite archive."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import NamedTuple


OUTLINE_FILENAME = "nucleus_outlines.sqlite3"
PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTLINE_DB = PROJECT_DIR / "results" / OUTLINE_FILENAME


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


def save_outline(path, number, image_id, annotator, contours):
    """Save the exact accepted points before exporting the patch's feature row."""
    data = json.dumps([contour.tolist() for contour in contours], allow_nan=False)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "INSERT INTO outlines (number, image_id, annotator, contours) VALUES (?, ?, ?, ?)",
            (number, image_id, annotator, data),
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
