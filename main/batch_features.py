"""Trace nuclei in breast FNA patches and export Wisconsin-style CSV rows."""

import argparse
import csv
import fcntl
import os
import random
import shutil
import sqlite3
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import sleep

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from nuclear_features import (
    FEATURES, image_colour_toggle, measure, refine_snake, summarize,
    trace_interactively, validate_outline,
)
from outline_store import (
    PROJECT_DIR, TEAM, iter_outlines, load_outline, load_team_outline, prepare_team_archives,
    replace_outline, save_outline, team_archived_numbers,
)


PATCH_LABELS = {
    "I": ("C1", "Insufficient"),
    "II": ("C2", "Benign"),
    "III": ("C3", "Atypical"),
    "IV": ("C4", "Suspicious for malignancy"),
    "V": ("C5", "Malignant"),
}
DIAGNOSES = {folder: label for folder, (label, _) in PATCH_LABELS.items()}
BINARY_DIAGNOSES = {"C2", "C5"}
STAIN_SUFFIXES = {"MGG": "M", "PAP": "P"}
STATISTICS = ("mean", "se", "worst")
COLUMNS = ["Number", "ID", "Diagnosis"] + [
    f"{feature}_{statistic}" for statistic in STATISTICS for feature in FEATURES
]
COMBINED_COLUMNS = COLUMNS[:3] + [
    f"{feature.replace(' ', '_')}{number}"
    for number in range(1, len(STATISTICS) + 1)
    for feature in FEATURES
]
RESULTS_DIR = PROJECT_DIR / "results"
LOGISTIC_MODEL_PATH = PROJECT_DIR / "ml_models" / "wdbc_logicstics_model.pkl"


def load_logistic_predictor(model_path, combined_path):
    """Use the same external-data scaling as the validation notebook."""
    if not model_path.is_file():
        return None
    try:
        import joblib
        import pandas as pd
        from sklearn.preprocessing import StandardScaler

        model = joblib.load(model_path)["model"]
        features = list(model.feature_names_in_)
        feature_map = dict(zip(COMBINED_COLUMNS[3:], COLUMNS[3:]))
        summary_keys = [feature_map[feature] for feature in features]
        if set(model.classes_) != {0, 1}:
            raise ValueError("Expected a binary model with classes 0 (benign) and 1 (malignant).")
        reference = pd.read_csv(combined_path)
        reference = reference.loc[reference["Diagnosis"].isin(BINARY_DIAGNOSES), features]
        reference = reference.loc[np.isfinite(reference.to_numpy(dtype=float)).all(axis=1)]
        if len(reference) < 2:
            raise ValueError("At least two complete C2/C5 reference rows are needed for scaling.")
        scaler = StandardScaler().fit(reference)
    except Exception as error:
        print(f"Logistic regression predictions unavailable: {error}", flush=True)
        return None

    def predict(summary):
        try:
            values = [summary[key] for key in summary_keys]
            if not np.isfinite(values).all():
                return ""
            row = pd.DataFrame([values], columns=features)
            scaled = pd.DataFrame(scaler.transform(row), columns=features)
            prediction = model.predict(scaled)[0]
        except (KeyError, TypeError, ValueError) as error:
            print(f"Could not predict this patch: {error}", flush=True)
            return ""
        label = {0: "B (Benign)", 1: "M (Malignant)"}[prediction]
        return f"Logistic regression prediction: {label}"

    return predict


class Preview:
    def __init__(self, *, fullscreen):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.tracing = False
        self.figure, (self.image, self.values) = plt.subplots(
            1, 2, figsize=(14, 8), gridspec_kw={"width_ratios": (3, 2)},
        )
        if not self.figure.canvas.required_interactive_framework:
            backend = plt.get_backend()
            plt.close(self.figure)
            raise ValueError(
                f"Matplotlib backend {backend!r} cannot open a desktop window. "
                "Run in a desktop terminal with an interactive backend "
                "(for example, MPLBACKEND=MacOSX on macOS)."
            )
        self.figure.canvas.manager.set_window_title("Breast FNA feature extraction")
        self.figure.subplots_adjust(left=0.025, right=0.975, bottom=0.065, top=0.88, wspace=0.06)
        self.image.set_axes_locator(self.image_bounds)
        self.image.set_anchor("W")
        self.advance_text = self.figure.text(
            0.975, 0.025, "", ha="right", va="bottom", fontsize=12,
        )
        self.image.set_axis_off()
        self.values.set_axis_off()
        self.image.set_title("Processing first patch…")
        self.values.set_title("Feature values appear after extraction")
        plt.show(block=False)
        if fullscreen:
            self.figure.canvas.manager.full_screen_toggle()
        plt.pause(0.15)

    def image_bounds(self, axes, renderer):
        from matplotlib.transforms import Bbox

        if self.tracing:
            return Bbox.from_extents(0, 0, 1, 1)

        # Reserve space for the current title and give the rest to the image.
        width, height = self.figure.bbox.size
        border = renderer.points_to_pixels(10)
        title_height = axes.title.get_window_extent(renderer).height
        title_pad = renderer.points_to_pixels(self.plt.rcParams["axes.titlepad"])
        table_left = self.values.get_position(original=True).x0
        return Bbox.from_extents(
            border / width,
            border / height,
            table_left - border / width,
            1 - (border + title_pad + title_height) / height,
        )

    def open(self):
        return self.plt.fignum_exists(self.figure.number)

    def trace(self, gray, refine, title, *, rgb=None):
        self.tracing = True
        self.image.set_anchor("C")
        self.values.set_visible(False)
        self.advance_text.set_text("")
        return trace_interactively(
            gray, refine, window_title=title, minimum_outlines=3,
            axes=self.image, report_status=lambda text: print(text, flush=True), rgb=rgb,
        )

    def show(self, rgb, contours, summary, title, status, *, advance_prompt, editable=False):
        if not self.open():
            return False
        self.tracing = False
        self.image.set_anchor("W")
        self.values.set_visible(True)
        self.image.clear()
        self.values.clear()
        self.image.set_axis_off()
        self.values.set_axis_off()
        self.figure.canvas.manager.set_window_title(f"Patch · {title}")
        self.image.set_title(title, fontsize=9)
        self.advance_text.set_text(advance_prompt)
        self.values.set_title(status, fontsize=10, wrap=True)
        if rgb is not None:
            self.image.imshow(rgb, aspect="equal")
        for points in contours:
            closed = np.vstack((points, points[0]))
            self.image.plot(*closed.T, color="lime", linewidth=0.8)
        if summary:
            cells = [
                [feature] + [f"{summary[f'{feature}_{name}']:.6g}" for name in STATISTICS]
                for feature in FEATURES
            ]
            table = self.values.table(
                cellText=cells, colLabels=["Feature", "Mean", "SE", "Worst"],
                cellLoc="right", colWidths=[0.35, 0.2, 0.2, 0.2], loc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1, 1.5)
        if not editable:
            return self.wait_for_enter()
        from matplotlib.widgets import Button

        button_axes = self.figure.add_axes([0.78, 0.10, 0.17, 0.05])
        button = Button(button_axes, "Edit outlines")
        try:
            return self.wait_for_enter(button)
        finally:
            button.disconnect_events()
            button_axes.remove()

    def wait_for_enter(self, edit_button=None):
        canvas = self.figure.canvas
        edit = False

        def begin_edit(_):
            nonlocal edit
            edit = True
            canvas.stop_event_loop()

        def advance(event):
            if event.key == "enter":
                canvas.stop_event_loop()

        key_handler = canvas.mpl_connect("key_press_event", advance)
        close_handler = canvas.mpl_connect("close_event", lambda _: canvas.stop_event_loop())
        edit_handler = edit_button.on_clicked(begin_edit) if edit_button else None
        try:
            canvas.draw_idle()
            canvas.start_event_loop(0)
        finally:
            canvas.mpl_disconnect(key_handler)
            canvas.mpl_disconnect(close_handler)
            if edit_handler is not None:
                edit_button.disconnect(edit_handler)
        return edit

    def edit_contours(self, rgb, gray, contours, title, *, prediction=""):
        """Let the user move, add, or delete outlines before validating and saving."""
        from matplotlib.widgets import Button

        canvas = self.figure.canvas
        canvas.manager.set_window_title(f"Edit outlines · {title}")
        self.image.clear()
        self.values.clear()
        self.image.set_axis_off()
        self.values.set_axis_off()
        self.image.set_title("\n".join(filter(None, (title, prediction))), fontsize=9)
        displayed = self.image.imshow(rgb, cmap="gray", vmin=0, vmax=255, aspect="equal")
        self.advance_text.set_text("")
        edit_instructions = "Click a green point to select its outline.\nDrag the point to adjust the shape."
        draw_instructions = (
            "Click around a nucleus, then press Enter to add it.\n"
            "Right-click to undo the last point.\n"
            "Click Finish outline to leave drawing mode."
        )
        instructions = self.values.text(
            0.05, 0.65, edit_instructions,
            transform=self.values.transAxes, wrap=True,
        )
        edited = []
        lines = []
        draft = None
        draft_line, = self.image.plot([], [], color="red", linestyle="None", marker="+", markersize=6)
        selected = None
        dragging = None
        result = None
        limit = np.array(gray.shape[::-1]) - 1

        def add_contour(contour):
            points = np.array(contour, dtype=float, copy=True)
            edited.append(points)
            closed = np.vstack((points, points[0]))
            line, = self.image.plot(*closed.T, color="lime", linewidth=0.8, marker=".", markersize=4)
            lines.append(line)

        for contour in contours:
            add_contour(contour)

        def highlight(index):
            nonlocal selected
            if selected is not None:
                lines[selected].set_color("lime")
            selected = index
            if selected is not None:
                lines[selected].set_color("yellow")
            canvas.draw_idle()

        def select(event):
            nonlocal dragging
            if event.inaxes is not self.image:
                return
            if draft is not None:
                if event.button == 1:
                    draft.append(np.clip([event.xdata, event.ydata], 0, limit))
                elif event.button == 3 and draft:
                    draft.pop()
                draft_line.set_data(*np.asarray(draft).reshape(-1, 2).T)
                canvas.draw_idle()
                return
            if event.button != 1 or not edited:
                return
            distances = [
                np.linalg.norm(self.image.transData.transform(points) - [event.x, event.y], axis=1)
                for points in edited
            ]
            outline = int(np.argmin([distance.min() for distance in distances]))
            vertex = int(np.argmin(distances[outline]))
            if distances[outline][vertex] <= 12:
                dragging = outline, vertex
                highlight(outline)
            else:
                highlight(None)

        def move(event):
            if dragging is None or event.inaxes is not self.image:
                return
            outline, vertex = dragging
            points = edited[outline]
            points[vertex] = np.clip([event.xdata, event.ydata], 0, limit)
            lines[outline].set_data(*np.vstack((points, points[0])).T)
            canvas.draw_idle()

        def release(_):
            nonlocal dragging
            dragging = None

        def clear_draft(message):
            draft.clear()
            draft_line.set_data([], [])
            instructions.set_text(message)
            canvas.draw_idle()

        def stop_drawing():
            nonlocal draft
            draft = None
            add_button.label.set_text("Add outline")
            delete_button.label.set_text("Delete outline")
            instructions.set_text(edit_instructions)
            canvas.draw_idle()

        def finish_outline():
            if len(draft) < 3:
                instructions.set_text("Click at least three points, then finish the outline.")
                canvas.draw_idle()
                return False
            message = "Outline added."
            try:
                points = refine_snake(gray, draft)
                measure(gray, points)
            except ValueError:
                try:
                    points = validate_outline(draft, gray.shape)
                    measure(gray, points)
                except ValueError as error:
                    instructions.set_text(f"{error}\nRight-click to remove a point or discard the draft.")
                    canvas.draw_idle()
                    return False
                message = "Refinement failed. Review the hand-drawn outline before saving."
            add_contour(points)
            clear_draft(f"{message}\n{draw_instructions}")
            return True

        def start_or_finish(_):
            nonlocal draft, dragging
            if draft is not None:
                if not draft or finish_outline():
                    stop_drawing()
                return
            draft = []
            dragging = None
            highlight(None)
            add_button.label.set_text("Finish outline")
            delete_button.label.set_text("Discard draft")
            instructions.set_text(draw_instructions)
            canvas.draw_idle()

        def delete_or_discard(_):
            nonlocal selected, dragging
            if draft is not None:
                clear_draft(draw_instructions)
            elif selected is not None:
                lines.pop(selected).remove()
                edited.pop(selected)
                selected = None
                dragging = None
                instructions.set_text(f"Outline deleted. {len(edited)} nuclei in this patch.")
            else:
                instructions.set_text("Click a green point to select the outline to delete.")
            canvas.draw_idle()

        def drawing_key(event):
            if draft is not None and event.key == "enter":
                finish_outline()
            elif draft is not None and event.key == "escape":
                clear_draft(draw_instructions)

        def save(_):
            nonlocal result
            if draft is not None:
                instructions.set_text("Click Finish outline to leave drawing mode before saving.")
                canvas.draw_idle()
                return
            try:
                summary = summarize([measure(gray, contour) for contour in edited])
            except ValueError as error:
                instructions.set_text(f"{error}\nAdjust the outline before saving.")
                canvas.draw_idle()
                return
            result = edited, summary
            canvas.stop_event_loop()

        buttons = []
        for x, y, label, callback in [
            (0.63, 0.38, "Add outline", start_or_finish),
            (0.82, 0.38, "Delete outline", delete_or_discard),
            (0.63, 0.30, "Save changes", save),
            (0.82, 0.30, "Cancel", lambda _: canvas.stop_event_loop()),
        ]:
            axes = self.figure.add_axes([x, y, 0.15, 0.055])
            button = Button(axes, label)
            buttons.append((axes, button, button.on_clicked(callback)))
        add_button, delete_button = buttons[0][1], buttons[1][1]
        handlers = [
            canvas.mpl_connect("button_press_event", select),
            canvas.mpl_connect("motion_notify_event", move),
            canvas.mpl_connect("button_release_event", release),
            canvas.mpl_connect("key_press_event", drawing_key),
            canvas.mpl_connect("close_event", lambda _: canvas.stop_event_loop()),
        ]
        try:
            with image_colour_toggle(displayed, gray, rgb):
                canvas.draw_idle()
                canvas.start_event_loop(0)
        finally:
            for handler in handlers:
                canvas.mpl_disconnect(handler)
            for axes, button, handler in buttons:
                button.disconnect(handler)
                button.disconnect_events()
                axes.remove()
        return result


@contextmanager
def lock_results(directory):
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def create_team_files(directory):
    paths = {name: directory / f"{name}.csv" for name in TEAM}
    with lock_results(directory):
        for path in paths.values():
            with path.open("a+", newline="", encoding="utf-8") as output:
                if output.tell() == 0:
                    csv.writer(output).writerow(COLUMNS)
    return paths


def feature_rows(path, image_numbers):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"Unexpected feature CSV header in {path}.")
        for row in reader:
            if None in row or None in row.values() or not row["ID"]:
                raise ValueError(f"Incomplete feature row at line {reader.line_num} in {path}.")
            number = image_numbers.get(row["ID"])
            if number is None or row["Number"] != str(number):
                raise ValueError(
                    f"Patch numbering disagrees with {path} at line {reader.line_num}. "
                    "Use the same complete patches folder for every team member."
                )
            yield row


def completed_numbers(paths, image_numbers):
    return {int(row["Number"]) for path in paths for row in feature_rows(path, image_numbers)}


def refresh_combined_csv(directory):
    """Rebuild the combined export while the caller holds the results lock."""
    with TemporaryDirectory(dir=directory, prefix=".combined-") as temporary:
        staged = Path(temporary) / "combined.csv"
        with staged.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(COMBINED_COLUMNS)
            for name in sorted(TEAM):
                path = directory / f"{name}.csv"
                with path.open(newline="", encoding="utf-8-sig") as source:
                    reader = csv.reader(source, strict=True)
                    if next(reader, None) != COLUMNS:
                        raise ValueError(f"Unexpected feature CSV header in {path}.")
                    for row in reader:
                        if not row:
                            continue
                        if len(row) != len(COLUMNS):
                            raise ValueError(f"Incomplete feature row at line {reader.line_num} in {path}.")
                        writer.writerow(row)
        staged.replace(directory / "combined.csv")


def watch_team_csvs(directory):
    paths = create_team_files(directory)
    previous = None
    last_error = None
    while True:
        try:
            with lock_results(directory):
                versions = [path.stat() for path in paths.values()]
                current = [(info.st_ino, info.st_size, info.st_mtime_ns) for info in versions]
                if current != previous or not (directory / "combined.csv").exists():
                    refresh_combined_csv(directory)
                    previous = current
            last_error = None
        except (OSError, ValueError, csv.Error) as error:
            if str(error) != last_error:
                print(f"Could not refresh combined.csv. {error}", flush=True)
                last_error = str(error)
        sleep(1)


def replace_feature_csvs(directory, updates):
    """Stage every updated CSV before replacing any of the team's files."""
    if not updates:
        return
    with TemporaryDirectory(dir=directory, prefix=".feature-csvs-") as temporary:
        for path, rows in updates.items():
            staged = Path(temporary) / path.name
            with staged.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            shutil.copymode(path, staged)
        for path in updates:
            (Path(temporary) / path.name).replace(path)


def update_diagnosis_labels(directory, paths, image_numbers):
    """Update older CSV labels using each saved patch ID's category folder."""
    updates = {}
    for path in paths:
        rows = list(feature_rows(path, image_numbers))
        changed = False
        for row in rows:
            diagnosis = DIAGNOSES.get(Path(row["ID"]).parent.name)
            if diagnosis is not None and row["Diagnosis"] != diagnosis:
                row["Diagnosis"] = diagnosis
                changed = True
        if changed:
            updates[path] = rows
    replace_feature_csvs(directory, updates)


def outlined_image_path(number, image_id):
    return RESULTS_DIR / "saved_outlines" / f"{number:04d}_{Path(image_id).stem}.png"


def draw_outlined_image(rgb, contours):
    """Draw accepted nuclear contours onto a full-resolution copy of the patch."""
    image = Image.fromarray(rgb)
    drawing = ImageDraw.Draw(image)
    for contour in contours:
        points = [tuple(point) for point in np.rint(contour).astype(int)]
        drawing.line(points + [points[0]], fill=(0, 255, 0), width=2)
    return image


def save_outlined_image(rgb, contours, number, image_id):
    destination = outlined_image_path(number, image_id)
    destination.parent.mkdir(parents=True, exist_ok=True)
    outlined = draw_outlined_image(rgb, contours)
    if destination.exists():
        with Image.open(destination) as existing:
            if np.array_equal(np.asarray(existing), np.asarray(outlined)):
                return destination

    temporary = NamedTemporaryFile(dir=destination.parent, suffix=".png", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            outlined.save(temporary, format="PNG")
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return destination


def save_outline_edit(archive, csv_path, image_numbers, stored, row, rgb, contours):
    """Replace the archived points and their image and feature exports for one patch."""
    number = row["Number"]
    destination = outlined_image_path(number, stored.image_id)
    with lock_results(archive.parent):
        if load_outline(archive, number) != stored:
            return False
        rows = [existing for existing in feature_rows(csv_path, image_numbers) if int(existing["Number"]) != number]
        rows.append(row)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=archive.parent, prefix=".outline-edit-") as work:
            staged_png = Path(work) / "outlined.png"
            staged_csv = Path(work) / "features.csv"
            draw_outlined_image(rgb, contours).save(staged_png)
            with staged_csv.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerows(sorted(rows, key=lambda existing: int(existing["Number"])))

            updates = [(staged_png, destination), (staged_csv, csv_path)]
            backups = {}
            for index, (staged, target) in enumerate(updates):
                if target.exists():
                    backup = Path(work) / f"original_{index}"
                    shutil.copy2(target, backup)
                    shutil.copymode(target, staged)
                    backups[target] = backup

            replaced = []
            try:
                for staged, target in updates:
                    staged.replace(target)
                    replaced.append(target)
                replace_outline(archive, number, stored.image_id, contours)
            except BaseException:
                for target in reversed(replaced):
                    if target in backups:
                        backups[target].replace(target)
                    else:
                        target.unlink(missing_ok=True)
                raise
        refresh_combined_csv(archive.parent)
    return True


def recalculate_features(directory, archives, paths, images, image_numbers):
    """Replace feature rows for archived patches while retaining older rows without contours."""
    with lock_results(directory):
        archived = team_archived_numbers(archives)
        if not archived:
            print(f"No saved outlines in {directory}.")
            return 0

        updated = {}
        changed = set()
        retained = 0
        for name, path in paths.items():
            rows = list(feature_rows(path, image_numbers))
            updated[name] = [row for row in rows if int(row["Number"]) not in archived]
            retained += len(updated[name])
            if len(rows) != len(updated[name]):
                changed.add(name)
        for name, archive in archives.items():
            for number, stored in iter_outlines(archive):
                if image_numbers.get(stored.image_id) != number or stored.annotator != name:
                    raise ValueError(f"Stored outline for image {number} does not match the patch or annotator.")
                path = images[number - 1]
                try:
                    with Image.open(path) as image:
                        gray = np.asarray(image.convert("L"), dtype=float)
                    summary = summarize([measure(gray, contour) for contour in stored.contours])
                except (OSError, ValueError) as error:
                    raise ValueError(f"Could not recalculate image {number} ({stored.image_id}). {error}") from error
                diagnosis = DIAGNOSES.get(path.parent.name, "")
                updated[name].append({"Number": number, "ID": stored.image_id, "Diagnosis": diagnosis, **summary})
                changed.add(name)

        replace_feature_csvs(directory, {
            paths[name]: sorted(updated[name], key=lambda row: int(row["Number"]))
            for name in sorted(changed)
        })
        refresh_combined_csv(directory)
    print(f"Recalculated {len(archived)} archived patches. Kept {retained} existing rows without saved outlines.")
    return 0


def format_ranges(numbers):
    ranges = []
    for number in sorted(numbers):
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ", ".join(str(start) if start == end else f"{start}–{end}" for start, end in ranges) or "None"


def ask_annotator(completed):
    print(f"Images already labelled: {format_ranges(completed)}", flush=True)
    names = {name.casefold(): name for name in TEAM}
    while True:
        name = names.get(input(f"Your name ({', '.join(TEAM)}): ").strip().casefold())
        if name is not None:
            return name
        print("Enter one of the four team names.")


def ask_stain():
    while True:
        selection = input("Stain (MGG or PAP), or press Enter for all: ").strip().upper()
        if not selection or selection in STAIN_SUFFIXES:
            return selection
        print("Enter MGG or PAP, or press Enter for all.")


def ask_saved_patches(available, image_count):
    """Select saved patches in numeric order, or return to batch labelling."""
    if not available:
        return None
    print(f"Saved outline images: {format_ranges(available)}", flush=True)
    while True:
        selection = input(
            "Enter a saved image number or range (e.g. 3 or 3-5), "
            "or press Enter to label your batch: "
        ).strip()
        if not selection:
            return None
        first, separator, last = selection.replace("–", "-").partition("-")
        try:
            start = int(first)
            end = int(last) if separator else start
        except ValueError:
            print("Enter one image number or an inclusive range such as 3-5.")
            continue
        if not 1 <= start <= end <= image_count:
            print(f"Choose image numbers from 1 to {image_count}, with the start first.")
            continue
        selected = sorted(number for number in available if start <= number <= end)
        if selected:
            return selected
        print("That selection contains no saved outlines.")


def assigned_batch(name, image_count):
    """Give each teammate a contiguous range of the existing image numbers."""
    position = TEAM.index(name)
    size, extra = divmod(image_count, len(TEAM))
    first = 1 + position * size + min(position, extra)
    return range(first, first + size + (position < extra))


def ask_diagnosis(binary_only):
    options = {
        code: description for code, description in PATCH_LABELS.values()
        if not binary_only or code in BINARY_DIAGNOSES
    }
    for code, description in options.items():
        print(f"{code} — {description}")
    while True:
        selection = input(
            f"Diagnosis to label ({', '.join(options)}), or press Enter for all: "
        ).strip().upper()
        if not selection or selection in options:
            return selection
        print("Enter one of the listed diagnosis codes.")


def mixed_patch_order(numbers, images):
    """Randomise the patches and switch diagnoses while another is available."""
    by_diagnosis = defaultdict(list)
    for number in numbers:
        diagnosis = DIAGNOSES.get(images[number - 1].parent.name, "")
        by_diagnosis[diagnosis].append(number)
    for group in by_diagnosis.values():
        random.shuffle(group)

    ordered = []
    previous = None
    while by_diagnosis:
        choices = [diagnosis for diagnosis in by_diagnosis if diagnosis != previous] or list(by_diagnosis)
        weights = [len(by_diagnosis[diagnosis]) for diagnosis in choices]
        previous = random.choices(choices, weights=weights, k=1)[0]
        group = by_diagnosis[previous]
        ordered.append(group.pop())
        if not group:
            del by_diagnosis[previous]
    return ordered


def run(args):
    images = sorted(
        image for image in args.patches.rglob("*")
        if image.is_file() and image.suffix.lower() == ".png"
    )
    if not images:
        raise ValueError(f"No matching PNG images found under {args.patches}")
    image_ids = [path.relative_to(args.patches).as_posix() for path in images]
    image_numbers = {image_id: number for number, image_id in enumerate(image_ids, 1)}
    paths = create_team_files(RESULTS_DIR)
    with lock_results(RESULTS_DIR):
        archives = prepare_team_archives(RESULTS_DIR)
        update_diagnosis_labels(RESULTS_DIR, paths.values(), image_numbers)
        refresh_combined_csv(RESULTS_DIR)
    if args.recalculate:
        return recalculate_features(RESULTS_DIR, archives, paths, images, image_numbers)
    with lock_results(RESULTS_DIR):
        completed = completed_numbers(paths.values(), image_numbers)
    name = ask_annotator(completed)
    with lock_results(RESULTS_DIR):
        completed = completed_numbers(paths.values(), image_numbers)
        archived = team_archived_numbers(archives)
    stain = ask_stain()
    stain_suffix = STAIN_SUFFIXES.get(stain, "")
    diagnosis_filter = ask_diagnosis(args.binary_only)
    eligible = set()
    for number, (path, image_id) in enumerate(zip(images, image_ids), 1):
        diagnosis = DIAGNOSES.get(path.parent.name)
        if args.binary_only and diagnosis not in BINARY_DIAGNOSES:
            continue
        if diagnosis_filter and diagnosis != diagnosis_filter:
            continue
        if image_id.split("/", 1)[0].endswith(stain_suffix):
            eligible.add(number)
    saved_matches = archived & eligible
    if (stain or diagnosis_filter) and not saved_matches:
        print("No saved patches match the current filters.")
    pending = ask_saved_patches(saved_matches, len(images))
    reviewing = pending is not None
    if reviewing:
        end_message = "Reached the end of your saved outline selection."
    else:
        batch = assigned_batch(name, len(images))
        if not batch:
            print(f"No images assigned to {name}.")
            return 0
        batch_range = f"{batch[0]}–{batch[-1]}"
        print(f"{name}'s assigned batch: images {batch_range}.", flush=True)
        candidates = eligible.intersection(batch) - completed - archived
        pending = mixed_patch_order(candidates, images)
        end_message = f"Reached the end of your batch ({batch_range})."
    if not pending:
        print("No unlabelled patches in your assigned batch match the current filters.")
        return 0

    output_path = paths[name]
    archive = archives[name]
    predict = load_logistic_predictor(LOGISTIC_MODEL_PATH, RESULTS_DIR / "combined.csv")
    preview = Preview(fullscreen=not args.windowed)
    saved = edited_count = failed = 0
    if reviewing:
        print(f"Saved patches selected: {len(pending)}.", flush=True)
    else:
        print(f"Saving new feature rows to {output_path}. Patches to trace: {len(pending)}.", flush=True)
    try:
        for index in pending:
            if not preview.open():
                break
            with lock_results(RESULTS_DIR):
                already_saved = index in completed_numbers(paths.values(), image_numbers)
                stored = load_team_outline(archives, index)
            if reviewing and stored is None:
                continue
            if not reviewing and (already_saved or stored is not None):
                continue
            path, image_id = images[index - 1], image_ids[index - 1]
            if stored and (stored.image_id != image_id or stored.annotator not in paths):
                raise ValueError(f"Stored outline for image {index} does not match the patch or team.")
            diagnosis, description = PATCH_LABELS.get(path.parent.name, ("", "Unknown"))
            patch_label = f"{diagnosis} — {description}" if diagnosis else description
            rgb, contours, summary = None, [], None
            try:
                with Image.open(path) as image:
                    rgb = np.asarray(image.convert("RGB"))
                    gray = np.asarray(image.convert("L"), dtype=float)
                if stored:
                    print(f"[{index}/{len(images)}] Reusing archived outlines: {image_id}", flush=True)
                    contours = stored.contours
                else:
                    print(f"[{index}/{len(images)}] Waiting for outlines: {image_id}", flush=True)
                    gradients = (ndimage.sobel(gray, axis=1) / 8, ndimage.sobel(gray, axis=0) / 8)
                    contours = preview.trace(
                        gray, lambda outline: refine_snake(gray, outline, gradients=gradients),
                        title=f"Trace nuclei · {index}/{len(images)} · {path.name}",
                        rgb=rgb,
                    )
                    if not preview.open():
                        break
                summary = summarize([measure(gray, contour) for contour in contours])
                status = f"{len(contours)} nuclei measured"
                if stored:
                    status = f"Saved outlines by {stored.annotator} · {status}"
            except (OSError, ValueError) as error:
                status = str(error)
                failed += 1
                print(f"[{index}/{len(images)}] {image_id}: {status}", flush=True)
            else:
                if already_saved or (stored and stored.annotator != name):
                    with lock_results(RESULTS_DIR):
                        if load_team_outline(archives, index) == stored:
                            save_outlined_image(rgb, contours, index, image_id)
                else:
                    with lock_results(RESULTS_DIR):
                        if index in completed_numbers(paths.values(), image_numbers):
                            status = f"Image {index} was already saved by another run."
                        else:
                            if stored is None:
                                if load_team_outline(archives, index) is not None:
                                    raise ValueError(f"Image {index} was archived by another run. Restart to reuse its outlines.")
                                save_outline(archive, index, image_id, name, contours)
                            save_outlined_image(rgb, contours, index, image_id)
                            with output_path.open("a", newline="", encoding="utf-8") as output:
                                writer = csv.DictWriter(output, fieldnames=COLUMNS)
                                writer.writerow({"Number": index, "ID": image_id, "Diagnosis": diagnosis, **summary})
                            refresh_combined_csv(RESULTS_DIR)
                            if stored is None:
                                stored = load_outline(archive, index)
                            saved += 1
            advance_prompt = (
                f"{end_message} Press Enter to close."
                if index == pending[-1] else "Press Enter for the next patch"
            )
            title = f"{index}/{len(images)} · {path.name}"
            while preview.open():
                prediction = predict(summary) if predict is not None and summary is not None else ""
                details = "\n".join(filter(None, (f"Dataset patch label: {patch_label}", prediction, status)))
                if not preview.show(
                    rgb, contours, summary, title, details,
                    advance_prompt=advance_prompt,
                    editable=stored is not None and stored.annotator == name and summary is not None,
                ) or not preview.open():
                    break
                edit = preview.edit_contours(rgb, gray, contours, title, prediction=prediction)
                if edit is None:
                    continue
                edited, updated_summary = edit
                row = {"Number": index, "ID": image_id, "Diagnosis": diagnosis, **updated_summary}
                try:
                    replaced = save_outline_edit(
                        archive, paths[stored.annotator], image_numbers, stored, row, rgb, edited,
                    )
                except (OSError, ValueError, csv.Error, sqlite3.Error) as error:
                    status = f"Could not save outline edits. {error}"
                    continue
                if replaced:
                    contours, summary = edited, updated_summary
                    stored = stored._replace(contours=[contour.tolist() for contour in edited])
                    status = f"Outline changes saved · {len(contours)} nuclei measured"
                    edited_count += 1
                else:
                    stored = load_outline(archive, index)
                    if stored is None:
                        status = "The archived outlines were removed during editing."
                        summary = None
                    else:
                        contours = stored.contours
                        summary = summarize([measure(gray, contour) for contour in contours])
                        status = "Another run saved edits. Showing its latest outlines."

        else:
            print(end_message)
    finally:
        if preview.open():
            preview.plt.close(preview.figure)
    print(f"Saved {saved} new feature rows and edited {edited_count} saved patches. Unprocessed due to errors: {failed}.")
    return 1 if failed and not saved else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", type=Path, default=PROJECT_DIR / "data",
                        help="Folder containing the PNG patches (default: data/)")
    # Accept existing manual commands now that tracing is the default.
    parser.add_argument("--manual", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--windowed", action="store_true", help="Open tracing in a regular desktop window")
    parser.add_argument("--binary-only", action="store_true", help="Process only C2 (II) and C5 (V) patches")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--recalculate", action="store_true",
                        help="Update team CSVs from every saved outline without opening the tracing window")
    modes.add_argument("--watch-csvs", action="store_true",
                       help="Refresh combined.csv when a team CSV changes, without opening the tracing window")
    args = parser.parse_args()
    if args.recalculate and args.binary_only:
        parser.error("--recalculate processes the full archive. Omit --binary-only.")
    try:
        if args.watch_csvs:
            try:
                watch_team_csvs(RESULTS_DIR)
            except KeyboardInterrupt:
                return 0
        return run(args)
    except EOFError:
        parser.exit(1, "No assignment entered. Run the program in an interactive terminal.\n")
    except (OSError, ValueError, csv.Error, sqlite3.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
