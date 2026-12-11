"""Breast FNA nuclear measurements following Section 2.3 of Street's dissertation."""

import argparse
import csv
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import sobel

from outline_store import LEGACY_OUTLINE_FILENAME, PROJECT_DIR, load_outline, load_team_outline, team_archive_paths


FEATURES = (
    "radius", "texture", "perimeter", "area", "smoothness", "compactness",
    "concavity", "concave points", "symmetry", "fractal dimension",
)
NEIGHBOURS = np.array([(0, 0)] + [
    (x, y) for y in (-1, 0, 1) for x in (-1, 0, 1) if x or y
])


def cross(a, b):
    """Return the signed 2D cross product of two vectors or arrays of vectors."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def resample(points, distances):
    """Interpolate points at given distances along the closed outline."""
    closed = np.vstack((points, points[0]))
    cumulative = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    return np.column_stack([
        np.interp(distances, cumulative, closed[:, axis]) for axis in range(2)
    ])


def perimeter(points):
    """Sum the outline's edge lengths, including the edge back to the first point."""
    return np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum()


def validate_outline(points, shape):
    """Return a usable polygon or raise an error for invalid image coordinates or geometry."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("Each outline needs at least three [x, y] points.")
    if not np.isfinite(points).all() or np.any(points < 0) or np.any(points > np.array(shape[::-1]) - 1):
        raise ValueError("Outline coordinates must be finite and inside the image.")
    if np.array_equal(points[0], points[-1]):
        points = points[:-1]
    if len(np.unique(points, axis=0)) != len(points) or len(points) < 3:
        raise ValueError("Outline needs at least three distinct vertices with no repeated points.")
    following = np.roll(points, -1, axis=0)
    edges = following - points
    if abs(cross(points, following).sum()) < 1e-8:
        raise ValueError("Outline encloses no area.")
    for index in range(len(points) - 2):
        others = np.arange(index + 2, len(points) - (index == 0))
        offset = points[others] - points[index]
        sides = cross(edges[index], offset)
        end_sides = cross(edges[index], offset + edges[others])
        other_sides = cross(edges[others], -offset)
        other_end_sides = cross(edges[others], edges[index] - offset)
        boxes_overlap = np.all(
            np.maximum(np.minimum(points[index], following[index]), np.minimum(points[others], following[others]))
            <= np.minimum(np.maximum(points[index], following[index]), np.maximum(points[others], following[others])),
            axis=1,
        )
        if np.any(boxes_overlap & (sides * end_sides <= 0) & (other_sides * other_end_sides <= 0)):
            raise ValueError("Outline crosses or touches itself.")
    return points


def refine_snake(gray, outline, spacing=3.0, sweeps=100, gradients=None):
    """Move a rough outline toward nuclear edges using local pixel moves.

    Score each move using the outward Sobel gradient, point spacing, and
    local changes in radius. Return the settled contour for review.
    """
    outline = validate_outline(outline, gray.shape)
    if gradients is None:
        gradients = (sobel(gray, axis=1) / 8, sobel(gray, axis=0) / 8)
    gx, gy = gradients
    length = perimeter(outline)
    point_count = max(8, round(length / spacing))
    points = np.rint(resample(outline, np.arange(point_count) * length / point_count)).astype(int)
    if len(np.unique(points, axis=0)) != point_count:
        raise ValueError("Initial outline is too small or narrow for the snake spacing.")
    for _ in range(sweeps):
        center = points.mean(axis=0)
        mean_spacing = perimeter(points) / point_count
        moved = False
        for i in range(point_count):
            previous, current, following = points[i - 1], points[i], points[(i + 1) % point_count]
            candidates = current + NEIGHBOURS
            inside = np.all((candidates >= 0) & (candidates < np.array(gray.shape[::-1])), axis=1)
            occupied = np.any(np.all(candidates[:, None] == points[None, :], axis=2), axis=1)
            occupied[0] = False
            candidates = candidates[inside & ~occupied]
            radial = candidates - center
            radii = np.linalg.norm(radial, axis=1)
            directions = radial / np.maximum(radii[:, None], 1e-9)
            x, y = candidates.T
            edge = np.maximum(0, gx[y, x] * directions[:, 0] + gy[y, x] * directions[:, 1])
            spacing_error = (
                np.abs(np.linalg.norm(candidates - previous, axis=1) - mean_spacing)
                + np.abs(np.linalg.norm(candidates - following, axis=1) - mean_spacing)
            )
            neighbour_radius = np.linalg.norm([previous - center, following - center], axis=1).mean()
            curvature = np.abs(radii - neighbour_radius)
            energy = (0.25 * spacing_error + 0.5 * curvature) / spacing - 4 * edge / 255
            best = int(np.argmin(energy))
            if energy[best] < energy[0] - 1e-9:
                points[i] = candidates[best]
                moved = True
        if not moved:
            return validate_outline(points, gray.shape)
    raise ValueError("Snake did not settle within 100 sweeps. Trace closer to the edge or use final contours.")


def line_crossings(points, direction, offset):
    """Return sorted positions where a line crosses the outline, measured along the line."""
    normal = np.array([-direction[1], direction[0]])
    height = points @ normal - offset
    next_height = np.roll(height, -1)
    crosses = (height > 0) != (next_height > 0)
    along = points @ direction
    fraction = height[crosses] / (height[crosses] - next_height[crosses])
    return np.sort(along[crosses] + fraction * (np.roll(along, -1)[crosses] - along[crosses]))


def asymmetry(points):
    """Compare perpendicular slices along the longest chord from a snake point through the centre."""
    centered = points - points.mean(axis=0)
    candidates = []
    radii = np.linalg.norm(centered, axis=1)
    for point, radius in zip(centered, radii):
        if radius == 0:
            continue
        axis = point / radius
        cuts = line_crossings(centered, axis, 0)
        for left, right in cuts.reshape(-1, 2):
            if left <= 0 and np.isclose(right, radius, atol=1e-9, rtol=0):
                candidates.append((right - left, axis, left, right))
    if not candidates:
        raise ValueError("The contour center lies outside the nucleus, so the symmetry axis is undefined.")
    _, axis, left, right = max(candidates, key=lambda candidate: candidate[0])
    perpendicular = np.array([-axis[1], axis[0]])
    differences, totals = [], []
    for position in np.linspace(left, right, 34)[1:-1]:
        intervals = line_crossings(centered, perpendicular, -position).reshape(-1, 2)
        negative = np.diff(np.minimum(intervals, 0), axis=1).sum()
        positive = np.diff(np.maximum(intervals, 0), axis=1).sum()
        differences.append(abs(positive - negative))
        totals.append(positive + negative)
    return sum(differences) / sum(totals) if sum(totals) else 0.0


def ruler_perimeter(points, ruler):
    """Walk the contour in fixed straight-line steps and include the final closing distance."""
    anchor = position = points[0]
    steps = 0
    for end in np.vstack((points[1:], points[0])):
        while np.linalg.norm(end - anchor) >= ruler:
            segment = end - position
            remaining = np.linalg.norm(segment)
            direction = segment / remaining
            offset = position - anchor
            projection = offset @ direction
            # Find where this edge exits the circle marked by the ruler.
            distance = -projection + np.sqrt(max(0, projection**2 + ruler**2 - offset @ offset))
            anchor = position = position + min(remaining, distance) * direction
            steps += 1
        position = end
    return steps * ruler + np.linalg.norm(points[0] - anchor)


def coastline(points, length):
    """Estimate boundary roughness from how the measured perimeter changes with ruler size."""
    rulers = length / np.array([64, 32, 16, 8])
    observed = [ruler_perimeter(points, ruler) for ruler in rulers]
    return -np.polyfit(np.log(rulers), np.log(observed), 1)[0]


def measure(gray, contour):
    """Calculate ten nuclear features from the accepted contour and its interior pixels."""
    points = validate_outline(contour, gray.shape)
    vertices = [tuple(vertex) for vertex in np.rint(points).astype(int)]
    filled = Image.new("1", gray.shape[::-1])
    border = Image.new("1", gray.shape[::-1])
    ImageDraw.Draw(filled).polygon(vertices, fill=1)
    ImageDraw.Draw(border).line(vertices + [vertices[0]], fill=1)
    boundary = np.asarray(border)
    interior = np.asarray(filled) & ~boundary
    if not interior.any():
        raise ValueError("Nucleus contour has no interior pixels.")
    area = interior.sum() + boundary.sum() / 2
    length = perimeter(points)
    radii = np.linalg.norm(points - points.mean(axis=0), axis=1)
    radial_difference = radii - (np.roll(radii, 1) + np.roll(radii, -1)) / 2

    # Use the shortest chord that skips the snake point being measured.
    start, end = np.roll(points, 1, axis=0), np.roll(points, -1, axis=0)
    chords = end - start
    orientation = np.sign(cross(points, np.roll(points, -1, axis=0)).sum())
    depth = orientation * cross(chords, points - start) / np.linalg.norm(chords, axis=1)
    indent = depth > 1e-9  # Ignore floating-point noise at zero depth.
    return {
        "radius": radii.mean(),
        "texture": gray[interior].std(),
        "perimeter": length,
        "area": area,
        "smoothness": np.abs(radial_difference).sum() / length,
        "compactness": length**2 / area - 1.0,
        "concavity": np.where(indent, depth, 0).mean(),
        "concave points": int(indent.sum()),
        "symmetry": asymmetry(points),
        "fractal dimension": coastline(points, length),
    }


def summarize(rows, worst_count=3):
    """Return the mean, standard error, and top-value average for each feature."""
    if len(rows) < max(2, worst_count):
        raise ValueError(f"Summary requires at least {max(2, worst_count)} nuclei.")
    values = np.array([[row[feature] for feature in FEATURES] for row in rows])
    statistics = {
        "mean": values.mean(axis=0),
        "se": values.std(axis=0, ddof=1) / np.sqrt(len(rows)),
        "worst": np.sort(values, axis=0)[-worst_count:].mean(axis=0),
    }
    return {
        f"{feature}_{statistic}": value
        for statistic, group in statistics.items()
        for feature, value in zip(FEATURES, group)
    }


@contextmanager
def image_colour_toggle(image, gray, rgb):
    """Place a colour toggle beside the image and switch the displayed pixels in place."""
    if rgb is None:
        yield
        return

    from matplotlib.transforms import Bbox
    from matplotlib.widgets import Button

    image_axes = image.axes
    figure = image_axes.figure
    original_locator = image_axes.get_axes_locator()

    def button_bounds(_, renderer):
        margin, width, height = renderer.points_to_pixels(np.array([6, 21, 84]))
        box = Bbox.from_bounds(
            figure.bbox.width - margin - width, figure.bbox.height - margin - height,
            width, height,
        )
        return figure.transFigure.inverted().transform_bbox(box)

    def image_bounds(axes, renderer):
        bounds = (
            original_locator(axes, renderer)
            if original_locator else axes.get_position(original=True)
        )
        gap = renderer.points_to_pixels(6) / figure.bbox.width
        right = min(bounds.x1, button_bounds(None, renderer).x0 - gap)
        return Bbox.from_extents(bounds.x0, bounds.y0, right, bounds.y1)

    image_axes.set_axes_locator(image_bounds)
    button_axes = figure.add_axes([0, 0, 0, 0], axes_locator=button_bounds)
    colour = image.get_array().ndim == 3
    button = Button(button_axes, "Black and white" if colour else "Colour")
    button.label.set_rotation(90)
    button.label.set_fontsize(9)

    def toggle(_):
        nonlocal colour
        colour = not colour
        image.set_data(rgb if colour else gray)
        button.label.set_text("Black and white" if colour else "Colour")
        figure.canvas.draw_idle()

    handler = button.on_clicked(toggle)
    try:
        yield
    finally:
        button.disconnect(handler)
        button.disconnect_events()
        button_axes.remove()
        image_axes.set_axes_locator(original_locator)


def wait_for_trace_input(axes, handle):
    """Wait for tracing input while keeping other figure controls interactive."""
    canvas = axes.figure.canvas
    handlers = [
        canvas.mpl_connect("button_press_event", handle),
        canvas.mpl_connect("key_press_event", handle),
        canvas.mpl_connect("close_event", lambda _: canvas.stop_event_loop()),
    ]
    try:
        canvas.draw_idle()
        canvas.start_event_loop(0)
    finally:
        for handler in handlers:
            canvas.mpl_disconnect(handler)


def collect_trace_points(axes):
    """Collect red-cross points on the image, ignoring clicks on other controls."""
    canvas = axes.figure.canvas
    points = []
    markers, = axes.plot([], [], "r+", linestyle="None")

    def handle(event):
        key_event = event.name == "key_press_event"
        if not key_event and event.inaxes is not axes:
            return
        if (key_event and event.key in ("enter", "escape")) or (not key_event and event.button == 2):
            canvas.stop_event_loop()
            return
        if (key_event and event.key in ("delete", "backspace")) or (not key_event and event.button == 3):
            if points:
                points.pop()
        elif event.inaxes is axes and (
            (key_event and event.key is not None) or (not key_event and event.button == 1)
        ):
            points.append((event.xdata, event.ydata))
        markers.set_data(*np.asarray(points).reshape(-1, 2).T)
        canvas.draw_idle()

    try:
        wait_for_trace_input(axes, handle)
    finally:
        markers.remove()
    return points


def accept_trace(axes):
    """Read the contour review decision while allowing colour toggles."""
    accepted = False

    def handle(event):
        nonlocal accepted
        if event.name == "key_press_event":
            accepted = True
        elif event.inaxes is not axes:
            return
        axes.figure.canvas.stop_event_loop()

    wait_for_trace_input(axes, handle)
    return accepted


def trace_interactively(
    gray, refine, window_title="Trace nuclei", minimum_outlines=0, *,
    axes=None, report_status=None, rgb=None,
):
    """Collect hand-drawn outlines, show snake refinements, and return accepted contours."""
    import matplotlib.pyplot as plt

    owns_window = axes is None
    if owns_window:
        figure, axes = plt.subplots()
    else:
        figure = axes.figure
        axes.clear()
        axes.set_axis_off()
    figure.canvas.manager.set_window_title(window_title)
    displayed = axes.imshow(gray, cmap="gray", vmin=0, vmax=255, aspect="equal")
    if owns_window:
        figure.show()

    def show_status(text):
        """Show tracing feedback above the image or send it to the caller's handler."""
        if report_status is None:
            axes.set_title(text, wrap=True)
        else:
            report_status(text)

    outlines = []
    notice = ""
    with image_colour_toggle(displayed, gray, rgb):
        while plt.fignum_exists(figure.number):
            progress = (
                f"Accepted {len(outlines)} nuclei · At least {minimum_outlines} needed"
                if minimum_outlines else f"Accepted {len(outlines)} nuclei"
            )
            if len(outlines) >= minimum_outlines:
                instructions = "Click around another nucleus, or press Enter with no points to finish."
            else:
                instructions = "Click around a nucleus, then press Enter to refine."
            show_status(f"{notice}{progress}\n{instructions}")
            figure.canvas.draw_idle()
            clicks = collect_trace_points(axes)
            if not plt.fignum_exists(figure.number):
                break
            if not clicks:
                if len(outlines) >= minimum_outlines:
                    break
                notice = "Patch still open. Click around a nucleus first.\n"
                continue
            notice = ""
            closed = np.asarray([*clicks, clicks[0]])
            rough_line, = axes.plot(*closed.T, color="cyan", linestyle="--", marker=".")
            show_status("Refining outline…")
            figure.canvas.draw()
            try:
                points = refine(clicks)
                measure(gray, points)
            except ValueError as error:
                try:
                    points = validate_outline(clicks, gray.shape)
                    measure(gray, points)
                except ValueError as outline_error:
                    show_status(f"Cannot use this outline.\n{outline_error}\nPress a key or click to retrace.")
                    figure.canvas.draw_idle()
                    accept_trace(axes)
                    rough_line.remove()
                    continue
                line = rough_line
                show_status(f"Refinement failed.\n{error}\nPress a key to keep your unrefined outline, or click to retrace.")
            else:
                closed = np.vstack((points, points[0]))
                line, = axes.plot(*closed.T, color="yellow")
                show_status("Press a key to accept the yellow contour, or click to retrace.")
            figure.canvas.draw_idle()
            accepted = accept_trace(axes)
            if line is not rough_line:
                rough_line.remove()
            if accepted:
                line.set_color("lime")
                line.set_linestyle("-")
                line.set_marker("")
                outlines.append(points)
            else:
                line.remove()
    if owns_window:
        plt.close(figure)
    return outlines


def write_csv(path, rows):
    """Write measurement rows and their column names to a new CSV file."""
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Run single-image feature extraction from interactive or saved outlines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Output filename prefix")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--outlines", type=Path, help="JSON array of rough outlines, refined by the snake")
    source.add_argument("--final-contours", type=Path, help="JSON array of reviewed contours, measured as-is")
    source.add_argument("--saved-outline", type=int, metavar="NUMBER",
                        help="Measure the accepted contours for this image number in the team's archive")
    parser.add_argument("--outline-db", type=Path,
                        help="Specific database to search with --saved-outline (default: all team archives)")
    parser.add_argument("--per-nucleus-only", action="store_true", help="Allow fewer than three nuclei")
    parser.add_argument("--worst", choices=("top3", "largest"), default="top3")
    args = parser.parse_args()

    nuclei_path = Path(f"{args.output}_nuclei.csv")
    features_path = Path(f"{args.output}_features.csv")
    contours_path = Path(f"{args.output}_contours.json")
    paths = [nuclei_path, contours_path]
    if not args.per_nucleus_only:
        paths.append(features_path)

    try:
        for path in paths:
            if path.exists():
                raise ValueError(f"Output already exists: {path}")
        outline_path = args.outlines or args.final_contours
        with Image.open(args.image) as image:
            gray = np.asarray(image.convert("L"), dtype=float)
            if outline_path is None and args.saved_outline is None:
                rgb = np.asarray(image.convert("RGB"))
        gradients = (sobel(gray, axis=1) / 8, sobel(gray, axis=0) / 8)

        def refine(outline):
            """Refine one outline using this image's precomputed Sobel gradients."""
            return refine_snake(gray, outline, gradients=gradients)

        if args.saved_outline is not None:
            if args.outline_db is not None:
                stored = load_outline(args.outline_db, args.saved_outline)
            else:
                results = PROJECT_DIR / "results"
                stored = load_team_outline(team_archive_paths(results), args.saved_outline)
                legacy = results / LEGACY_OUTLINE_FILENAME
                if stored is None and legacy.is_file():
                    stored = load_outline(legacy, args.saved_outline)
            if stored is None:
                raise ValueError(f"No archived outlines for image {args.saved_outline}.")
            id_parts = Path(stored.image_id).parts
            if args.image.parts[-len(id_parts):] != id_parts:
                raise ValueError(f"Image {args.saved_outline} is stored as {stored.image_id}.")
            contours = [validate_outline(outline, gray.shape) for outline in stored.contours]
        elif outline_path is None:
            contours = trace_interactively(gray, refine, rgb=rgb)
        else:
            outlines = json.loads(outline_path.read_text())
            if not isinstance(outlines, list):
                raise ValueError("Contour JSON must contain an array of outlines.")
            contours = [
                refine(outline) if args.outlines else validate_outline(outline, gray.shape)
                for outline in outlines
            ]

        if not contours:
            raise ValueError("No contours were accepted.")
        rows = [measure(gray, contour) for contour in contours]
        summary = None if args.per_nucleus_only else summarize(rows, 3 if args.worst == "top3" else 1)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(nuclei_path, [{"nucleus_id": i, **row} for i, row in enumerate(rows, 1)])
        if summary is not None:
            write_csv(features_path, [summary])
        with contours_path.open("x") as stream:
            json.dump([contour.tolist() for contour in contours], stream, indent=2)
            stream.write("\n")
    except (OSError, TypeError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
