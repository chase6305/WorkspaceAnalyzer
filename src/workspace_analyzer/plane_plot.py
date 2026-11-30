"""Dependency-free SVG plot of measured plane targets, in the sampling frame."""

from html import escape

import numpy as np

from ._atomic import atomic_open
from ._validation import require_integer

_PREVIEW_BLOCK_SIZE = 65_536


def _preview_indices(reachable, quality, max_points):
    """Keep evenly spaced members of each outcome using bounded index buffers."""
    count = len(reachable)
    if max_points is None:
        return np.arange(count)
    require_integer(max_points, "max_points", minimum=3)
    max_points = int(max_points)
    if count <= max_points:
        return np.arange(count)

    # Count each outcome per block. Its cumulative counts map a rank within an
    # outcome to an input block without storing an index for every target.
    blocks = range(0, count, _PREVIEW_BLOCK_SIZE)
    counts = np.empty((len(blocks), 3), dtype=np.intp)
    for block, start in enumerate(blocks):
        rows = slice(start, start + _PREVIEW_BLOCK_SIZE)
        solved = reachable[rows]
        solved_count = np.count_nonzero(solved)
        accepted = np.count_nonzero(np.logical_and(solved, quality[rows]))
        counts[block] = accepted, solved_count - accepted, len(solved) - solved_count
    ends = counts.cumsum(axis=0)
    totals = ends[-1]
    present = np.flatnonzero(totals)
    if len(present) == 1:
        return np.linspace(0, count - 1, max_points, dtype=int)

    # Reserve one point per category, then allocate by remaining population.
    remaining = max_points - len(present)
    capacity = totals[present] - 1
    shares = float(remaining) * capacity / capacity.sum()
    allocation = np.floor(shares).astype(int)
    extra = remaining - allocation.sum()
    allocation[np.argsort(-(shares - allocation), kind="stable")[:extra]] += 1

    selected = []
    for category, amount in zip(present, allocation, strict=True):
        ranks = np.linspace(0, totals[category] - 1, int(amount) + 1, dtype=int)
        # For each block, locate the ranks that fall before its cumulative end.
        stops = np.searchsorted(ranks, ends[:, category])
        first = 0
        for block, stop in enumerate(stops):
            if first == stop:
                continue
            start = blocks[block]
            rows = slice(start, start + _PREVIEW_BLOCK_SIZE)
            solved = reachable[rows]
            if category == 0:
                mask = np.logical_and(solved, quality[rows])
            elif category == 1:
                mask = np.logical_and(solved, np.logical_not(quality[rows]))
            else:
                mask = np.logical_not(solved)
            preceding = ends[block, category] - counts[block, category]
            selected.append(start + np.flatnonzero(mask)[ranks[first:stop] - preceding])
            first = stop
    indices = np.concatenate(selected)
    indices.sort()
    return indices


def _plot_bounds(report, axes):
    if "sampling_bounds_m" in report:
        bounds = np.asarray(report["sampling_bounds_m"])
        if bounds.shape != (3, 2):
            raise ValueError("sampling_bounds_m must contain three axis intervals")
        bounds = bounds[axes]
    else:
        # Early version-1 grid archives recorded the inclusive row/column
        # coordinates in the sampling frame, before sampling_bounds_m existed.
        endpoints = []
        for key in ("row_coordinates_m", "column_coordinates_m"):
            values = report.get(key)
            if not isinstance(values, (list, tuple)) or len(values) < 2:
                raise ValueError(f"plane plot requires sampling_bounds_m or grid {key}")
            endpoints.append((values[0], values[-1]))
        bounds = np.asarray(endpoints)
    if bounds.shape != (2, 2) or bounds.dtype.kind not in "iuf":
        raise ValueError("plane plot bounds must be finite increasing intervals")
    # Promote before subtracting integer endpoints, then verify that distinct
    # endpoints remain distinguishable at the plot's coordinate precision.
    bounds = bounds.astype(np.result_type(bounds, np.float64), copy=False)
    if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError(
            "plot bounds must be finite increasing intervals at plotting precision"
        )
    return bounds


_SVG_CHUNK_SIZE = 1024


def _plane_svg_chunks(result, *, max_points=None):
    """Yield the header, bounded batches of circles, and axis labels."""
    report = result.metadata["plane_scan"]
    axes = ["xyz".index(report[name]) for name in ("row_axis", "column_axis")]
    transform = np.asarray(report["base_from_plane_frame"])
    reachable = result.reachable
    quality = (result.metrics or {}).get("quality_pass", reachable)
    indices = (
        range(len(result.points))
        if max_points is None
        else _preview_indices(reachable, quality, max_points)
    )
    truncated = len(indices) < len(result.points)
    height = 594 if truncated else 570
    lower, upper = _plot_bounds(report, axes).T
    with np.errstate(over="ignore"):
        span = upper - lower
    scale = None
    origin = lower
    if np.isinf(span).any():
        # Half-scale only axes spanning more than the largest finite number.
        scale = np.where(np.isinf(span), 0.5, 1.0)
        origin = lower * scale
        span = upper * scale - origin
    plot_x, plot_y, size = 64, 56, 420
    header = f"{report['plane'].upper()} · {report['coordinate_frame']}"
    if any(report.get("frame_rpy_rad", ())):
        header += " · rotated frame"
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 560 {height}" role="img" '
        'aria-label="Measured plane reachability">',
        f'<rect width="560" height="{height}" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#203047">',
        f'<text x="64" y="24" font-size="19">{escape(header)}</text>',
        f'<text x="64" y="44">IK solved: {int(result.reachable.sum())}/'
        f"{len(result.points)}</text>",
        f'<rect x="{plot_x}" y="{plot_y}" width="{size}" height="{size}" '
        'fill="#f3f5f7" stroke="#aab4c2"/>',
    ]
    yield "\n".join(lines) + "\n"
    radius = max(1.2, min(5.5, size / max(np.sqrt(len(indices)), 2) * 0.18))
    radius_text = f"{radius:.3f}"
    for start in range(0, len(indices), _SVG_CHUNK_SIZE):
        batch = slice(start, start + _SVG_CHUNK_SIZE)
        rows = indices[batch]
        points = result.points[batch] if max_points is None else result.points[rows]
        local = ((points - transform[:3, 3]) @ transform[:3, :3])[:, axes]
        coordinates = local if scale is None else local * scale
        uv = (coordinates - origin) / span
        lines = []
        local_x, local_y = local.T
        scaled_x, scaled_y = uv.T
        for index, x, y, u, v in zip(
            rows, local_x, local_y, scaled_x, scaled_y, strict=True
        ):
            if not reachable[index]:
                color, state = "#ce4653", "IK not solved"
            elif quality[index]:
                color, state = "#16846a", "quality accepted"
            else:
                color, state = "#d99b18", "below quality gates"
            title = (
                f"Target {index}: {x:.6g}, {y:.6g} m; {state}; "
                f"residual {result.residual[index]:.4g}"
            )
            lines.append(
                f'<circle data-target-index="{index}" cx="{plot_x + u * size:.3f}" '
                f'cy="{plot_y + (1 - v) * size:.3f}" '
                f'r="{radius_text}" '
                f'fill="{color}"><title>{escape(title)}</title></circle>'
            )
        yield "\n".join(lines) + "\n"
    lines = []
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        if scale is None:
            x, y = lower + fraction * span
        else:
            x, y = (1 - fraction) * lower + fraction * upper
        lines.append(
            f'<text x="{plot_x + fraction * size:.1f}" y="494" text-anchor="middle">'
            f"{x:.3g}</text>"
        )
        lines.append(
            f'<text x="55" y="{plot_y + (1 - fraction) * size + 4:.1f}" '
            f'text-anchor="end">{y:.3g}</text>'
        )
    lines.extend(
        [
            f'<text x="274" y="516" text-anchor="middle">'
            f"{report['row_axis'].upper()} (m)</text>",
            '<text x="17" y="266" text-anchor="middle" '
            'transform="rotate(-90 17 266)">'
            f"{report['column_axis'].upper()} (m)</text>",
            '<text x="64" y="538" fill="#16846a">● Quality accepted</text>',
            '<text x="270" y="538" fill="#d99b18">● Below quality gates</text>',
            '<text x="64" y="558" fill="#ce4653">● IK not solved</text>',
            '<text x="270" y="558">Sampled points only</text>',
        ]
    )
    if truncated:
        lines.append(
            f'<text x="64" y="582">Preview: {len(indices):,}/{len(result.points):,} '
            "targets; download SVG for all.</text>"
        )
    lines.append("</g></svg>")
    yield "\n".join(lines)


def plane_svg(result, *, max_points=None):
    """Plot all measured targets, or a labeled, category-preserving preview."""
    return "".join(_plane_svg_chunks(result, max_points=max_points))


def save_plane_svg(result, path):
    """Atomically stream every measured target to a UTF-8 SVG file."""
    with atomic_open(path, mode="w", encoding="utf-8") as stream:
        for chunk in _plane_svg_chunks(result):
            stream.write(chunk)
