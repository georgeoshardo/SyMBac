"""A microfluidic device of any outline, given as a list of points.

The outline is the inside face of the device walls, drawn as an open polyline: it starts
at one end of the opening, runs round the walls, and ends at the other end of the
opening. The opening (the open end, where cells leave) is the straight edge joining the
last point back to the first. It must be horizontal and lie below every other point.

Coordinates are simulation pixels with y pointing down, as in the other geometry specs:
the closed end is at the top of the image and the open end at the bottom.
"""
from __future__ import annotations

import numpy as np
import pymunk

from SyMBac.physics.microfluidic_geometry import (
    Bounds2D,
    GeometryLayout,
    GeometrySpec,
    SegmentPrimitive,
    _add_world_segment,
)


def points_in_polygon(points, polygon) -> np.ndarray:
    """Even-odd test of which points lie inside a closed polygon.

    Parameters
    ----------
    points : array_like, shape (P, 2)
        Points to test, as (x, y).
    polygon : array_like, shape (N, 2)
        Polygon corners in order; the last corner joins back to the first.

    Returns
    -------
    numpy.ndarray of bool, shape (P,)
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    polygon = np.asarray(polygon, dtype=np.float64)
    if len(points) * len(polygon) > 2_000_000:  # large rasters: loop over edges to save memory
        return np.concatenate([points_in_polygon(chunk, polygon)
                               for chunk in np.array_split(points, len(points) * len(polygon) // 1_000_000 + 1)])
    a, b = polygon[None, :, :], np.roll(polygon, -1, axis=0)[None, :, :]
    x, y = points[:, 0:1], points[:, 1:2]
    crosses = (a[..., 1] > y) != (b[..., 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = a[..., 0] + (y - a[..., 1]) * (b[..., 0] - a[..., 0]) / (b[..., 1] - a[..., 1])
    return (np.count_nonzero(crosses & (x < x_cross), axis=1) % 2).astype(bool)


def nearest_on_segments(points, starts, ends) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest point on any of several line segments, for each point.

    Parameters
    ----------
    points : array_like, shape (P, 2)
    starts, ends : array_like, shape (S, 2)
        Segment end points.

    Returns
    -------
    distance : numpy.ndarray, shape (P,)
    nearest : numpy.ndarray, shape (P, 2)
        The closest point on the segments.
    index : numpy.ndarray of int, shape (P,)
        Which segment it lies on.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    starts, ends = np.asarray(starts, np.float64), np.asarray(ends, np.float64)
    if len(points) * len(starts) > 2_000_000:  # large rasters: work in chunks to save memory
        parts = [nearest_on_segments(chunk, starts, ends)
                 for chunk in np.array_split(points, len(points) * len(starts) // 1_000_000 + 1)]
        return tuple(np.concatenate(part) for part in zip(*parts))
    ab = ends - starts
    t = np.einsum("psk,sk->ps", points[:, None, :] - starts[None], ab) / np.maximum(np.einsum("sk,sk->s", ab, ab), 1e-12)
    feet = starts[None] + np.clip(t, 0.0, 1.0)[..., None] * ab[None]
    distances = np.hypot(*(points[:, None, :] - feet).transpose(2, 0, 1))
    index = np.argmin(distances, axis=1)
    rows = np.arange(len(points))
    return distances[rows, index], feet[rows, index], index


def _segments_cross(p1, p2, q1, q2) -> bool:
    """Whether two segments properly intersect (touching at an end does not count)."""
    def side(a, b, c):
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return side(p1, p2, q1) * side(p1, p2, q2) < 0 and side(q1, q2, p1) * side(q1, q2, p2) < 0


class PolygonGeometrySpec(GeometrySpec):
    """A device whose walls follow any outline (family machine, crypt, hand-drawn shape).

    Parameters
    ----------
    wall : array_like, shape (N, 2)
        Inside face of the walls as (x, y) points in simulation pixels, y down. It starts
        and ends at the two ends of the opening, which must share the same y and lie below
        every other point. At least 3 points; the outline must not cross itself.
    wall_thickness : float
        Thickness of the walls in pixels (drawn outside the outline).
    seed_position : tuple of float, optional
        Where the first cell starts, in the same coordinates as ``wall``. By default it is
        the highest point (closest to the closed end) with room for a cell.
    exit_fraction : float
        See :class:`~SyMBac.physics.microfluidic_geometry.GeometrySpec`.
    """

    def __init__(self, wall, wall_thickness: float = 10.0, seed_position=None, exit_fraction: float = 1.0):
        super().__init__(exit_fraction=exit_fraction)
        wall = np.asarray(wall, dtype=np.float64)
        if wall.ndim != 2 or wall.shape[1] != 2 or len(wall) < 3:
            raise ValueError("wall must be an (N, 2) array of at least 3 points.")
        extent = float(np.ptp(wall, axis=0).max())
        if extent <= 0:
            raise ValueError("wall points must not all coincide.")
        mouth_y = wall[[0, -1], 1]
        if not np.isclose(mouth_y[0], mouth_y[1], atol=1e-6 * extent):
            raise ValueError("The first and last wall points are the ends of the opening, so they must share one y.")
        if np.any(wall[1:-1, 1] >= mouth_y.mean()):
            raise ValueError("The opening must be the lowest edge: every other wall point needs a smaller y.")
        if np.isclose(wall[0, 0], wall[-1, 0]):
            raise ValueError("The opening has zero width.")
        closed = np.vstack([wall, wall[:1]])
        edges = list(zip(closed[:-1], closed[1:]))
        for i in range(len(edges)):
            for j in range(i + 2, len(edges)):
                if i == 0 and j == len(edges) - 1:
                    continue  # neighbours across the closing corner
                if _segments_cross(*edges[i], *edges[j]):
                    raise ValueError(f"The outline crosses itself (edges {i} and {j}).")

        # Local frame: closed end at y = 0, opening centred on x = 0.
        shift = np.array([-0.5 * (wall[0, 0] + wall[-1, 0]), -wall[:, 1].min()])
        self._shift = shift
        self.wall = wall + shift
        self.wall[[0, -1], 1] = self.wall[[0, -1], 1].mean()
        self.wall_thickness = float(wall_thickness)
        self._open_end_y = float(self.wall[0, 1])
        self._mouth_x = tuple(sorted((float(self.wall[0, 0]), float(self.wall[-1, 0]))))
        self._starts, self._ends = self.wall[:-1], self.wall[1:]

        # Outward normals: shoelace sign gives the winding; outward is (dy, -dx) for positive area.
        x, y = self.wall[:, 0], self.wall[:, 1]
        area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        direction = self._ends - self._starts
        normals = np.column_stack([direction[:, 1], -direction[:, 0]]) * np.sign(area)
        self._normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)

        t = self.wall_thickness
        self._local_segments = [
            SegmentPrimitive(p1=tuple(a + t * n), p2=tuple(b + t * n), thickness=t)
            for a, b, n in zip(self._starts, self._ends, self._normals)
        ]
        self._local_bounds = Bounds2D(
            min_x=float(self.wall[:, 0].min() - 2 * t), min_y=float(self.wall[:, 1].min() - 2 * t),
            max_x=float(self.wall[:, 0].max() + 2 * t), max_y=self._open_end_y,
        )
        self._default_padding = max(24.0, 2.0 * t)
        self._characteristic_width = 2.0 * float(self._clearance(self._grid(100)).max())
        # Coarse map of wall clearance (0 outside), for a quick "surely fine" test before the exact one.
        self._raster_step = max(1.0, float(np.ptp(self.wall, axis=0).max()) / 1000.0)
        self._raster_origin = self.wall.min(axis=0)
        nodes = self._grid(0, step=self._raster_step)
        n_cols = len(np.arange(self._raster_origin[0], self.wall[:, 0].max() + self._raster_step, self._raster_step))
        self._raster = self._clearance(nodes).astype(np.float32).reshape(-1, n_cols)
        self.seed_position = None if seed_position is None else tuple(np.asarray(seed_position, float) + shift)

    # --- shape queries -----------------------------------------------------------
    @property
    def local_bounds(self) -> Bounds2D:
        return self._local_bounds

    @property
    def default_padding_x(self) -> float:
        return self._default_padding

    @property
    def default_padding_y(self) -> float:
        return self._default_padding

    @property
    def characteristic_width(self) -> float:
        """Twice the largest distance from any inside point to a wall (sets the Brownian jitter scale)."""
        return self._characteristic_width

    @property
    def open_end_y(self) -> float:
        return self._open_end_y

    @property
    def mouth_x(self) -> tuple[float, float]:
        """Left and right ends of the opening (local x)."""
        return self._mouth_x

    def contains(self, local_points) -> np.ndarray:
        """Which local points lie inside the outline (the opening closes it)."""
        return points_in_polygon(local_points, self.wall)

    def wall_distance(self, local_points) -> np.ndarray:
        """Distance from each local point to the nearest wall (the opening is not a wall)."""
        return nearest_on_segments(local_points, self._starts, self._ends)[0]

    def _clearance(self, local_points) -> np.ndarray:
        """Wall distance for points inside, 0 outside."""
        return np.where(self.contains(local_points), self.wall_distance(local_points), 0.0)

    def _grid(self, n: int, step: float | None = None) -> np.ndarray:
        (x0, y0), (x1, y1) = self.wall.min(axis=0), self.wall.max(axis=0)
        if step is None:
            xs, ys = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
        else:
            xs, ys = np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step)
        gx, gy = np.meshgrid(xs, ys)
        return np.column_stack([gx.ravel(), gy.ravel()])

    def _sure_clearance(self, local_points) -> np.ndarray:
        """A lower bound on wall clearance from the coarse map (0 if unknown or outside)."""
        index = np.rint((local_points - self._raster_origin) / self._raster_step).astype(int)
        rows, cols = index[:, 1], index[:, 0]
        ok = (rows >= 0) & (rows < self._raster.shape[0]) & (cols >= 0) & (cols < self._raster.shape[1])
        clearance = np.zeros(len(local_points))
        clearance[ok] = self._raster[rows[ok], cols[ok]]
        # A point is at most step / sqrt(2) from its map node; a node with less clearance than that may be off.
        margin = self._raster_step / np.sqrt(2.0)
        return np.where(clearance > margin, clearance - margin, 0.0)

    def _fits(self, local_points, radii) -> np.ndarray:
        """Whether a disc of each radius sits wholly inside (past the opening: within its span)."""
        local_points = np.asarray(local_points, float).reshape(-1, 2)
        radii = np.broadcast_to(np.asarray(radii, float), (len(local_points),))
        sure = self._sure_clearance(local_points) >= radii
        if np.all(sure):
            return sure
        clear = self.wall_distance(local_points) >= radii
        past = local_points[:, 1] > self._open_end_y
        in_span = (local_points[:, 0] >= self._mouth_x[0] + radii) & (local_points[:, 0] <= self._mouth_x[1] - radii)
        return clear & np.where(past, in_span, self.contains(local_points))

    # --- GeometrySpec interface ----------------------------------------------------
    def build(self, space: pymunk.Space, layout: GeometryLayout) -> None:
        for segment in self.preview_primitives(layout):
            _add_world_segment(space, segment)

    def preview_primitives(self, layout: GeometryLayout) -> list[SegmentPrimitive]:
        dx_world, dy_world = layout.world_offset
        return [segment.translated(dx_world, dy_world) for segment in self._local_segments]

    def seed_cell_local_position(self, segment_radius: float) -> tuple[float, float]:
        if self.seed_position is not None:
            return self.seed_position
        grid = self._grid(0, step=max(segment_radius / 2.0, 0.5))
        room = grid[self._clearance(grid) >= 2.0 * segment_radius]
        if len(room) == 0:
            raise ValueError("No room for a cell anywhere inside the outline.")
        top = room[room[:, 1] <= room[:, 1].min() + segment_radius]
        best = top[np.argmin(np.abs(top[:, 0]))]
        return float(best[0]), float(best[1])

    def positions_within_bounds(self, positions, radii, layout: GeometryLayout, *, enforce_open_end_cap: bool) -> bool:
        local = layout.to_local_points(positions)
        if not np.all(self._fits(local, radii)):
            return False
        if enforce_open_end_cap and self.has_exited(
            positions, radii, layout, open_end_y=self.open_end_y, margin=-0.25
        ):
            return False
        return True

    def cell_out_of_bounds(self, positions, radii, layout: GeometryLayout) -> bool:
        local = layout.to_local_points(positions)
        radii = np.broadcast_to(np.asarray(radii, float), (len(local),))
        # A segment centre through a wall (before the opening) is a physics failure.
        above = (local[:, 1] <= self._open_end_y) & (self._sure_clearance(local) <= 0.0)
        if np.any(above):
            check = np.flatnonzero(above)
            escaped = ~self.contains(local[check]) & (self.wall_distance(local[check]) > 0.25 * radii[check])
            if np.any(escaped):
                return True
        return self.has_exited(positions, radii, layout, open_end_y=self.open_end_y, margin=0.25)

    def interior_mask(self, layout: GeometryLayout, shape: tuple[int, int], offset: float = 0.0) -> np.ndarray:
        rows = np.arange(int(shape[0]), dtype=np.float64) - float(offset) - layout.world_offset[1]
        cols = np.arange(int(shape[1]), dtype=np.float64) - float(offset) - layout.world_offset[0]
        grid_x, grid_y = np.meshgrid(cols, rows)
        inside = self.contains(np.column_stack([grid_x.ravel(), grid_y.ravel()]))
        return inside.reshape(grid_x.shape)

    def scene_window(self, layout: GeometryLayout, offset: float = 0.0) -> tuple[int, int, int, int]:
        row_start = int(round(layout.world_offset[1] + offset))  # local y = 0: top of the interior
        row_stop = int(round(layout.world_bounds.max_y + offset))
        col_start = int(round(layout.world_bounds.min_x + offset))
        col_stop = int(round(layout.world_bounds.max_x + offset))
        return row_start, row_stop, col_start, col_stop

    def project_body_inside_bounds(self, body, radius: float, layout: GeometryLayout) -> tuple[bool, bool, bool]:
        start = np.array(layout.to_local_point((float(body.position[0]), float(body.position[1]))))
        point = start.copy()
        push = np.zeros(2)
        for _ in range(20):  # in a narrow corner, a push off one wall can land too close to the other
            if self._fits(point, radius)[0]:
                break
            if point[1] > self._open_end_y:
                low, high = self._mouth_x[0] + radius, self._mouth_x[1] - radius
                before = point[0]
                point[0] = np.clip(point[0], low, high) if low <= high else 0.0
                push = np.array([np.sign(point[0] - before), 0.0])
                continue
            distance, nearest, index = nearest_on_segments(point, self._starts, self._ends)
            if distance[0] > 1e-9:
                inward = (point - nearest[0]) / distance[0]
                if not self.contains(point)[0]:
                    inward = -inward
            else:
                inward = -self._normals[index[0]]
            point = nearest[0] + 1.01 * radius * inward  # 1% spare, so corners settle in a few passes
            push = inward
        changed_x, changed_y = bool(point[0] != start[0]), bool(point[1] != start[1])
        projected = changed_x or changed_y
        if projected:
            vec_type = body.position.__class__
            body.position = vec_type(*layout.to_world_point(tuple(point)))
            if hasattr(body, "velocity"):
                velocity = np.array([float(body.velocity[0]), float(body.velocity[1])])
                into_wall = velocity @ push
                if into_wall < 0:
                    velocity = velocity - into_wall * push
                body.velocity = vec_type(float(velocity[0]), float(velocity[1]))
        return projected, changed_x, changed_y


# --- Building outlines in µm ------------------------------------------------------------


def _px_per_um(pix_mic_conv: float, resize_amount: float) -> float:
    return float(resize_amount) / float(pix_mic_conv)


def _rounded_corner(corner, previous, following, radius: float, n: int) -> np.ndarray:
    """Replace a corner by an arc of the given radius (n points), tangent to both edges."""
    corner, previous, following = (np.asarray(p, float) for p in (corner, previous, following))
    if radius <= 0:
        return corner[None]
    a = (previous - corner) / np.linalg.norm(previous - corner)
    b = (following - corner) / np.linalg.norm(following - corner)
    half = 0.5 * np.arccos(np.clip(a @ b, -1.0, 1.0))
    reach = radius / np.tan(half)
    if reach > min(np.linalg.norm(previous - corner), np.linalg.norm(following - corner)) / 2:
        raise ValueError("corner_radius is too large for this shape.")
    start, end = corner + reach * a, corner + reach * b
    centre = corner + (a + b) / np.linalg.norm(a + b) * radius / np.sin(half)
    angles = [np.arctan2(*(p - centre)[::-1]) for p in (start, end)]
    sweep = (angles[1] - angles[0] + np.pi) % (2 * np.pi) - np.pi
    t = angles[0] + np.linspace(0.0, sweep, n)
    return centre + radius * np.column_stack([np.cos(t), np.sin(t)])


def _with_rounded_corners(wall, radius: float, n: int = 8) -> np.ndarray:
    """Round every inner corner of an outline (not the two ends at the opening)."""
    wall = np.asarray(wall, float)
    pieces = [wall[:1]]
    for i in range(1, len(wall) - 1):
        pieces.append(_rounded_corner(wall[i], wall[i - 1], wall[i + 1], radius, n))
    pieces.append(wall[-1:])
    return np.vstack(pieces)


def family_machine(width: float, depth: float, *, pix_mic_conv: float, resize_amount: float,
                   corner_radius: float = 0.0, **kwargs) -> PolygonGeometrySpec:
    """A wide, shallow chamber open along its whole bottom edge.

    Parameters
    ----------
    width, depth : float
        Inside width and depth of the chamber, in µm.
    pix_mic_conv, resize_amount : float
        As passed to ``Simulation``; they convert µm to simulation pixels.
    corner_radius : float
        Radius of the two closed-end corners, in µm (0 = sharp).
    **kwargs
        Passed to :class:`PolygonGeometrySpec` (``wall_thickness``, ``seed_position``, ...).
    """
    s = _px_per_um(pix_mic_conv, resize_amount)
    w, d = 0.5 * width * s, depth * s
    wall = _with_rounded_corners([(-w, d), (-w, 0), (w, 0), (w, d)], corner_radius * s)
    return PolygonGeometrySpec(wall, **kwargs)


def crypt(top_width: float, depth: float, opening_width: float, *, pix_mic_conv: float, resize_amount: float,
          corner_radius: float = 0.0, **kwargs) -> PolygonGeometrySpec:
    """A triangle pointing down: a wide closed top narrowing to a small opening at its tip.

    Parameters
    ----------
    top_width : float
        Inside width of the closed top, in µm.
    depth : float
        Distance from the closed top to the opening, in µm.
    opening_width : float
        Width of the cut-off tip, in µm. Make it at least one cell wide so cells can leave.
    pix_mic_conv, resize_amount : float
        As passed to ``Simulation``.
    corner_radius : float
        Radius of the two top corners, in µm (0 = sharp).
    **kwargs
        Passed to :class:`PolygonGeometrySpec`.
    """
    if not 0 < opening_width < top_width:
        raise ValueError("opening_width must be positive and narrower than top_width.")
    return _trapezoid(top_width, depth, opening_width, pix_mic_conv, resize_amount, corner_radius, **kwargs)


def inverted_crypt(top_width: float, depth: float, opening_width: float, *, pix_mic_conv: float,
                   resize_amount: float, corner_radius: float = 0.0, **kwargs) -> PolygonGeometrySpec:
    """A crypt upside down: a narrow closed top widening to a wide opening at the bottom.

    Parameters
    ----------
    top_width : float
        Inside width of the closed top, in µm. Make it at least one cell wide.
    depth : float
        Distance from the closed top to the opening, in µm.
    opening_width : float
        Width of the opening, in µm; wider than ``top_width``.
    pix_mic_conv, resize_amount : float
        As passed to ``Simulation``.
    corner_radius : float
        Radius of the two top corners, in µm (0 = sharp).
    **kwargs
        Passed to :class:`PolygonGeometrySpec`.
    """
    if not 0 < top_width < opening_width:
        raise ValueError("top_width must be positive and narrower than opening_width.")
    return _trapezoid(top_width, depth, opening_width, pix_mic_conv, resize_amount, corner_radius, **kwargs)


def _trapezoid(top_width, depth, opening_width, pix_mic_conv, resize_amount, corner_radius, **kwargs):
    """Closed top of ``top_width``, open bottom of ``opening_width``, straight sides (sizes in µm)."""
    s = _px_per_um(pix_mic_conv, resize_amount)
    t, o, d = 0.5 * top_width * s, 0.5 * opening_width * s, depth * s
    wall = _with_rounded_corners([(-o, d), (-t, 0), (t, 0), (o, d)], corner_radius * s)
    return PolygonGeometrySpec(wall, **kwargs)


def bulb(diameter: float, opening_width: float, *, pix_mic_conv: float, resize_amount: float,
         n_points: int = 64, **kwargs) -> PolygonGeometrySpec:
    """A circular chamber with an opening at the bottom.

    The opening is the chord of width ``opening_width`` at the bottom of the circle: the wall
    is the rest of the circle, from one end of that chord round the top to the other.

    Parameters
    ----------
    diameter : float
        Inside diameter of the chamber, in µm.
    opening_width : float
        Width of the opening, in µm; narrower than ``diameter``. Make it at least one cell wide.
    pix_mic_conv, resize_amount : float
        As passed to ``Simulation``.
    n_points : int
        Points along the circle (the wall is a polygon through them).
    **kwargs
        Passed to :class:`PolygonGeometrySpec`.
    """
    if not 0 < opening_width < diameter:
        raise ValueError("opening_width must be positive and narrower than diameter.")
    s = _px_per_um(pix_mic_conv, resize_amount)
    r, o = 0.5 * diameter * s, 0.5 * opening_width * s
    half = np.arcsin(o / r)  # half the angle the opening takes up, seen from the centre
    # Angle a gives the point (-r sin a, r + r cos a), y down: a = 0 is the bottom of the circle,
    # a = pi the top. From a = half (left end of the opening) round the top to the right end.
    angles = np.linspace(half, 2 * np.pi - half, n_points)
    wall = np.column_stack([-r * np.sin(angles), r + r * np.cos(angles)])
    wall[[0, -1], 1] = wall[[0, -1], 1].mean()  # the opening is exactly level
    return PolygonGeometrySpec(wall, **kwargs)


#: The canonical devices and their default sizes, in µm. ``canonical_device`` builds one.
CANONICAL_DEVICES = {
    "family_machine": (family_machine, dict(width=12.0, depth=12.0 * (1 + 5 ** 0.5) / 2, corner_radius=1.0)),
    "crypt": (crypt, dict(top_width=16.0, depth=12.0, opening_width=1.5, corner_radius=1.0)),
    "inverted_crypt": (inverted_crypt, dict(top_width=1.5, depth=12.0, opening_width=16.0, corner_radius=0.5)),
    "bulb": (bulb, dict(diameter=15.0, opening_width=3.0)),
}


def canonical_device(name: str, *, pix_mic_conv: float, resize_amount: float, **overrides) -> PolygonGeometrySpec:
    """One of the canonical devices, with its default sizes unless overridden.

    Parameters
    ----------
    name : str
        A key of :data:`CANONICAL_DEVICES`: ``"family_machine"`` (12 x 19.4 µm, golden ratio),
        ``"crypt"`` (16 µm top, 12 µm deep, 1.5 µm opening), ``"inverted_crypt"`` (1.5 µm top,
        12 µm deep, 16 µm opening) or ``"bulb"`` (15 µm across, 3 µm opening).
    pix_mic_conv, resize_amount : float
        As passed to ``Simulation``.
    **overrides
        Sizes (in µm) or :class:`PolygonGeometrySpec` arguments to change.
    """
    if name not in CANONICAL_DEVICES:
        raise ValueError(f"unknown device {name!r}; choose from {sorted(CANONICAL_DEVICES)}.")
    helper, defaults = CANONICAL_DEVICES[name]
    return helper(**{**defaults, **overrides}, pix_mic_conv=pix_mic_conv, resize_amount=resize_amount)


# --- Outlines drawn by hand (e.g. a napari Shapes layer) ---------------------------------


def load_outline(path) -> np.ndarray:
    """Read outline points saved from napari, as (row, col).

    Parameters
    ----------
    path : str or Path
        A ``.npy`` file (e.g. ``np.save(path, viewer.layers["device"].data[0])``), a CSV
        with two numeric columns (row, col), or napari's own Shapes CSV (columns
        ``index, shape-type, vertex-index, axis-0, axis-1``; the first shape is used).

    Returns
    -------
    numpy.ndarray, shape (N, 2)
    """
    from pathlib import Path

    path = Path(path)
    if path.suffix == ".npy":
        return np.asarray(np.load(path), dtype=float)[:, -2:]
    header = path.read_text().splitlines()[0]
    if "axis-0" in header:
        table = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
        first = table["index"] == table["index"][0]
        return np.column_stack([table["axis0"][first], table["axis1"][first]]).astype(float)
    skip = 0 if all(_is_number(v) for v in header.split(",")) else 1
    return np.loadtxt(path, delimiter=",", skiprows=skip)[:, -2:]


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def from_points(points, *, pix_mic_conv: float, resize_amount: float, points_pix_mic_conv: float | None = None,
                order: str = "rc", opening_edge: int | None = None, simplify: float = 0.0,
                **kwargs) -> PolygonGeometrySpec:
    """A device from hand-drawn outline points (e.g. a napari path or polygon).

    Parameters
    ----------
    points : array_like or str or Path
        Outline points, or a file for :func:`load_outline`. An open path runs from one
        end of the opening round the walls to the other. A closed polygon needs
        ``opening_edge``.
    pix_mic_conv, resize_amount : float
        As passed to ``Simulation``.
    points_pix_mic_conv : float, optional
        µm per pixel of the image the outline was drawn on. Defaults to ``pix_mic_conv``
        (drawn on an image at the simulation's pixel size). Use 1.0 for points in µm.
    order : {"rc", "xy"}
        ``"rc"`` for (row, col) as napari gives them, ``"xy"`` for (x, y).
    opening_edge : int, optional
        For a closed polygon: the opening is the edge from point ``opening_edge`` to the next.
    simplify : float
        Drop wiggles smaller than this, in µm (Douglas-Peucker), before building the walls.
    **kwargs
        Passed to :class:`PolygonGeometrySpec`.

    Notes
    -----
    The two ends of the opening are set to their mean y, so a slightly tilted opening
    becomes horizontal. Draw the device with its opening at the bottom.
    """
    from skimage.measure import approximate_polygon

    if isinstance(points, (str,)) or hasattr(points, "suffix"):
        points = load_outline(points)
    points = np.asarray(points, dtype=float)
    if order == "rc":
        points = points[:, ::-1]
    elif order != "xy":
        raise ValueError('order must be "rc" or "xy".')
    if opening_edge is not None:
        k = int(opening_edge) % len(points)
        points = np.roll(points, -(k + 1), axis=0)  # now the opening joins the last point to the first
    um = points * (pix_mic_conv if points_pix_mic_conv is None else points_pix_mic_conv)
    if simplify > 0:
        um = approximate_polygon(um, tolerance=simplify)
    wall = um * _px_per_um(pix_mic_conv, resize_amount)
    wall[[0, -1], 1] = wall[[0, -1], 1].mean()
    return PolygonGeometrySpec(wall, **kwargs)


# --- Outlines from a CAD design (STL) ----------------------------------------------------

_OPENING_TURNS = {"bottom": 0, "right": 1, "top": 2, "left": 3}  # quarter turns that put the opening at the bottom


def outline_from_stl(path, *, z: float | None = None, um_per_unit: float = 1.0, opening_side: str = "bottom",
                     cut_at: float | None = None, chamber: int | None = None) -> np.ndarray:
    """Slice an STL design at one height and return the chamber's wall outline in µm.

    Parameters
    ----------
    path : str or Path
        STL of the chamber's inside: the fluid volume, or the raised features of the
        mould. Not the PDMS block around it. Looked at from above (+z), y up.
    z : float, optional
        Height of the slice, in the STL's units. Defaults to the middle of the mesh.
    um_per_unit : float
        µm per STL unit: 1.0 for µm, 1000.0 for mm (common for CAD exports).
    opening_side : {"bottom", "top", "left", "right"}
        Side of the chamber, as seen from above, where cells leave (into the main channel).
    cut_at : float, optional
        Cut the slice this many µm in from its outermost edge on the opening side, to
        remove a main channel and keep only the chambers. Without it, the chamber's
        flattest, outermost edge on that side is taken as the opening.
    chamber : int, optional
        Which piece to keep when the slice has several (e.g. a row of trenches), counted
        left to right after turning the opening to the bottom. Defaults to the largest.

    Returns
    -------
    numpy.ndarray, shape (N, 2)
        Open outline as (x, y) in µm with y down: from one end of the opening round the
        walls to the other, as :func:`from_points` takes with ``order="xy"``.

    Notes
    -----
    Needs the optional packages ``trimesh`` and ``shapely`` (``pip install SyMBac[stl]``).
    """
    try:
        import shapely
        import trimesh
        from trimesh.intersections import mesh_plane
    except ImportError as error:
        raise ImportError("Reading STL files needs trimesh and shapely: pip install trimesh shapely") from error
    if opening_side not in _OPENING_TURNS:
        raise ValueError(f"opening_side must be one of {sorted(_OPENING_TURNS)}.")

    mesh = trimesh.load_mesh(path, force="mesh")
    z_low, z_high = mesh.bounds[:, 2]
    z = 0.5 * (z_low + z_high) if z is None else float(z)
    if not z_low < z < z_high:
        raise ValueError(f"z = {z:g} is outside the design (z from {z_low:g} to {z_high:g}).")
    lines = mesh_plane(mesh, plane_normal=[0, 0, 1], plane_origin=[0, 0, z])[:, :, :2] * um_per_unit
    lines = np.round(lines, 4)  # to 0.1 nm, so ends of neighbouring facets meet exactly
    pieces = list(shapely.polygonize(shapely.linestrings(lines)).geoms)
    if not pieces:
        raise ValueError("The slice has no closed outline: is the STL a closed (watertight) solid?")
    region = shapely.union_all(pieces)

    # Turn so the opening faces down (-y, seen from above), then flip y so it points down.
    turns = _OPENING_TURNS[opening_side]
    region = shapely.affinity.rotate(region, -90 * turns, origin=(0, 0))
    region = shapely.affinity.scale(region, yfact=-1, origin=(0, 0))  # now y down: opening at the largest y
    min_x, min_y, max_x, max_y = region.bounds
    if cut_at is not None:
        if not 0 < cut_at < max_y - min_y:
            raise ValueError("cut_at must be between 0 and the design's extent towards the opening.")
        region = region.intersection(shapely.box(min_x - 1, min_y - 1, max_x + 1, max_y - cut_at))
    parts = sorted(getattr(region, "geoms", [region]), key=lambda p: p.centroid.x)
    parts = [p for p in parts if p.area > 0]
    if chamber is None:
        piece = max(parts, key=lambda p: p.area)
    elif -len(parts) <= chamber < len(parts):
        piece = parts[chamber]
    else:
        raise ValueError(f"chamber {chamber} doesn't exist: the slice has {len(parts)} pieces.")
    return _open_at_bottom_edge(np.asarray(piece.exterior.coords)[:-1])


def _open_at_bottom_edge(ring) -> np.ndarray:
    """Open a closed ring (y down) at its lowest flat edge, returning the walls as an open path."""
    ring = np.asarray(ring, float)
    bottom = ring[:, 1].max()
    on_edge = np.isclose(ring[:, 1], bottom, atol=1e-6 * float(np.ptp(ring, axis=0).max()))
    starts = np.flatnonzero(on_edge & ~np.roll(on_edge, 1))  # first point of each run of bottom points
    if on_edge.sum() < 2 or len(starts) != 1:
        raise ValueError("The chamber needs one flat edge on the opening side; give cut_at to make one.")
    # Walk from the run's last point, round the walls, to the run's first point.
    walk = np.roll(ring, -int(starts[0]), axis=0)  # the run now comes first
    n_run = int(on_edge.sum())
    return np.vstack([walk[n_run - 1:n_run], walk[n_run:], walk[:1]])


def from_stl(path, *, pix_mic_conv: float, resize_amount: float, z: float | None = None, um_per_unit: float = 1.0,
             opening_side: str = "bottom", cut_at: float | None = None, chamber: int | None = None,
             simplify: float = 0.0, **kwargs) -> PolygonGeometrySpec:
    """A device from a CAD design (STL), sliced at the height of the cells.

    Parameters
    ----------
    path : str or Path
        STL of the chamber's inside (the fluid volume, or the mould's raised features).
    pix_mic_conv, resize_amount : float
        As passed to ``Simulation``.
    z, um_per_unit, opening_side, cut_at, chamber
        See :func:`outline_from_stl`.
    simplify : float
        Drop wiggles smaller than this, in µm, before building the walls (STL curves are
        often many short facets).
    **kwargs
        Passed to :class:`PolygonGeometrySpec`.
    """
    outline = outline_from_stl(path, z=z, um_per_unit=um_per_unit, opening_side=opening_side, cut_at=cut_at,
                               chamber=chamber)
    return from_points(outline, pix_mic_conv=pix_mic_conv, resize_amount=resize_amount, points_pix_mic_conv=1.0,
                       order="xy", simplify=simplify, **kwargs)
