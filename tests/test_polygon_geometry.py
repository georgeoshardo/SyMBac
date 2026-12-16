"""PolygonGeometrySpec: a device of any outline (custom-geometry step 1)."""
from types import SimpleNamespace

import numpy as np
import pymunk
import pytest

from SyMBac.physics.microfluidic_geometry import GeometryLayout
from SyMBac.physics.polygon_geometry import PolygonGeometrySpec, points_in_polygon

# A wide, shallow box (family-machine-like): 200 px wide, 80 px deep, open along the bottom.
BOX = [(-100, 80), (-100, 0), (100, 0), (100, 80)]
# A narrow wedge with its apex at the closed end: tests a sharp corner.
CRYPT = [(-60, 120), (0, 0), (60, 120)]
# A crypt as used: a triangle pointing down, open at its cut-off tip.
FUNNEL = [(-12, 140), (-80, 0), (80, 0), (12, 140)]


def _spec(wall=BOX, **kwargs):
    spec = PolygonGeometrySpec(wall, **kwargs)
    return spec, GeometryLayout(spec)


def _world(layout, *points):
    return layout.to_world_points(np.array(points, dtype=float))


@pytest.mark.parametrize("wall, message", [
    ([(0, 0), (10, 10)], "at least 3"),
    ([(-10, 50), (0, 0), (10, 40)], "share one y"),
    ([(-10, 50), (0, 60), (10, 50)], "lowest edge"),
    ([(-10, 50), (10, 0), (-10, 0), (10, 50)], "crosses itself"),
])
def test_bad_outlines_are_rejected(wall, message):
    with pytest.raises(ValueError, match=message):
        PolygonGeometrySpec(wall)


def test_local_frame_puts_the_closed_end_at_zero_and_centres_the_opening():
    spec = PolygonGeometrySpec([(x + 500, y + 300) for x, y in BOX])
    assert spec.wall[:, 1].min() == 0.0
    assert spec.mouth_x == (-100.0, 100.0)
    assert spec.open_end_y == 80.0


def test_winding_direction_does_not_matter():
    a, b = PolygonGeometrySpec(BOX), PolygonGeometrySpec(BOX[::-1])
    assert np.allclose(sorted(map(tuple, a._normals)), sorted(map(tuple, b._normals)))
    assert np.allclose(a._normals[1], [0, -1])  # the top wall faces up, away from the interior


def test_points_in_polygon_and_wall_distance():
    spec, _ = _spec()
    inside = spec.contains([(0, 40), (99, 1), (0, -1), (101, 40)])
    assert inside.tolist() == [True, True, False, False]
    assert np.allclose(spec.wall_distance([(0, 40), (90, 40), (0, 79)]), [40, 10, 79])


def test_walls_sit_outside_the_outline():
    spec, layout = _spec(wall_thickness=10.0)
    space = pymunk.Space()
    spec.build(space, layout)
    for point, distance in [((0, 30), 30), ((-95, 40), 5), ((0, 5), 5)]:
        hit = space.point_query_nearest(tuple(_world(layout, point)[0]), 1000, pymunk.ShapeFilter())
        assert hit.distance == pytest.approx(distance, abs=1e-6)


def test_interior_mask_matches_the_outline():
    spec, layout = _spec(CRYPT)
    shape = (int(layout.preview_shape[0]) + 20, int(layout.preview_shape[1]) + 20)
    mask = spec.interior_mask(layout, shape, offset=10)
    rows, cols = np.nonzero(mask)
    world = np.column_stack([cols - 10.0, rows - 10.0])
    assert np.all(points_in_polygon(layout.to_local_points(world), spec.wall))
    assert mask.sum() == pytest.approx(0.5 * 120 * 120, rel=0.03)  # triangle area


def test_positions_within_bounds_needs_room_for_the_radius():
    spec, layout = _spec()
    assert spec.positions_within_bounds(_world(layout, (0, 40), (85, 40)), [5, 5], layout, enforce_open_end_cap=False)
    assert not spec.positions_within_bounds(_world(layout, (0, 40), (97, 40)), [5, 5], layout,
                                            enforce_open_end_cap=False)
    # Past the opening, only the opening's width limits a segment.
    assert spec.positions_within_bounds(_world(layout, (0, 90)), [5], layout, enforce_open_end_cap=False)
    assert not spec.positions_within_bounds(_world(layout, (98, 90)), [5], layout, enforce_open_end_cap=False)


def test_cell_out_of_bounds_through_a_wall_and_out_of_the_opening():
    spec, layout = _spec()
    assert not spec.cell_out_of_bounds(_world(layout, (0, 40)), [5], layout)
    assert spec.cell_out_of_bounds(_world(layout, (0, 40), (0, -10)), [5, 5], layout)  # through the top
    assert not spec.cell_out_of_bounds(_world(layout, (0, 75), (0, 95)), [5, 5], layout)  # half out
    assert spec.cell_out_of_bounds(_world(layout, (0, 95), (0, 100)), [5, 5], layout)  # all out


@pytest.mark.parametrize("start, expected", [
    ((-98, 40), (-94.95, 40)),  # too close to the left wall (pushed 1% past the radius)
    ((0, -4), (0, 5.05)),       # through the top wall
    ((99, 90), (95, 90)),    # past the opening, beside it
    ((0, 40), (0, 40)),      # fine already
])
def test_project_body_inside_bounds(start, expected):
    spec, layout = _spec()
    body = SimpleNamespace(position=pymunk.Vec2d(*_world(layout, start)[0]), velocity=pymunk.Vec2d(-3.0, -3.0))
    projected, _, _ = spec.project_body_inside_bounds(body, 5.0, layout)
    assert projected == (start != expected)
    assert layout.to_local_point(tuple(body.position)) == pytest.approx(expected)


def test_projection_into_a_corner_clears_both_walls():
    spec, layout = _spec(CRYPT)
    body = SimpleNamespace(position=pymunk.Vec2d(*_world(layout, (0, 2))[0]))
    spec.project_body_inside_bounds(body, 5.0, layout)
    local = np.array(layout.to_local_point(tuple(body.position)))
    assert spec._fits(local, 5.0)[0]


def test_seed_is_near_the_closed_end_with_room_for_a_cell():
    spec, _ = _spec(CRYPT)
    x, y = spec.seed_cell_local_position(segment_radius=5.0)
    assert spec.wall_distance([(x, y)])[0] >= 10.0
    assert abs(x) < 3.0 and y < 40.0  # just below the apex
    custom, _ = _spec(CRYPT, seed_position=(0, 100))
    assert custom.seed_cell_local_position(5.0) == (0.0, 100.0)


def test_characteristic_width_is_twice_the_largest_wall_clearance():
    spec, _ = _spec()
    assert spec.characteristic_width == pytest.approx(160, rel=0.05)  # 80 deep, open below


def test_downward_crypt_opens_at_its_tip():
    spec, layout = _spec(FUNNEL)
    assert spec.mouth_x == (-12.0, 12.0) and spec.open_end_y == 140.0
    x, y = spec.seed_cell_local_position(segment_radius=5.0)
    assert abs(x) < 3.0 and y < 15.0  # top middle, far from the opening
    assert spec.cell_out_of_bounds(_world(layout, (0, 150), (0, 160)), [5, 5], layout)  # left through the tip
    assert not spec.positions_within_bounds(_world(layout, (30, 150)), [5], layout, enforce_open_end_cap=False)


# --- Step 2: helpers in µm and hand-drawn outlines ----------------------------------------
from SyMBac.physics.polygon_geometry import (  # noqa: E402
    CANONICAL_DEVICES, bulb, canonical_device, crypt, family_machine, from_points, inverted_crypt, load_outline,
)

UNITS = dict(pix_mic_conv=0.065, resize_amount=3)  # 46.15 px per µm
PX = 3 / 0.065


def test_family_machine_has_the_requested_size():
    spec = family_machine(20.0, 8.0, **UNITS)
    assert np.ptp(spec.wall[:, 0]) == pytest.approx(20 * PX)
    assert spec.open_end_y == pytest.approx(8 * PX)
    assert spec.mouth_x == pytest.approx((-10 * PX, 10 * PX))


def test_rounded_corners_stay_tangent_and_inside_the_box():
    sharp = family_machine(20.0, 8.0, **UNITS)
    round_ = family_machine(20.0, 8.0, corner_radius=2.0, **UNITS)
    assert len(round_.wall) == 2 + 2 * 8
    assert np.all(sharp.contains(round_.wall[1:-1] * 0.999))  # arcs sit inside the sharp box
    corner = np.array([[-10 * PX + 0.3 * PX, 0.3 * PX]])  # just inside the sharp corner
    assert sharp.contains(corner)[0] and not round_.contains(corner)[0]
    with pytest.raises(ValueError, match="too large"):
        family_machine(20.0, 8.0, corner_radius=5.0, **UNITS)


def test_crypt_points_down_and_opens_at_its_tip():
    spec = crypt(16.0, 12.0, 1.5, **UNITS)
    assert spec.mouth_x == pytest.approx((-0.75 * PX, 0.75 * PX))
    assert spec.open_end_y == pytest.approx(12 * PX)
    assert np.ptp(spec.wall[:, 0]) == pytest.approx(16 * PX)
    with pytest.raises(ValueError, match="opening_width"):
        crypt(16.0, 12.0, 20.0, **UNITS)


def test_inverted_crypt_widens_to_its_opening():
    spec = inverted_crypt(2.0, 12.0, 16.0, **UNITS)
    assert spec.mouth_x == pytest.approx((-8 * PX, 8 * PX))
    assert spec.open_end_y == pytest.approx(12 * PX)
    top = spec.wall[np.isclose(spec.wall[:, 1], 0)]
    assert np.ptp(top[:, 0]) == pytest.approx(2 * PX)
    with pytest.raises(ValueError, match="top_width"):
        inverted_crypt(16.0, 12.0, 2.0, **UNITS)


def test_bulb_is_a_circle_open_at_the_bottom():
    spec = bulb(15.0, 3.0, **UNITS)
    centre = np.array([0.0, 7.5 * PX])
    assert np.linalg.norm(spec.wall - centre, axis=1) == pytest.approx(7.5 * PX, rel=5e-3)  # top point set to y = 0
    assert spec.mouth_x == pytest.approx((-1.5 * PX, 1.5 * PX))
    assert spec.contains(centre[None])[0]
    assert spec.open_end_y > 14 * PX  # the opening is near the bottom of the circle
    with pytest.raises(ValueError, match="opening_width"):
        bulb(15.0, 20.0, **UNITS)


@pytest.mark.parametrize("name", sorted(CANONICAL_DEVICES))
def test_canonical_devices_build_and_seed_inside(name):
    spec = canonical_device(name, **UNITS)
    seed = np.array(spec.seed_cell_local_position(0.55 * PX))
    assert spec.contains(seed[None])[0]
    assert spec.mouth_x[0] < spec.mouth_x[1]


def test_canonical_device_overrides_and_names():
    assert np.diff(canonical_device("crypt", opening_width=3.0, **UNITS).mouth_x)[0] == pytest.approx(3 * PX)
    with pytest.raises(ValueError, match="unknown device"):
        canonical_device("teapot", **UNITS)


def test_from_points_converts_napari_rows_and_cols_to_simulation_pixels():
    path_rc = np.array([[100.0, 10.0], [0.0, 10.0], [0.0, 50.0], [100.0, 50.0]])  # (row, col), image px
    spec = from_points(path_rc, points_pix_mic_conv=0.1, **UNITS)  # drawn on a 0.1 µm/px image
    assert np.ptp(spec.wall[:, 0]) == pytest.approx(4.0 * PX)  # 40 px * 0.1 µm = 4 µm wide
    assert spec.open_end_y == pytest.approx(10.0 * PX)  # 100 px * 0.1 µm = 10 µm deep


def test_from_points_closed_polygon_with_an_opening_edge_and_a_tilted_mouth():
    polygon_xy = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 101.0], [0.0, 99.0]])  # opening: points 2 -> 3
    spec = from_points(polygon_xy, order="xy", opening_edge=2, points_pix_mic_conv=1.0, **UNITS)
    assert spec.open_end_y == pytest.approx(100.0 * PX)  # tilted ends levelled to their mean
    assert spec.mouth_x == pytest.approx((-20 * PX, 20 * PX))


def test_from_points_simplify_drops_small_wiggles():
    xs = np.linspace(0, 40, 81)
    top = np.column_stack([xs, 0.05 * np.sin(xs * 7)])  # 0.05 µm wiggle along the top wall
    outline = np.vstack([[[0, 30]], top, [[40, 30]]])
    rough = from_points(outline, order="xy", points_pix_mic_conv=1.0, **UNITS)
    smooth = from_points(outline, order="xy", points_pix_mic_conv=1.0, simplify=0.2, **UNITS)
    assert len(smooth.wall) < 10 < len(rough.wall)


def test_load_outline_formats(tmp_path):
    rc = np.array([[30.0, 0.0], [0.0, 0.0], [0.0, 20.0], [30.0, 20.0]])
    np.save(tmp_path / "a.npy", rc)
    np.savetxt(tmp_path / "b.csv", rc, delimiter=",", header="row,col", comments="")
    napari_csv = "index,shape-type,vertex-index,axis-0,axis-1\n" + "".join(
        f"0,path,{i},{r},{c}\n" for i, (r, c) in enumerate(rc)) + "1,path,0,5,5\n1,path,1,6,6\n"
    (tmp_path / "c.csv").write_text(napari_csv)
    for name in ["a.npy", "b.csv", "c.csv"]:
        assert np.allclose(load_outline(tmp_path / name), rc), name
    spec = from_points(tmp_path / "c.csv", points_pix_mic_conv=1.0, **UNITS)
    assert spec.open_end_y == pytest.approx(30 * PX)


def test_quick_clearance_map_never_overestimates():
    for wall in (BOX, CRYPT, FUNNEL):
        spec = PolygonGeometrySpec(wall)
        rng = np.random.default_rng(0)
        lo, hi = spec.wall.min(axis=0) - 10, spec.wall.max(axis=0) + 10
        points = rng.uniform(lo, hi, size=(5000, 2))
        exact = np.where(spec.contains(points), spec.wall_distance(points), 0.0)
        assert np.all(spec._sure_clearance(points) <= exact + 1e-6)


def test_short_simulation_keeps_cells_inside_the_crypt(tmp_path):
    from SyMBac.simulation import Simulation

    np.random.seed(0)
    spec = crypt(10.0, 8.0, 1.5, **UNITS)
    sim = Simulation(trench_length=8, trench_width=1.5, cell_max_length=3.0, cell_width=1.0, max_length_std=0.3,
                     width_std=0.05, sim_length=8, pix_mic_conv=0.065, resize_amount=3, gravity=0, phys_iters=15,
                     lysis_p=0.0, save_dir=str(tmp_path), geometry=spec)
    sim.run_simulation(show_window=False)
    _, layout = sim.ensure_geometry_layout()
    assert len(sim.cell_timeseries[-1]) > 1  # it grew and divided
    for frame in sim.cell_timeseries:
        for snap in frame:
            local = layout.to_local_points(snap.segment_positions)
            inside = local[:, 1] <= spec.open_end_y
            assert np.all(spec.contains(local[inside]))  # no segment centre through a wall
