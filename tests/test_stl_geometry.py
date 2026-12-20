"""Device outlines read from STL designs (needs the optional trimesh and shapely)."""
import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")
shapely = pytest.importorskip("shapely")

from SyMBac.physics.polygon_geometry import from_stl, outline_from_stl  # noqa: E402

HEIGHT_MM = 0.0012  # 1.2 µm tall chambers, drawn in mm as CAD exports usually are


def _write_stl(tmp_path, polygon_um, name="design.stl"):
    """Extrude a 2D outline (µm, y up, no holes) to a closed solid in mm and save it as STL."""
    polygon = shapely.affinity.scale(polygon_um, xfact=1e-3, yfact=1e-3, origin=(0, 0))
    ring = np.asarray(polygon.exterior.coords)[:-1]
    n = len(ring)
    index = {tuple(p): i for i, p in enumerate(ring)}
    caps = [[index[tuple(p)] for p in np.asarray(tri.exterior.coords)[:3]]
            for tri in shapely.constrained_delaunay_triangles(polygon).geoms]
    vertices = np.vstack([np.column_stack([ring, np.zeros(n)]), np.column_stack([ring, np.full(n, HEIGHT_MM)])])
    sides = [[i, (i + 1) % n, n + (i + 1) % n] for i in range(n)] + [[i, n + (i + 1) % n, n + i] for i in range(n)]
    faces = [f[::-1] for f in caps] + [[n + i for i in f] for f in caps] + sides
    mesh = trimesh.Trimesh(vertices, faces, process=True)
    mesh.fix_normals()
    path = tmp_path / name
    mesh.export(path)
    return path


def test_a_lone_chamber_opens_at_its_flat_bottom_edge(tmp_path):
    # A 12 µm wide, 19 µm deep chamber, opening along its bottom edge (y = 0, seen from above).
    path = _write_stl(tmp_path, shapely.box(0, 0, 12, 19))
    wall = outline_from_stl(path, um_per_unit=1000.0)
    assert wall[0, 1] == pytest.approx(wall[-1, 1])
    assert wall[0, 1] == pytest.approx(wall[:, 1].max())  # opening is the lowest edge (y down)
    assert abs(wall[0, 0] - wall[-1, 0]) == pytest.approx(12.0)
    assert np.ptp(wall[:, 1]) == pytest.approx(19.0)


def test_from_stl_builds_a_device_in_simulation_pixels(tmp_path):
    path = _write_stl(tmp_path, shapely.box(0, 0, 12, 19))
    spec = from_stl(path, um_per_unit=1000.0, pix_mic_conv=0.065, resize_amount=3)
    px_per_um = 3 / 0.065
    assert np.ptp(spec.wall[:, 0]) == pytest.approx(12 * px_per_um)
    assert np.ptp(spec.wall[:, 1]) == pytest.approx(19 * px_per_um)


def test_cut_at_removes_the_main_channel_and_chamber_picks_a_trench(tmp_path):
    # Three trenches (1, 2 and 3 µm wide, 25 µm deep) on a 10 µm main channel below them.
    main = shapely.box(-5, -10, 30, 0)
    trenches = [shapely.box(x, 0, x + w, 25) for x, w in [(0, 1.0), (8, 2.0), (16, 3.0)]]
    path = _write_stl(tmp_path, shapely.union_all([main, *trenches]))
    widths = [abs(np.subtract(*outline_from_stl(path, um_per_unit=1000.0, cut_at=10.0, chamber=k)[[0, -1], 0]))
              for k in range(3)]
    assert widths == pytest.approx([1.0, 2.0, 3.0])
    largest = outline_from_stl(path, um_per_unit=1000.0, cut_at=10.0)
    assert abs(largest[0, 0] - largest[-1, 0]) == pytest.approx(3.0)
    assert np.ptp(largest[:, 1]) == pytest.approx(25.0)


@pytest.mark.parametrize("side", ["top", "left", "right"])
def test_opening_side_turns_the_design_so_cells_leave_at_the_bottom(tmp_path, side):
    # A chamber 4 µm across and 10 µm deep, with its opening on the given side.
    across, deep = 4.0, 10.0
    box = {"top": (0, 0, across, deep), "left": (0, 0, deep, across), "right": (0, 0, deep, across)}[side]
    path = _write_stl(tmp_path, shapely.box(*box))
    wall = outline_from_stl(path, um_per_unit=1000.0, opening_side=side)
    assert abs(wall[0, 0] - wall[-1, 0]) == pytest.approx(across)
    assert np.ptp(wall[:, 1]) == pytest.approx(deep)


def test_a_rounded_end_without_a_flat_edge_needs_cut_at(tmp_path):
    disc = shapely.Point(0, 0).buffer(8.0, quad_segs=32)
    path = _write_stl(tmp_path, disc)
    with pytest.raises(ValueError, match="cut_at"):
        outline_from_stl(path, um_per_unit=1000.0)
    wall = outline_from_stl(path, um_per_unit=1000.0, cut_at=2.0)  # a bulb: circle cut off at the bottom
    assert wall[0, 1] == pytest.approx(wall[:, 1].max())


def test_slice_outside_the_design_is_rejected(tmp_path):
    path = _write_stl(tmp_path, shapely.box(0, 0, 12, 19))
    with pytest.raises(ValueError, match="outside the design"):
        outline_from_stl(path, um_per_unit=1000.0, z=1.0)
