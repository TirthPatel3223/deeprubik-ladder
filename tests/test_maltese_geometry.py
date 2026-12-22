"""The Maltese Gear Cube's tables placed on its 3D model (deeprubik/puzzles/maltese_gear/geometry.py)."""
from __future__ import annotations

import numpy as np

from deeprubik.puzzles.maltese_gear import geometry as G
from deeprubik.puzzles.maltese_gear import tables as md


def test_every_move_of_the_tables_is_the_3d_models_turn() -> None:
    sigma = G.embedding()
    model = [G.model_move(f, d) for f, d in G.MOVES]
    table = [G.table_move(m) for m in range(6)]
    rng = np.random.default_rng(0)
    for _ in range(100):
        p_table, p_model = np.arange(G.N_POINTS), np.arange(len(G.model_cells()))
        for m in rng.integers(0, 6, 400):
            p_table, p_model = table[m][p_table], model[m][p_model]
        assert np.array_equal(sigma[p_table], p_model[sigma])


def test_faces_gears_and_the_pegged_corner() -> None:
    cells, sigma, goal = G.model_cells(), G.embedding(), md.goal_state()
    assert G.table_faces() == {0: "B", 1: "F", 2: "U", 3: "D", 4: "L", 5: "R"}
    faces = G.table_faces()
    for i in range(G.N_FACE):                         # every face cell shows, solved, the face it lies on
        assert faces[int(goal[i])] == G._face_of_cell(cells[sigma[i]])
    sl = G.slots()
    for j in range(G.N_GEAR):                         # every gear's colour is the face it sits on
        assert faces[int(goal[G.N_FACE + j])] == sl.gear_face[G.gear_slot(j)]
    dbr = [cells[sigma[i]][1] for i in md.CORNERS[0]]
    assert set(dbr) == {G._find(sl.corner_dir, np.array([1.0, -1.0, -1.0]))}
    for kind, _c, _f in (cells[sigma[x]] for x in range(G.N_FACE) if cells[sigma[x]][0] == "corner"):
        assert kind == "corner"


def test_a_gear_value_counts_quarter_turns_from_flush() -> None:
    cells, sigma, goal = G.model_cells(), G.embedding(), md.goal_state()
    for j in range(G.N_GEAR):
        g = int(goal[G.N_FACE + G.N_GEAR + j])
        for r in range(4):
            cell = cells[sigma[G.N_FACE + G.N_GEAR + 4 * j + r]]
            assert cell[:2] == ("rot", G.gear_slot(j)) and cell[2] == (g - r) % 4
    assert (G.gear_quarter_turns(goal) == 0).all()


def test_sticker_shapes() -> None:
    sh = G.sticker_shapes()
    raw = __import__("json").loads(G.STICKERS_JSON.read_text())
    mm, dim = raw["mm"], raw["dim"]
    # a quarter of the centre sticker: the column (side a, corners r) less the padding, by hand
    h = ((dim["columnMm"] - 2 * dim["gapMm"]) / 2 - dim["paddingMm"]) * mm
    rho = (dim["columnRoundMm"] - dim["paddingMm"]) * mm
    cut = (1 - np.pi / 4) * rho**2
    x_cut = (h - rho) + rho**3 / (6 * cut)
    assert abs(sh.centre_quarter - (h**3 / 2 - cut * x_cut) / (h * h - cut)) < 1e-4
    assert 0.45 < sh.star < 0.52                      # the star sits towards its corner
    assert abs(sh.gear[0]) < 1e-9 and sh.gear[1] < 0  # the long teeth point to the edge (-y)
    assert abs(sh.hub_z - 1 / np.cos(np.pi / 8)) < 1e-12


def test_vectors_point_at_the_stickers() -> None:
    u, c = G.coordinate_vectors(), G.coordinate_centroids()
    assert np.allclose(np.linalg.norm(u, axis=1), 1.0)
    cos = u[:120] @ u[:120].T
    np.fill_diagonal(cos, -1.0)
    assert np.degrees(np.arccos(cos.max())) > 2.0     # every colour position has its own direction
    assert np.array_equal(u[120:], u[96:120])         # a gear's rotation shares its gear's cap
    cells, sigma, sl = G.model_cells(), G.embedding(), G.slots()
    for i in range(G.N_FACE):
        cell = cells[sigma[i]]
        n = G.NORMAL[G._face_of_cell(cell)]
        if cell[0] == "corner" or sl.radial_kind[cell[1]] == "centre":
            assert abs(c[i] @ n - 1 - G.sticker_shapes().lift) < 1e-12        # on the face plane
        else:                                         # an edge cell leans to its own face
            other = [f for f in G.FACES if f != G._face_of_cell(cell) and abs(sl.radial_dir[cell[1]] @ G.NORMAL[f]) > 0.5]
            assert u[i] @ n > u[i] @ G.NORMAL[other[0]]
    for j in range(G.N_GEAR):                         # a cap centroid lies within 2 deg of its gear's axis
        assert np.degrees(np.arccos(u[G.N_FACE + j] @ sl.gear_dir[G.gear_slot(j)])) < 2.0


def test_face_turns_carry_rigid_stickers_about_their_axis() -> None:
    """A face layer turns +90 deg about the move's axis: its stickers' centroids land on the destinations' centroids.
    (The ring's 45 deg sends a centre slot to an edge slot, whose sticker is another shape.)"""
    idx, _ = md.build_tables()
    c, cells, sigma = G.coordinate_centroids(), G.model_cells(), G.embedding()
    axes = G.move_axes()
    assert np.array_equal(axes[0], [0, -1, 0]) and np.array_equal(axes[1], [0, 1, 0])
    for m, (face, d) in enumerate(G.MOVES):
        t = G.turn(face, d)
        rot = G.axis_angle(axes[m], np.pi / 2)
        assert np.allclose(rot, t.face_rot)
        for i in range(G.N_FACE + G.N_GEAR):
            dest = int(np.flatnonzero(idx[m] == i)[0])          # the content of i moves to dest
            cell = cells[sigma[i]]
            in_layer = (cell[0] == "corner" and t.corner_moved[cell[1]]) or \
                       (cell[0] == "radial" and t.radial_moved[cell[1]] and sl_layer(t, cell[1], face)) or \
                       (cell[0] == "gear" and t.gear_moved[cell[1]] and G.slots().gear_dir[cell[1]] @ G.NORMAL[face] > 0.2)
            if in_layer:
                assert np.allclose(rot @ c[i], c[dest])


def sl_layer(t: G.Turn, slot: int, face: str) -> bool:
    return G.slots().radial_dir[slot] @ G.NORMAL[face] > 0.2
