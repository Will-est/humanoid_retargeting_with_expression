"""Plan a centre-of-mass path that remains inside the feet's support region.

Using a jerk-driven quadratic program, this stage nudges the horizontal CoM
just enough to keep its zero-moment point (ZMP) inside each frame's support
polygon, while a heavily penalized slack variable ensures the problem stays
feasible across abrupt foot-contact transitions.
"""

from __future__ import annotations

import numpy as np
import osqp
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull

from ..math_physics.kinematics import Kinematics, yaw_only
from ..tools.reference import CONTROL_HZ

# Physical constants for the 50 Hz inverted-pendulum ZMP model.
G = 9.81

DT = 1.0 / CONTROL_HZ

# Geometric thresholds (in metres) for deciding when a foot is on the floor,
# placing its ankle at sole height, and shrinking the support hull for margin.
CONTACT_TOL = 0.025
SOLE_TO_ANKLE = 0.035
ZMP_MARGIN = 0.015

# Savitzky-Golay window length (in frames) used to estimate clean second
# derivatives for CoM height and horizontal acceleration.
SMOOTH = 15

# Quadratic-program weights balancing CoM tracking fidelity against smooth
# jerk inputs and strict adherence to the support polygon.
W_COM, W_JERK, W_SLACK = 1.0, 1e-6, 1e4


def find_supports(kin: Kinematics, poses: np.ndarray):
    """Find contacts, foot targets, support polygons, and CoM height per frame.

    Args:
        kin: Robot kinematics model.
        poses: Full MuJoCo poses, one per frame.

    Returns:
        Contact flags, foot targets, support polygons, CoM positions, and CoM
        heights above the floor.
    """
    T = len(poses)

    contact, foot_targets, polys = np.zeros((T, 2), bool), [], []

    com, floor = np.zeros((T, 3)), np.zeros(T)

    # Walk through every reference frame to extract its CoM, ground contacts,
    # flattened foot goals, and convex support region.
    for k, q in enumerate(poses):
        kin.set_pose(q)

        com[k] = kin.com()

        # Find the lowest sole geom on each foot; treat the lower of the two as
        # the local floor height and mark any foot within CONTACT_TOL as grounded.
        low = [min(kin.d.geom_xpos[g][2] - kin.m.geom_size[g][0] for g in kin.soles[f]) for f in kin.feet]

        floor[k] = min(low)

        contact[k] = [z < floor[k] + CONTACT_TOL for z in low]

        # Build the per-foot IK goals: swinging feet keep their reference pose,
        # while grounded feet are leveled to yaw-only at ankle height and their
        # sole contact points are projected onto the floor plane.
        targets, corners = [], []

        for i, f in enumerate(kin.feet):
            p, R = kin.d.xpos[f].copy(), kin.rotation(f)

            if contact[k, i]:
                R = yaw_only(R)

                p[2] = floor[k] + SOLE_TO_ANKLE

                corners.append(p[:2] + (kin.sole_offset[f] @ R.T)[:, :2])

            targets.append((p, R))

        foot_targets.append(targets)

        # Wrap all grounded sole points in a 2D convex hull and store its edges
        # as linear half-planes (A @ point <= b) ready for the QP constraints.
        edges = ConvexHull(np.vstack(corners)).equations

        polys.append((edges[:, :2].copy(), -edges[:, 2].copy()))

    return contact, foot_targets, polys, com, com[:, 2] - floor


def _zmp_gain(h: np.ndarray) -> np.ndarray:
    """Compute the height-dependent coefficient in the ZMP equation.

    Args:
        h: Centre-of-mass height above the floor for each frame.

    Returns:
        The coefficient ``beta`` in ``ZMP = CoM - beta * acceleration``.
    """
    # Estimate vertical CoM acceleration smoothly and guard the denominator
    # against near-freefall values so the ZMP gain stays well-conditioned.
    h_acc = savgol_filter(h, SMOOTH, 3, deriv=2, delta=DT)

    return h / np.maximum(G + h_acc, 0.3 * G)


def zmp(com_xy: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Estimate the zero-moment point from horizontal CoM motion.

    Args:
        com_xy: Horizontal CoM positions with shape ``(T, 2)``.
        h: CoM heights above the floor with shape ``(T,)``.

    Returns:
        Horizontal ZMP positions with shape ``(T, 2)``.
    """
    # Differentiate the horizontal CoM path smoothly, then subtract the
    # height-scaled inertial term to obtain the corresponding ZMP trajectory.
    acc = savgol_filter(com_xy, SMOOTH, 3, deriv=2, delta=DT, axis=0)

    return com_xy - _zmp_gain(h)[:, None] * acc


def plan_com(com_xy: np.ndarray, h: np.ndarray, polys: list) -> np.ndarray:
    """Plan a CoM path close to the reference with ZMP inside support polygons.

    Args:
        com_xy: Reference horizontal CoM path with shape ``(T, 2)``.
        h: CoM heights above the floor with shape ``(T,)``.
        polys: Per-frame support polygons as ``(A, b)`` pairs, where
            ``A @ point <= b`` describes the polygon.

    Returns:
        Planned horizontal CoM positions with shape ``(T, 2)``.
    """
    T = len(com_xy)

    # Precompute the per-frame ZMP gain and the discrete triple-integrator
    # dynamics that advance [position, velocity, acceleration] under constant jerk.
    beta = _zmp_gain(h)

    A = np.array([[1, DT, DT**2 / 2], [0, 1, DT], [0, 0, 1]])

    B = np.array([DT**3 / 6, DT**2 / 2, DT])

    # Lay out a single flat decision vector holding all per-frame x/y states,
    # the interval jerks between consecutive frames, and one shared slack per frame.
    n_states, n_jerks = 6 * T, 2 * (T - 1)

    n = n_states + n_jerks + T

    def state(k, axis, order):
        return 6 * k + 3 * axis + order

    def jerk(k, axis):
        return n_states + 2 * k + axis

    def slack(k):
        return n_states + n_jerks + k

    # Build the diagonal quadratic objective (0.5 * x^T P x + q^T x) to pull
    # positions toward the reference CoM, regularize jerk, and heavily penalize slack.
    P, q = np.zeros(n), np.zeros(n)

    for k in range(T):
        for axis in range(2):
            P[state(k, axis, 0)] = 2 * W_COM

            q[state(k, axis, 0)] = -2 * W_COM * com_xy[k, axis]

        P[slack(k)] = 2 * W_SLACK

    P[n_states : n_states + n_jerks] = 2 * W_JERK

    # Accumulate linear equality and inequality constraints in sparse triplet form.
    rows, cols, vals, low, high = [], [], [], [], []

    def constrain(terms, lo, hi):
        for col, value in terms:
            rows.append(len(low))

            cols.append(col)

            vals.append(value)

        low.append(lo)

        high.append(hi)

    # First, pin the opening frame's position, finite-difference velocity, and
    # zero initial acceleration so the trajectory launches smoothly from the reference.
    v0 = (com_xy[1] - com_xy[0]) / DT

    for axis in range(2):
        for order, value in enumerate([com_xy[0, axis], v0[axis], 0.0]):
            constrain([(state(0, axis, order), 1.0)], value, value)

    # Next, chain the triple-integrator dynamics across every adjacent frame pair
    # so positions, velocities, and accelerations stay mutually consistent.
    for k in range(T - 1):
        for axis in range(2):
            for i in range(3):
                terms = [(state(k + 1, axis, i), 1.0), (jerk(k, axis), -B[i])]

                terms += [(state(k, axis, j), -A[i, j]) for j in range(3) if A[i, j] != 0]

                constrain(terms, 0.0, 0.0)

    # Finally, enforce the balance constraints: at each frame, keep the ZMP
    # (position - beta * acceleration) inside the support polygon inset by
    # ZMP_MARGIN, allowing only nonnegative slack if a transition is otherwise infeasible.
    for k, (edges, offsets) in enumerate(polys):
        for (nx, ny), offset in zip(edges, offsets - ZMP_MARGIN):
            constrain(
                [
                    (state(k, 0, 0), nx),
                    (state(k, 0, 2), -beta[k] * nx),
                    (state(k, 1, 0), ny),
                    (state(k, 1, 2), -beta[k] * ny),
                    (slack(k), -1.0),
                ],
                -np.inf,
                offset,
            )

        constrain([(slack(k), 1.0)], 0.0, np.inf)

    # Solve the sparse QP with OSQP and unpack the optimized horizontal CoM path.
    solver = osqp.OSQP()

    solver.setup(
        sparse.diags(P).tocsc(),
        q,
        sparse.csc_matrix((vals, (rows, cols)), shape=(len(low), n)),
        np.array(low),
        np.array(high),
        verbose=False,
        eps_abs=1e-6,
        eps_rel=1e-6,
        max_iter=20000,
        polishing=True,
    )

    result = solver.solve()

    if result.info.status not in ("solved", "solved inaccurate"):
        raise RuntimeError(f"CoM plan failed: {result.info.status}")

    return np.array([[result.x[state(k, axis, 0)] for axis in range(2)] for k in range(T)])
