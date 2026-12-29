"""Stage 1 of retargeting: a centre-of-mass path that the feet can support."""

# Lets type hints use names that are defined further down.
from __future__ import annotations

# Installed packages.
import numpy as np
import osqp
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull

# Our own code.
from .kinematics import Kinematics, yaw_only
from .reference import CONTROL_HZ

# Gravity (m/s^2).
G = 9.81

# The time between two frames (s).
DT = 1.0 / CONTROL_HZ

# Contact: a foot is down if its lowest point is within CONTACT_TOL (m) of the lowest foot. SOLE_TO_ANKLE is the height
# of the ankle link above the sole. ZMP_MARGIN is how far inside the support polygon the ZMP must stay.

# In metres, like the two below.
CONTACT_TOL = 0.025

# Used to put a foot flat on the floor.
SOLE_TO_ANKLE = 0.035

# Some room for errors.
ZMP_MARGIN = 0.015

# Savitzky-Golay window (frames) for CoM accelerations.
SMOOTH = 15

# CoM plan cost: distance to the reference CoM, jerk, and leaving the support polygon. The last is a heavy penalty
# instead of a hard limit, so a frame where the contacts change cannot make the problem unsolvable.
W_COM, W_JERK, W_SLACK = 1.0, 1e-6, 1e4


def find_supports(kin: Kinematics, poses: np.ndarray):
    """For each frame: which feet are down, where each foot should be, the support polygon, the CoM and its height."""

    # The number of frames.
    T = len(poses)

    # Which feet are down, their targets, and the support polygons.
    contact, foot_targets, polys = np.zeros((T, 2), bool), [], []

    # The CoM, and the height of the floor.
    com, floor = np.zeros((T, 3)), np.zeros(T)

    # Go through the motion frame by frame.
    for k, q in enumerate(poses):
        # Put the robot in this pose.
        kin.set_pose(q)

        # Where its mass is centred.
        com[k] = kin.com()

        # The lowest sole point defines the floor, and any foot close to it is in contact.

        # The lowest point of each foot. The sole points are small spheres, so subtract their radius.
        low = [min(kin.d.geom_xpos[g][2] - kin.m.geom_size[g][0] for g in kin.soles[f]) for f in kin.feet]

        # At least one foot always stands on the floor.
        floor[k] = min(low)

        # The other one may be in the air.
        contact[k] = [z < floor[k] + CONTACT_TOL for z in low]

        # A foot in contact is laid flat on the floor where the reference has it; its sole points span the polygon.

        # The goals for the feet, and the points they stand on.
        targets, corners = [], []

        # First the left foot, then the right.
        for i, f in enumerate(kin.feet):
            # Where the reference has it.
            p, R = kin.d.xpos[f].copy(), kin.rotation(f)

            # Only a foot that is down carries weight.
            if contact[k, i]:
                # Keep its heading, and drop any tilt.
                R = yaw_only(R)

                # Rest the sole on the floor.
                p[2] = floor[k] + SOLE_TO_ANKLE

                # Where the sole points touch the floor, seen from above.
                corners.append(p[:2] + (kin.sole_offset[f] @ R.T)[:, :2])

            # A foot in the air keeps the pose of the reference.
            targets.append((p, R))

        # Two targets per frame.
        foot_targets.append(targets)

        # The polygon as its edges: a point is inside if normal @ point <= offset for all of them.

        # The outline around all the points.
        edges = ConvexHull(np.vstack(corners)).equations

        # qhull gives normal @ point + d <= 0, so the offset is -d.
        polys.append((edges[:, :2].copy(), -edges[:, 2].copy()))

    # The last one is the height of the CoM above the floor.
    return contact, foot_targets, polys, com, com[:, 2] - floor


def _zmp_gain(h: np.ndarray) -> np.ndarray:
    """beta in ZMP = CoM - beta * CoM acceleration, for a CoM at height h(t)."""

    # How fast the height itself speeds up or slows down.
    h_acc = savgol_filter(h, SMOOTH, 3, deriv=2, delta=DT)

    # Dropping fast makes the robot nearly weightless, so keep the bottom from reaching zero.
    return h / np.maximum(G + h_acc, 0.3 * G)


# The zero moment point: where the floor pushes back. It must stay under the feet, or the robot tips.
def zmp(com_xy: np.ndarray, h: np.ndarray) -> np.ndarray:
    # The acceleration of the CoM, smoothed.
    acc = savgol_filter(com_xy, SMOOTH, 3, deriv=2, delta=DT, axis=0)

    # Speeding up one way moves the point the other way.
    return com_xy - _zmp_gain(h)[:, None] * acc


def plan_com(com_xy: np.ndarray, h: np.ndarray, polys: list) -> np.ndarray:
    """The CoM path (T, 2) closest to `com_xy` whose ZMP stays inside the shrunken support polygons."""

    # The number of frames.
    T = len(com_xy)

    # How strongly acceleration moves the ZMP, for each frame.
    beta = _zmp_gain(h)

    # Each axis is a triple integrator: position, velocity and acceleration, driven by jerk.

    # How the state carries over to the next frame.
    A = np.array([[1, DT, DT**2 / 2], [0, 1, DT], [0, 0, 1]])

    # What the jerk adds to it.
    B = np.array([DT**3 / 6, DT**2 / 2, DT])

    # Where each unknown sits in the QP: states first, then jerks, then one slack per frame.

    # Six per frame, for two axes. There is no jerk after the last frame.
    n_states, n_jerks = 6 * T, 2 * (T - 1)

    # The number of unknowns.
    n = n_states + n_jerks + T

    # Order 0 is position, 1 is velocity, 2 is acceleration.
    def state(k, axis, order):
        # Frame by frame, then axis by axis.
        return 6 * k + 3 * axis + order

    # The change in acceleration after frame k.
    def jerk(k, axis):
        # They come right after the states.
        return n_states + 2 * k + axis

    # How far frame k may leave the polygon.
    def slack(k):
        # They come last.
        return n_states + n_jerks + k

    # Cost: track the reference CoM, with small jerk and almost no slack.

    # OSQP minimises 1/2 x'Px + q'x. P is diagonal here, so a list is enough.
    P, q = np.zeros(n), np.zeros(n)

    # Every frame counts the same.
    for k in range(T):
        # Forward and sideways.
        for axis in range(2):
            # The square of the position...
            P[state(k, axis, 0)] = 2 * W_COM

            # ...and its product with the reference. Together they make the squared distance.
            q[state(k, axis, 0)] = -2 * W_COM * com_xy[k, axis]

        # Leaving the polygon is expensive.
        P[slack(k)] = 2 * W_SLACK

    # The jerk only has to be kept from growing wild.
    P[n_states : n_states + n_jerks] = 2 * W_JERK

    # Constraints, collected one row at a time as low <= sum(value * unknown) <= high.
    rows, cols, vals, low, high = [], [], [], [], []

    # Add one row. `terms` are pairs of an unknown and its value.
    def constrain(terms, lo, hi):
        # Most unknowns are not in the row, so store only the ones that are.
        for col, value in terms:
            # The row being added is the next free one.
            rows.append(len(low))

            # Which unknown.
            cols.append(col)

            # What it is multiplied by.
            vals.append(value)

        # The lower limit of the row.
        low.append(lo)

        # The upper limit of the row.
        high.append(hi)

    # Start where the reference starts, at its speed.

    # From the first two frames.
    v0 = (com_xy[1] - com_xy[0]) / DT

    # Forward and sideways.
    for axis in range(2):
        # Position, velocity and acceleration.
        for order, value in enumerate([com_xy[0, axis], v0[axis], 0.0]):
            # Equal limits fix the value.
            constrain([(state(0, axis, order), 1.0)], value, value)

    # Follow the integrator from each frame to the next.
    for k in range(T - 1):
        # Forward and sideways.
        for axis in range(2):
            # Position, velocity and acceleration.
            for i in range(3):
                # The next state, minus what the jerk adds...
                terms = [(state(k + 1, axis, i), 1.0), (jerk(k, axis), -B[i])]

                # ...minus what the current state carries over...
                terms += [(state(k, axis, j), -A[i, j]) for j in range(3) if A[i, j] != 0]

                # ...must be zero.
                constrain(terms, 0.0, 0.0)

    # Keep the ZMP on the inner side of every polygon edge, up to the slack.
    for k, (edges, offsets) in enumerate(polys):
        # One row per edge, moved inward by the margin.
        for (nx, ny), offset in zip(edges, offsets - ZMP_MARGIN):
            # The ZMP is position - beta * acceleration. Its distance along the normal must stay below the offset.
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

        # The slack only works one way.
        constrain([(slack(k), 1.0)], 0.0, np.inf)

    # Solve, and read the CoM positions back out of the unknowns.

    # A solver for problems of this kind.
    solver = osqp.OSQP()

    # Tight tolerances, because an error in the path shows up in every pose.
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

    # Find the best path.
    result = solver.solve()

    # An inaccurate solution is still good enough to follow.
    if result.info.status not in ("solved", "solved inaccurate"):
        # With the slack this should never happen.
        raise RuntimeError(f"CoM plan failed: {result.info.status}")

    # Only the positions matter to the next stage.
    return np.array([[result.x[state(k, axis, 0)] for axis in range(2)] for k in range(T)])
