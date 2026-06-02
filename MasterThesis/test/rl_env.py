"""
rl_env.py
=========
Generalised PCB placement environment — Gymnasium-compatible.

Works with any small-to-medium power electronics circuit.
No component references are hardcoded — all roles are auto-detected
from footprint names and schematic annotations.

── PLACEMENT CONSTRAINTS (JLCPCB-grounded) ──────────────────────────────────
  Hard constraints (large fixed penalties):
    1. No component courtyard overlaps            (penalty -50)
    2. All components within board boundary       (penalty -50)
    3. Connectors touching the board edge         (penalty -10 if not)

  Soft constraints (shaped gradient rewards):
    4. Switching loop area minimisation           (if SW loop annotated)
    5. Ratsnest (weighted centre-to-centre) min   (uses graph edge weights)
    6. Connector keepaway for SW+IC components
    7. IC clearance bubble (non-SW stay away)

  JLCPCB manufacturing values used:
    board_edge_clearance_mm      = 0.5   (preferred; absolute min = 0.2)
    min_component_clearance_mm   = 0.2   (handled by COURTYARD_BUFFER in graph.py)
    connector_edge_snap_margin   = 0.5   (flush placement with gap)
    connector_separation_gap_mm  = 3.0   (between two connectors on same edge)

── CONNECTOR DETECTION (auto) ────────────────────────────────────────────────
  Any footprint whose library name starts with "Connector" or "Conn_"
  is treated as an edge connector.  Reference prefixes J and P are also
  recognised.  H-prefixed refs with "Header" in the footprint name are
  treated as edge headers (common for PinHeader connectors).

── SW LOOP DETECTION (from schematic annotation) ─────────────────────────────
  Components annotated with   (property "loop_group" "SW" ...)   in the
  .kicad_sch file are grouped as the switching loop.

Geometry — critical:
  All courtyards use OFFSET-AWARE rectangles. Component "position" is the
  component origin (0,0 in footprint space), not the courtyard centre.
  Courtyard spans: (x + x_off ± w/2, y + y_off ± h/2).

Algorithm: A2C from stable-baselines3.
State:  [x_norm, y_norm, is_placed] × n_components
Action: discrete grid cell index
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pathlib import Path


# ═════════════════════════════════════════════════════════════════════════════
#  JLCPCB MANUFACTURING CONSTRAINTS
# ═════════════════════════════════════════════════════════════════════════════

# Board-edge to component courtyard clearance (JLCPCB preferred: 0.5 mm)
BOARD_EDGE_CLEARANCE_MM     = 0.5

# Snap gap: connector body flush with board edge plus this margin
CONNECTOR_EDGE_SNAP_MARGIN  = 0.5

# Minimum separation between two connectors placed on the same edge
CONNECTOR_SEPARATION_GAP_MM = 3.0

# ── Soft-constraint distances ─────────────────────────────────────────────────

# Distance within which non-SW components receive a penalty for crowding an IC
IC_CLEARANCE_MM      = 8.0

# Distance within which SW+IC components are penalised for being near connectors
CONNECTOR_KEEPAWAY_MM = 6.0

# ── Reward weights ────────────────────────────────────────────────────────────
W_OVERLAP     = 50.0
W_BOUNDARY    = 50.0
W_CONN_EDGE   = 10.0
W_SW_LOOP     = 5.0
W_RATSNEST    = 3.0

EPSILON = 1e-3   # numerical tolerance for overlap detection


# ═════════════════════════════════════════════════════════════════════════════
#  ROLE DETECTION  (footprint-based, ref-prefix-based)
# ═════════════════════════════════════════════════════════════════════════════

# Keywords in the footprint LIBRARY name that identify a connector footprint
_CONNECTOR_LIB_KEYWORDS = ("connector", "conn_")

# Keywords in the footprint NAME that identify a connector when ref starts 'H'
_HEADER_FP_KEYWORDS = ("pinheader", "header", "terminal")

# Keywords in the footprint name that identify a large IC (needs clearance)
_IC_FP_KEYWORDS = (
    "soic", "qfp", "qfn", "lqfp", "tqfp", "plcc",
    "to-263", "to263", "to-220", "to220", "to-247",
    "sot-23", "sot23", "sop-", "dip",
)


def _detect_connectors(G) -> set:
    """
    Return the set of connector refs: footprint library starts with
    'Connector' / 'Conn_', or ref prefix is J/P, or H-prefix with header fp.
    """
    connectors = set()
    for ref, data in G.nodes(data=True):
        fp_full = data.get("footprint_full", "").lower()
        fp      = data.get("footprint",      "").lower()
        lib     = fp_full.split(":")[0] if ":" in fp_full else fp_full

        by_lib = any(lib.startswith(k) for k in _CONNECTOR_LIB_KEYWORDS)
        by_ref = ref and ref[0].upper() in ("J", "P")
        by_h   = (ref and ref[0].upper() == "H" and
                  any(k in fp for k in _HEADER_FP_KEYWORDS))

        if by_lib or by_ref or by_h:
            connectors.add(ref)
    return connectors


def _detect_ics(G) -> set:
    """
    Return refs of large ICs: ref prefix 'U', or IC-class footprint keyword.
    These components need routing clearance from non-SW neighbours.
    """
    ics = set()
    for ref, data in G.nodes(data=True):
        fp = data.get("footprint", "").lower()
        if ref and ref[0].upper() == "U":
            ics.add(ref)
        elif any(k in fp for k in _IC_FP_KEYWORDS):
            ics.add(ref)
    return ics


def _build_placement_order(G, connector_refs: set, sw_loop: list) -> list:
    """
    Build component placement order:
      1. Connectors first  — placed as fixed edge anchors
      2. SW loop next      — clustered tightly for low parasitic inductance
      3. Remaining by graph degree descending — most-connected first
    """
    placed  = set()
    order   = []

    for ref in connector_refs:
        if ref in G.nodes():
            order.append(ref)
            placed.add(ref)

    for ref in sw_loop:
        if ref in G.nodes() and ref not in placed:
            order.append(ref)
            placed.add(ref)

    rest = sorted(
        [n for n in G.nodes() if n not in placed],
        key=lambda n: G.degree(n),
        reverse=True,
    )
    order.extend(rest)
    return order


# ── Connector rotation helpers ────────────────────────────────────────────────

# Base rotation when the connector's wire-entry faces the top edge.
# Adjust in pcb_export.py if a specific footprint faces a different direction.
CONNECTOR_BASE_ROTATION = 0

EDGE_ROTATION_OFFSET = {
    "top":    0,
    "right":  90,
    "bottom": 180,
    "left":   270,
}


def _connector_rotation_for_edge(ref: str, edge: str) -> int:
    offset = EDGE_ROTATION_OFFSET.get(edge, 0)
    return int((CONNECTOR_BASE_ROTATION + offset) % 360)


# ═════════════════════════════════════════════════════════════════════════════
#  ENVIRONMENT
# ═════════════════════════════════════════════════════════════════════════════

class PCBPlacementEnv(gym.Env):
    """
    Generalised PCB placement environment for power electronics circuits.

    Accepts any KiCad-extracted component graph.  All placement roles
    (connectors, ICs, SW-loop members) are inferred automatically from
    footprint names and schematic loop_group annotations.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, G, component_data: dict, grid_step_mm: float = 1.0):
        super().__init__()

        self.G         = G
        self.board_w   = component_data["board"]["width_mm"]
        self.board_h   = component_data["board"]["height_mm"]
        self.comp_data = component_data["components"]
        self.grid_step = grid_step_mm

        # Grid dimensions
        self.grid_cols = int(np.floor(self.board_w / self.grid_step))
        self.grid_rows = int(np.floor(self.board_h / self.grid_step))
        self.n_cells   = self.grid_cols * self.grid_rows

        # ── Auto-detect component roles ────────────────────────────────────
        self.connector_refs = _detect_connectors(G)
        self.ic_refs        = _detect_ics(G)
        self.sw_loop        = [n for n, d in G.nodes(data=True)
                               if d.get("loop_group") == "SW"]

        # SW + IC refs must keep away from connectors (they route to the edge)
        self.connector_keepaway_refs = (
            (set(self.sw_loop) | self.ic_refs) - self.connector_refs
        )

        # SW group and connectors are exempt from IC clearance
        # (they're the very components that need to be near the IC)
        self.ic_clearance_exceptions = set(self.sw_loop) | self.connector_refs

        # ── Placement order ────────────────────────────────────────────────
        self.components   = _build_placement_order(G, self.connector_refs, self.sw_loop)
        self.n_components = len(self.components)

        # Sizes and offsets — read from graph node attributes (2% buffered)
        self.sizes = {
            ref: (data["width_mm"], data["height_mm"])
            for ref, data in G.nodes(data=True)
        }
        self.offsets = {
            ref: (data.get("x_offset", 0.0), data.get("y_offset", 0.0))
            for ref, data in G.nodes(data=True)
        }

        # Normalisation constants
        self._max_ratsnest = self._compute_max_ratsnest()
        self._board_area   = self.board_w * self.board_h

        # Spaces
        self.action_space = spaces.Discrete(self.n_cells)
        self.observation_space = spaces.Box(
            low   = 0.0,
            high  = 1.0,
            shape = (self.n_components * 3,),
            dtype = np.float32,
        )

        print(f"\n[env] PCBPlacementEnv initialised")
        print(f"[env] Board      : {self.board_w:.2f} × {self.board_h:.2f} mm")
        print(f"[env] Grid       : {self.grid_cols} × {self.grid_rows} "
              f"({self.n_cells} cells, step={self.grid_step}mm)")
        print(f"[env] Components : {self.n_components} → {self.components}")
        print(f"[env] Connectors : {sorted(self.connector_refs)}")
        print(f"[env] SW loop    : {self.sw_loop}")
        print(f"[env] ICs        : {sorted(self.ic_refs)}")
        print(f"[env] Edge clearance (JLCPCB): {BOARD_EDGE_CLEARANCE_MM} mm")

        self.reset()

    # ── RESET ─────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.positions       = {}
        self.rotations       = {}
        self._connector_edge = {}   # ref → edge name, used by pcb_export
        self.current_step    = 0
        self.episode_reward  = 0.0
        self.placement_log   = []
        return self._get_obs(), {}

    # ── STEP ──────────────────────────────────────────────────────────────

    def step(self, action: int):
        ref = self.components[self.current_step]
        w, h = self.sizes.get(ref, (1.0, 1.0))

        # Convert action (cell index) → mm position (cell centre)
        col = action % self.grid_cols
        row = action // self.grid_cols
        x   = (col + 0.5) * self.grid_step
        y   = (row + 0.5) * self.grid_step

        # Connectors: snap to nearest board edge
        # Interior components: clamp within board with JLCPCB edge clearance
        if ref in self.connector_refs:
            x, y, rotation = self._snap_connector_to_edge(ref, x, y, w, h)
        else:
            rotation = 0
            x_off, y_off = self.offsets.get(ref, (0.0, 0.0))
            margin = BOARD_EDGE_CLEARANCE_MM  # JLCPCB: 0.5 mm preferred

            # Offset-aware clamp — courtyard edge stays inside board + margin
            x_lo = margin + w/2 - x_off
            x_hi = self.board_w - margin - w/2 - x_off
            y_lo = margin + h/2 - y_off
            y_hi = self.board_h - margin - h/2 - y_off
            x = np.clip(x, x_lo, x_hi) if x_lo < x_hi else self.board_w / 2
            y = np.clip(y, y_lo, y_hi) if y_lo < y_hi else self.board_h / 2

        # Resolve overlaps via spiral search
        x, y = self._resolve_overlap(ref, x, y, w, h, rotation)

        self.positions[ref] = (x, y)
        self.rotations[ref] = rotation

        reward = self._compute_reward(ref, x, y, w, h, rotation)
        self.episode_reward += reward
        self.placement_log.append((ref, x, y, rotation, reward))

        self.current_step += 1
        done = (self.current_step >= self.n_components)

        info = {
            "ref":            ref,
            "position":       (x, y),
            "rotation":       rotation,
            "step_reward":    reward,
            "episode_reward": self.episode_reward,
        }

        return self._get_obs(), reward, done, False, info

    # ── REWARD ────────────────────────────────────────────────────────────

    def _compute_reward(self, ref, x, y, w, h, rotation) -> float:
        reward = 0.0

        # ── Hard constraints ──────────────────────────────────────────────
        if self._has_overlap(ref, x, y, w, h, rotation):
            reward -= W_OVERLAP

        if not self._within_boundary(ref, x, y, w, h, rotation):
            reward -= W_BOUNDARY

        if ref in self.connector_refs:
            if not self._connector_on_edge(ref, x, y, w, h):
                reward -= W_CONN_EDGE

        # ── Soft constraints ──────────────────────────────────────────────

        # Connector keepaway for SW+IC components
        if self.connector_refs and ref in self.connector_keepaway_refs:
            reward += self._keepaway_reward(ref, x, y)

        # IC clearance bubble — non-SW/non-connector components keep distance
        if ref not in self.ic_clearance_exceptions:
            reward += self._ic_clearance_reward(ref, x, y)

        # SW loop area minimisation (only once all SW members are placed)
        if self.sw_loop and all(r in self.positions for r in self.sw_loop):
            reward += self._sw_loop_reward()

        # Ratsnest (weighted centre-to-centre distances)
        reward += self._ratsnest_reward()

        return reward

    def _sw_loop_reward(self) -> float:
        """Bounding-box area of SW loop — O(n), avoids ConvexHull overhead."""
        pts = [self.positions[r] for r in self.sw_loop if r in self.positions]
        if len(pts) < 2:
            return 0.0

        xs   = [p[0] for p in pts]
        ys   = [p[1] for p in pts]
        area = max((max(xs) - min(xs)) * (max(ys) - min(ys)), 1e-6)
        return -W_SW_LOOP * (area / self._board_area)

    def _ratsnest_reward(self) -> float:
        """Weighted centre-to-centre distance between connected components."""
        total = 0.0
        for u, v, data in self.G.edges(data=True):
            if u in self.positions and v in self.positions:
                x1, y1 = self.positions[u]
                x2, y2 = self.positions[v]
                dist   = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                total += data.get("weight", 1) * dist

        if self._max_ratsnest > 0:
            return -W_RATSNEST * (total / self._max_ratsnest)
        return 0.0

    def _compute_max_ratsnest(self) -> float:
        max_dist = np.sqrt(self.board_w**2 + self.board_h**2)
        return sum(d.get("weight", 1) for _, _, d in self.G.edges(data=True)) * max_dist

    def _keepaway_reward(self, ref, x, y) -> float:
        """Penalise SW+IC components within keepaway distance of connectors."""
        penalty = 0.0
        for conn_ref in self.connector_refs:
            if conn_ref not in self.positions:
                continue
            cx, cy = self.positions[conn_ref]
            dist   = np.sqrt((x - cx)**2 + (y - cy)**2)
            if dist < CONNECTOR_KEEPAWAY_MM:
                penalty -= W_CONN_EDGE * (1.0 - dist / CONNECTOR_KEEPAWAY_MM)
        return penalty

    def _ic_clearance_reward(self, ref, x, y) -> float:
        """Penalise non-exempt components crowding any large IC."""
        penalty = 0.0
        for ic_ref in self.ic_refs:
            if ic_ref == ref or ic_ref not in self.positions:
                continue
            ix, iy = self.positions[ic_ref]
            dist   = np.sqrt((x - ix)**2 + (y - iy)**2)
            if dist < IC_CLEARANCE_MM:
                penalty -= W_CONN_EDGE * (1.0 - dist / IC_CLEARANCE_MM)
        return penalty

    # ── GEOMETRY (offset-aware throughout) ────────────────────────────────

    def _get_rect(self, ref, x, y, w, h, rotation):
        """
        Return (x_min, y_min, x_max, y_max) of a component's courtyard
        in BOARD coordinates.

        x, y = component ORIGIN position on board.
        Courtyard centre = origin + ROTATED offset.

        KiCad CLOCKWISE rotation convention:
          0°:   (x_off, y_off)      → no change
          90°:  (y_off, -x_off)     → swap w/h
         180°:  (-x_off, -y_off)    → flip both
         270°:  (-y_off, x_off)     → swap w/h
        """
        x_off, y_off = self.offsets.get(ref, (0.0, 0.0))

        if rotation == 90:
            w, h         = h, w
            x_off, y_off = y_off, -x_off
        elif rotation == 180:
            x_off, y_off = -x_off, -y_off
        elif rotation == 270:
            w, h         = h, w
            x_off, y_off = -y_off, x_off

        cx = x + x_off
        cy = y + y_off

        return (cx - w/2 + EPSILON,
                cy - h/2 + EPSILON,
                cx + w/2 - EPSILON,
                cy + h/2 - EPSILON)

    def _rects_overlap(self, r1, r2) -> bool:
        return not (r1[2] <= r2[0] or r2[2] <= r1[0] or
                    r1[3] <= r2[1] or r2[3] <= r1[1])

    def _has_overlap(self, ref, x, y, w, h, rotation) -> bool:
        new_rect = self._get_rect(ref, x, y, w, h, rotation)
        for placed_ref, (px, py) in self.positions.items():
            if placed_ref == ref:
                continue
            pw, ph = self.sizes.get(placed_ref, (1.0, 1.0))
            pr     = self.rotations.get(placed_ref, 0)
            if self._rects_overlap(new_rect,
                                   self._get_rect(placed_ref, px, py, pw, ph, pr)):
                return True
        return False

    def _within_boundary(self, ref, x, y, w, h, rotation) -> bool:
        x_min, y_min, x_max, y_max = self._get_rect(ref, x, y, w, h, rotation)
        return (x_min >= 0 and y_min >= 0 and
                x_max <= self.board_w and y_max <= self.board_h)

    def _connector_on_edge(self, ref, x, y, w, h) -> bool:
        """True if connector courtyard touches at least one board edge."""
        x_min, y_min, x_max, y_max = self._get_rect(ref, x, y, w, h, 0)
        tol = 1.0
        return (x_min <= tol or x_max >= self.board_w - tol or
                y_min <= tol or y_max >= self.board_h - tol)

    def _nearest_edge(self, x, y) -> str:
        distances = {
            "left":   x,
            "right":  self.board_w - x,
            "top":    y,
            "bottom": self.board_h - y,
        }
        return min(distances, key=distances.get)

    # ── CONNECTOR SNAP (offset-aware, with separation enforcement) ────────

    def _snap_connector_to_edge(self, ref, x, y, w, h):
        """
        Snap connector to nearest board edge with rotation-aware geometry.

        Rotation is computed first so overlap/boundary checks in this episode
        step use the same rotated dimensions as the final PCB export.
        """
        target_edge = self._nearest_edge(x, y)
        self._connector_edge[ref] = target_edge

        rotation = _connector_rotation_for_edge(ref, target_edge)

        # Apply rotation to offset and dimensions (same transform as _get_rect)
        x_off, y_off = self.offsets.get(ref, (0.0, 0.0))
        eff_w, eff_h = w, h

        if rotation == 90:
            eff_w, eff_h = h, w
            x_off, y_off = y_off, -x_off
        elif rotation == 180:
            x_off, y_off = -x_off, -y_off
        elif rotation == 270:
            eff_w, eff_h = h, w
            x_off, y_off = -y_off, x_off

        # Snap so ROTATED courtyard edge sits flush with the board edge
        if target_edge == "left":
            x = eff_w / 2 - x_off + CONNECTOR_EDGE_SNAP_MARGIN
        elif target_edge == "right":
            x = self.board_w - eff_w / 2 - x_off - CONNECTOR_EDGE_SNAP_MARGIN
        elif target_edge == "top":
            y = eff_h / 2 - y_off + CONNECTOR_EDGE_SNAP_MARGIN
        elif target_edge == "bottom":
            y = self.board_h - eff_h / 2 - y_off - CONNECTOR_EDGE_SNAP_MARGIN

        # Along-edge clamp
        if target_edge in ("left", "right"):
            y_lo = eff_h / 2 - y_off
            y_hi = self.board_h - eff_h / 2 - y_off
            y = np.clip(y, y_lo, y_hi) if y_lo < y_hi else self.board_h / 2
        else:
            x_lo = eff_w / 2 - x_off
            x_hi = self.board_w - eff_w / 2 - x_off
            x = np.clip(x, x_lo, x_hi) if x_lo < x_hi else self.board_w / 2

        # Enforce separation from other connectors on the same edge
        for other_ref in self.connector_refs:
            if other_ref == ref or other_ref not in self.positions:
                continue
            if self._connector_edge.get(other_ref) != target_edge:
                continue

            ox, oy = self.positions[other_ref]
            ow, oh = self.sizes.get(other_ref, (1.0, 1.0))

            if target_edge in ("left", "right"):
                min_sep = (eff_h + oh) / 2 + CONNECTOR_SEPARATION_GAP_MM
                if abs(y - oy) < min_sep:
                    y = oy + min_sep if y >= oy else oy - min_sep
                    y = np.clip(y, eff_h / 2 - y_off,
                                self.board_h - eff_h / 2 - y_off)
            else:
                min_sep = (eff_w + ow) / 2 + CONNECTOR_SEPARATION_GAP_MM
                if abs(x - ox) < min_sep:
                    x = ox + min_sep if x >= ox else ox - min_sep
                    x = np.clip(x, eff_w / 2 - x_off,
                                self.board_w - eff_w / 2 - x_off)

        return x, y, rotation

    # ── OVERLAP RESOLUTION (spiral search) ────────────────────────────────

    def _resolve_overlap(self, ref, x, y, w, h, rotation,
                         max_attempts=50) -> tuple:
        """Search outward in a spiral for a non-overlapping valid position."""
        if not self._has_overlap(ref, x, y, w, h, rotation):
            return x, y

        step = self.grid_step
        for attempt in range(max_attempts):
            for dx, dy in self._spiral_offsets(attempt + 1):
                nx, ny = x + dx * step, y + dy * step
                if (self._within_boundary(ref, nx, ny, w, h, rotation) and
                        not self._has_overlap(ref, nx, ny, w, h, rotation)):
                    return nx, ny

        return x, y   # failed — original position returned, penalty will apply

    @staticmethod
    def _spiral_offsets(radius: int):
        offsets = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if max(abs(dx), abs(dy)) == radius:
                    offsets.append((dx, dy))
        return offsets

    # ── OBSERVATION / RENDER ──────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(self.n_components * 3, dtype=np.float32)
        for i, ref in enumerate(self.components):
            if ref in self.positions:
                x, y = self.positions[ref]
                obs[i*3]   = x / self.board_w
                obs[i*3+1] = y / self.board_h
                obs[i*3+2] = 1.0
        return obs

    def render(self):
        print(f"\n[env] Step {self.current_step}/{self.n_components}")
        for ref, (x, y) in self.positions.items():
            rot = self.rotations.get(ref, 0)
            grp = self.G.nodes[ref].get("loop_group") or "-"
            role = ("CONN" if ref in self.connector_refs else
                    "IC"   if ref in self.ic_refs        else
                    "SW"   if ref in self.sw_loop        else "")
            print(f"  {ref:<6} ({x:5.2f},{y:5.2f}) mm  "
                  f"rot={rot:3d}°  group={grp:<6} {role}")
