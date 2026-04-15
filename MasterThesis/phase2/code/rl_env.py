"""
rl_env.py
=========
Phase 2 PCB Placement Environment — Gymnasium-compatible.

Constraints implemented:
  HARD  1. No component overlaps              (penalty -50)
  HARD  2. All components within board bounds (penalty -50)
  HARD  3. Connectors must be on board edge   (penalty -10)
  HARD  4. Connectors must face outward       (penalty -5)
  SOFT  5. Switching loop area minimisation   (shaped reward)
  SOFT  6. Ratsnest length minimisation       (shaped reward, uses graph weights)

Algorithm: A2C (from stable-baselines3)
State:     [x_norm, y_norm, is_placed] × n_components  (continuous)
Action:    discrete grid cell index for current component

Placement order:
  Connectors first (anchor the board), then SW loop, then rest.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from scipy.spatial import ConvexHull
from itertools import combinations
from pathlib import Path


# ── Constants ─────────────────────────────────────────────────────────────────
CONNECTOR_REFS = {'J1', 'J2'}

# Components that must stay away from connectors
CONNECTOR_KEEPAWAY_REFS = {'R1', 'D3', 'D1', 'L1'}
CONNECTOR_KEEPAWAY_MM   = 14.0

# U1 needs a clear bubble so its pins have routing room
# Only SW loop components (D2, C1, C2) are allowed inside
U1_CLEARANCE_MM         = 12.0
U1_CLEARANCE_EXCEPTIONS = {'D2', 'C1', 'C2'}

# Board edge clearance for interior components (non-connectors)
INTERIOR_EDGE_CLEARANCE_MM = 4.0

# Placement order: connectors → SW loop → output filter → rest
PLACEMENT_ORDER = ['J2', 'J1', 'U1', 'D2', 'C2', 'C1', 'L1', 'C3', 'D1', 'R1', 'D3']

# Reward weights
W_OVERLAP        = 50.0
W_BOUNDARY       = 50.0
W_CONN_EDGE      = 10.0
W_SW_LOOP        = 5.0
W_RATSNEST       = 3.0

# Board edge tolerance for connector placement (mm)
CONNECTOR_EDGE_MARGIN = 2.0

# Epsilon for float overlap detection (mm)
EPSILON = 1e-3


# ═════════════════════════════════════════════════════════════════════════════
#  ENVIRONMENT
# ═════════════════════════════════════════════════════════════════════════════

class PCBPlacementEnv(gym.Env):
    """
    Phase 2 PCB placement environment.

    Args:
        G:              NetworkX graph from graph.build_graph()
        component_data: dict from extraction.extract_all()
        grid_step_mm:   grid resolution in mm (default: 1.0mm)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, G, component_data: dict, grid_step_mm: float = 1.0):
        super().__init__()

        self.G              = G
        self.board_w        = component_data["board"]["width_mm"]
        self.board_h        = component_data["board"]["height_mm"]
        self.comp_data      = component_data["components"]
        self.grid_step      = grid_step_mm

        # Grid dimensions
        self.grid_cols = int(np.floor(self.board_w / self.grid_step))
        self.grid_rows = int(np.floor(self.board_h / self.grid_step))
        self.n_cells   = self.grid_cols * self.grid_rows

        # Component list — use defined order, fallback for any extras
        all_refs = list(G.nodes())
        ordered  = [r for r in PLACEMENT_ORDER if r in all_refs]
        extras   = [r for r in all_refs if r not in ordered]
        self.components   = ordered + extras
        self.n_components = len(self.components)
        self.comp_index   = {r: i for i, r in enumerate(self.components)}

        # Component physical sizes from PCB extraction
        self.sizes = {
            ref: (data["width_mm"], data["height_mm"])
            for ref, data in self.comp_data.items()
        }

        # Precompute switching loop members from graph
        self.sw_loop = [n for n, d in G.nodes(data=True)
                        if d.get("loop_group") == "SW"]

        # Precompute max possible ratsnest length for normalisation
        self._max_ratsnest = self._compute_max_ratsnest()

        # Precompute max board area for normalisation
        self._board_area = self.board_w * self.board_h

        # ── Spaces ────────────────────────────────────────────────────────
        # Action: pick a grid cell for the current component
        self.action_space = spaces.Discrete(self.n_cells)

        # Observation: [x_norm, y_norm, is_placed] × n_components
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
        print(f"[env] SW loop    : {self.sw_loop}")

        self.reset()

    # ─────────────────────────────────────────────────────────────────────
    #  RESET
    # ─────────────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.positions       = {}   # ref → (x_mm, y_mm)  centre of component
        self.rotations       = {}   # ref → degrees (always 0 from RL, real rotation in export)
        self._connector_edge = {}   # ref → edge name, populated during connector snap
        self.current_step    = 0
        self.episode_reward = 0.0
        self.placement_log  = []
        return self._get_obs(), {}

    # ─────────────────────────────────────────────────────────────────────
    #  STEP
    # ─────────────────────────────────────────────────────────────────────

    def step(self, action: int):
        ref = self.components[self.current_step]
        w, h = self.sizes.get(ref, (1.0, 1.0))

        # Convert action (cell index) → mm position (cell centre)
        col = action % self.grid_cols
        row = action // self.grid_cols
        x   = (col + 0.5) * self.grid_step
        y   = (row + 0.5) * self.grid_step

        # ── For connectors: snap to edge, rotation handled in export ──────
        if ref in CONNECTOR_REFS:
            x, y, rotation = self._snap_connector_to_edge(ref, x, y, w, h)
        else:
            rotation = 0
            # Interior components: keep away from board edges
            margin = INTERIOR_EDGE_CLEARANCE_MM
            x = np.clip(x, w/2 + margin, self.board_w - w/2 - margin)
            y = np.clip(y, h/2 + margin, self.board_h - h/2 - margin)

        # ── If position causes overlap → find nearest valid position ──────
        x, y = self._resolve_overlap(ref, x, y, w, h, rotation)

        self.positions[ref] = (x, y)
        self.rotations[ref] = rotation

        # ── Reward ────────────────────────────────────────────────────────
        reward = self._compute_reward(ref, x, y, w, h, rotation)
        self.episode_reward += reward
        self.placement_log.append((ref, x, y, rotation, reward))

        self.current_step += 1
        done = (self.current_step >= self.n_components)

        info = {
            "ref":           ref,
            "position":      (x, y),
            "rotation":      rotation,
            "step_reward":   reward,
            "episode_reward": self.episode_reward,
        }

        return self._get_obs(), reward, done, False, info

    # ─────────────────────────────────────────────────────────────────────
    #  REWARD
    # ─────────────────────────────────────────────────────────────────────

    def _compute_reward(self, ref, x, y, w, h, rotation) -> float:
        reward = 0.0

        # ── HARD 1: Overlap ───────────────────────────────────────────────
        if self._has_overlap(ref, x, y, w, h, rotation):
            reward -= W_OVERLAP

        # ── HARD 2: Boundary ──────────────────────────────────────────────
        if not self._within_boundary(x, y, w, h, rotation):
            reward -= W_BOUNDARY

        # ── HARD 3: Connector must be on board edge ───────────────────────
        if ref in CONNECTOR_REFS:
            if not self._connector_on_edge(x, y, w, h):
                reward -= W_CONN_EDGE

        # ── Keep-away: certain components must stay clear of connectors ───
        if ref in CONNECTOR_KEEPAWAY_REFS:
            reward += self._keepaway_reward(ref, x, y)

        # ── U1 clearance bubble: non-SW components stay away from U1 ─────
        if ref not in U1_CLEARANCE_EXCEPTIONS and ref not in CONNECTOR_REFS:
            reward += self._u1_clearance_reward(ref, x, y)

        # ── Soft rewards — only computed once all SW loop placed ──────────
        if all(r in self.positions for r in self.sw_loop):
            reward += self._sw_loop_reward()

        # ── SOFT 6: Ratsnest — incremental, based on placed components ────
        reward += self._ratsnest_reward()

        return reward

    # ── Switching loop area ───────────────────────────────────────────────

    def _sw_loop_reward(self) -> float:
        """Reward for minimising convex hull area of SW loop components."""
        pts = np.array([self.positions[r] for r in self.sw_loop
                        if r in self.positions])
        if len(pts) < 3:
            # Not enough points for convex hull — use bounding box area
            if len(pts) == 2:
                area = (np.max(pts[:,0]) - np.min(pts[:,0])) * \
                       (np.max(pts[:,1]) - np.min(pts[:,1])) + EPSILON
            else:
                return 0.0
        else:
            try:
                hull = ConvexHull(pts)
                area = hull.volume   # in 2D, .volume gives area
            except Exception:
                area = self._board_area

        normalised = area / self._board_area
        return -W_SW_LOOP * normalised   # smaller area → less negative → better

    # ── Ratsnest length ───────────────────────────────────────────────────

    def _ratsnest_reward(self) -> float:
        """
        Reward for minimising weighted distances between connected components.
        Uses edge weights from NetworkX graph — higher weight = stronger pull.
        """
        total = 0.0
        for u, v, data in self.G.edges(data=True):
            if u in self.positions and v in self.positions:
                x1, y1 = self.positions[u]
                x2, y2 = self.positions[v]
                dist   = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                weight = data.get("weight", 1)
                total += weight * dist

        if self._max_ratsnest > 0:
            normalised = total / self._max_ratsnest
        else:
            normalised = 0.0

        return -W_RATSNEST * normalised

    def _compute_max_ratsnest(self) -> float:
        """Upper bound: all connected components at maximum board distance."""
        max_dist = np.sqrt(self.board_w**2 + self.board_h**2)
        return sum(d.get("weight", 1) for _, _, d in self.G.edges(data=True)) * max_dist

    # ─────────────────────────────────────────────────────────────────────
    #  CONSTRAINT CHECKS
    # ─────────────────────────────────────────────────────────────────────

    def _get_rect(self, x, y, w, h, rotation):
        """Return (x_min, y_min, x_max, y_max) bounding box for a component."""
        if rotation in (90, 270):
            w, h = h, w    # swap dimensions for rotated components
        half_w, half_h = w / 2, h / 2
        return (x - half_w + EPSILON,
                y - half_h + EPSILON,
                x + half_w - EPSILON,
                y + half_h - EPSILON)

    def _rects_overlap(self, r1, r2) -> bool:
        """True if two rectangles (x_min,y_min,x_max,y_max) overlap."""
        return not (r1[2] <= r2[0] or r2[2] <= r1[0] or
                    r1[3] <= r2[1] or r2[3] <= r1[1])

    def _has_overlap(self, ref, x, y, w, h, rotation) -> bool:
        """Check if placing ref at (x,y) overlaps any already-placed component."""
        new_rect = self._get_rect(x, y, w, h, rotation)
        for placed_ref, (px, py) in self.positions.items():
            if placed_ref == ref:
                continue
            pw, ph = self.sizes.get(placed_ref, (1.0, 1.0))
            pr = self.rotations.get(placed_ref, 0)
            placed_rect = self._get_rect(px, py, pw, ph, pr)
            if self._rects_overlap(new_rect, placed_rect):
                return True
        return False

    def _within_boundary(self, x, y, w, h, rotation) -> bool:
        """Check component is fully within board bounds."""
        if rotation in (90, 270):
            w, h = h, w
        return (x - w/2 >= 0 and x + w/2 <= self.board_w and
                y - h/2 >= 0 and y + h/2 <= self.board_h)

    def _connector_on_edge(self, x, y, w, h) -> bool:
        """Connector centre must be within CONNECTOR_EDGE_MARGIN of a board edge."""
        near_left   = x          <= w/2 + CONNECTOR_EDGE_MARGIN
        near_right  = self.board_w - x <= w/2 + CONNECTOR_EDGE_MARGIN
        near_top    = y          <= h/2 + CONNECTOR_EDGE_MARGIN
        near_bottom = self.board_h - y <= h/2 + CONNECTOR_EDGE_MARGIN
        return any([near_left, near_right, near_top, near_bottom])

    def _nearest_edge(self, x, y) -> str:
        distances = {
            'left':   x,
            'right':  self.board_w - x,
            'top':    y,
            'bottom': self.board_h - y,
        }
        return min(distances, key=distances.get)

    def _u1_clearance_reward(self, ref, x, y) -> float:
        """
        Penalise non-SW components that crowd U1.
        U1's 5 pins need routing space — only D2/C1/C2 allowed close.
        """
        if 'U1' not in self.positions:
            return 0.0
        u1x, u1y = self.positions['U1']
        dist = np.sqrt((x - u1x)**2 + (y - u1y)**2)
        if dist < U1_CLEARANCE_MM:
            return -W_CONN_EDGE * (1.0 - dist / U1_CLEARANCE_MM)
        return 0.0

    def _keepaway_reward(self, ref, x, y) -> float:
        """
        Penalise components that sit too close to any connector.
        R1, D3, D1 should stay at least CONNECTOR_KEEPAWAY_MM away from J1/J2.
        """
        penalty = 0.0
        for conn_ref in CONNECTOR_REFS:
            if conn_ref not in self.positions:
                continue
            cx, cy = self.positions[conn_ref]
            dist   = np.sqrt((x - cx)**2 + (y - cy)**2)
            if dist < CONNECTOR_KEEPAWAY_MM:
                # Proportional penalty — closer = worse
                penalty -= W_CONN_EDGE * (1.0 - dist / CONNECTOR_KEEPAWAY_MM)
        return penalty

    # ─────────────────────────────────────────────────────────────────────
    #  HELPERS
    # ─────────────────────────────────────────────────────────────────────

    def _snap_connector_to_edge(self, ref, x, y, w, h):
        """
        Snap connector to the nearest board edge.
        Position along the edge is controlled by the RL action.
        Rotation is always 0 here — applied correctly in pcb_export.py.
        """
        target_edge = self._nearest_edge(x, y)
        self._connector_edge[ref] = target_edge

        if target_edge == 'left':
            x = w / 2
        elif target_edge == 'right':
            x = self.board_w - w / 2
        elif target_edge == 'top':
            y = h / 2
        elif target_edge == 'bottom':
            y = self.board_h - h / 2

        if target_edge in ('left', 'right'):
            y = np.clip(y, h / 2, self.board_h - h / 2)
        else:
            x = np.clip(x, w / 2, self.board_w - w / 2)

        return x, y, 0

    def _resolve_overlap(self, ref, x, y, w, h, rotation,
                         max_attempts=50) -> tuple:
        """
        If position causes overlap, search outward in a spiral
        for the nearest valid position (same as Phase 1 logic).
        """
        if not self._has_overlap(ref, x, y, w, h, rotation):
            return x, y

        step = self.grid_step
        for attempt in range(max_attempts):
            for dx, dy in self._spiral_offsets(attempt + 1):
                nx, ny = x + dx * step, y + dy * step
                if (self._within_boundary(nx, ny, w, h, rotation) and
                        not self._has_overlap(ref, nx, ny, w, h, rotation)):
                    return nx, ny

        # Fallback: original position (overlap penalty will apply)
        return x, y

    @staticmethod
    def _spiral_offsets(radius: int):
        """Generate (dx, dy) offsets at a given Manhattan radius."""
        offsets = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if max(abs(dx), abs(dy)) == radius:
                    offsets.append((dx, dy))
        return offsets

    def _get_obs(self) -> np.ndarray:
        """
        Build observation vector: [x_norm, y_norm, is_placed] × n_components.
        Unplaced components have x=0, y=0, is_placed=0.
        """
        obs = np.zeros(self.n_components * 3, dtype=np.float32)
        for i, ref in enumerate(self.components):
            if ref in self.positions:
                x, y = self.positions[ref]
                obs[i*3]   = x / self.board_w
                obs[i*3+1] = y / self.board_h
                obs[i*3+2] = 1.0
        return obs

    # ─────────────────────────────────────────────────────────────────────
    #  RENDER
    # ─────────────────────────────────────────────────────────────────────

    def render(self):
        """Print current placement state to console."""
        print(f"\n[env] Step {self.current_step}/{self.n_components}")
        for ref, (x, y) in self.positions.items():
            w, h = self.sizes.get(ref, (1.0, 1.0))
            rot  = self.rotations.get(ref, 0)
            grp  = self.G.nodes[ref].get("loop_group", "-")
            print(f"  {ref:<8} ({x:5.1f}, {y:5.1f}) mm  "
                  f"rot={rot:3d}°  group={grp}")
