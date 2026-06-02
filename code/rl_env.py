"""
rl_env.py
=========
Generalised PCB placement environment  Gymnasium-compatible.

Works with any small-to-medium power electronics circuit.
No component references are hardcoded  all roles are auto-detected
from footprint names and schematic annotations.

PLACEMENT CONSTRAINTS (JLCPCB-grounded) 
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
    board_edge_clearance_mm      = 5.0   (conservative safety buffer)
    routing_component_gap_mm     = 1.0   (handled by COURTYARD_CLEARANCE_MM in graph.py)
    connector_edge_snap_margin   = 0.5   (flush placement with gap)
    connector_separation_gap_mm  = 3.0   (between two connectors on same edge)

CONNECTOR DETECTION (auto) 
  Any footprint whose library name starts with "Connector" or "Conn_"
  is treated as an edge connector.  Reference prefixes J and P are also
  recognised.  H-prefixed refs with "Header" in the footprint name are
  treated as edge headers (common for PinHeader connectors).

â”€â”€ SW LOOP DETECTION (from schematic annotation) 
  Components annotated with   (property "loop_group" "SW" ...)   in the
  .kicad_sch file are grouped as the switching loop.

Geometry â€” critical:
  All courtyards use OFFSET-AWARE rectangles. Component "position" is the
  component origin (0,0 in footprint space), not the courtyard centre.
  Courtyard spans: (x + x_off Â± w/2, y + y_off Â± h/2).

Algorithm: graph initializer + PPO from stable-baselines3.
State:  placed component features + current legal-candidate features
Action: discrete legal-candidate index
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pathlib import Path



#  JLCPCB MANUFACTURING CONSTRAINTS

# Board-edge to component courtyard clearance  three-tier system:
#   BOARD_EDGE_CLEARANCE_MM         = 0.5 mm  preferred target, enforced SOFTLY via
#                                             _ic_edge_reward() reward shaping.
#   BOARD_EDGE_CLEARANCE_DEFAULT_MM = 0.5 mm  HARD constraint during RL training
#                                             and candidate generation.
#   BOARD_EDGE_CLEARANCE_MIN_MM     = 0.2 mm  absolute emergency fallback used ONLY
#                                             by the legalization pass when the board
#                                             is too dense for 0.5 mm.
BOARD_EDGE_CLEARANCE_MM         = 0.5
BOARD_EDGE_CLEARANCE_DEFAULT_MM = 0.5
BOARD_EDGE_CLEARANCE_MIN_MM     = 0.2

# Snap gap: connector body flush with board edge plus this margin
CONNECTOR_EDGE_SNAP_MARGIN  = 0.5

# Minimum separation between two connectors placed on the same edge
CONNECTOR_SEPARATION_GAP_MM = 3.0

# General courtyard-to-courtyard spacing required between any two components.
# This is applied as a hard legality rule during candidate generation and
# legalization, so close-but-non-overlapping placements are rejected.
COMPONENT_MIN_GAP_MM = 0.6

# â”€â”€ Soft-constraint distances â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

# Distance within which non-SW components receive a penalty for crowding an IC
IC_CLEARANCE_MM      = 16.0
IC_THERMAL_GAP_MM   = 3.0

# Distance within which SW+IC components are penalised for being near connectors
CONNECTOR_KEEPAWAY_MM = 6.0

# Courtyard gap required between heat-generating ICs and edge connectors.
# This catches the case where the IC is technically non-overlapping but still
# leaves no practical thermal/routing room beside a screw terminal.
IC_CONNECTOR_GAP_MM = 5.0

# Preferred IC-to-edge distance for thermal spreading. The IC is still kept
# inside the board-edge clearance; this only rewards being thermally accessible.
IC_EDGE_TARGET_MM = 6.0

# Keep heat-generating ICs away from the bottom connector corridor. For this
# converter class the useful heatsinking/routing edge is a side edge.
IC_PREFERRED_EDGES = ("left", "right")

# â”€â”€ Reward weights â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
W_OVERLAP     = 50.0
W_BOUNDARY    = 50.0
W_CONN_EDGE   = 10.0
W_IC_CLEARANCE = 10.0
W_CONN_SPREAD = 8.0
W_SW_LOOP     = 28.0
W_RATSNEST    = 8.0
W_PAD_RATSNEST = 14.0
W_CROSSING    = 18.0
W_IC_EDGE     = 14.0
W_IC_THERMAL  = 6.0
W_IC_GAP      = 5.0
W_IC_CONN_GAP = 14.0
W_IC_CORNER   = 10.0
W_IO_SIDE     = 18.0
W_POWER_FLOW  = 10.0

EPSILON = 1e-3   # numerical tolerance for overlap detection

# Fixed candidate action space. Each action chooses one pre-generated legal
# candidate placement for the current component.
MAX_CANDIDATES = 128
CANDIDATE_FEATURES = 6



#  ROLE DETECTION  (footprint-based, ref-prefix-based)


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


def _net_names(data) -> list:
    return [str(n).upper().replace("-", "_") for n in data.get("nets", [])]


_INPUT_NET_KEYWORDS = ("VIN", "V_IN", "VDC", "INPUT", "PVIN", "VBUS")
_OUTPUT_NET_KEYWORDS = ("VOUT", "V_OUT", "OUTPUT")
_INPUT_PIN_KEYWORDS = ("VIN", "IN", "PVIN", "VCC", "VDD")
_OUTPUT_PIN_KEYWORDS = ("OUT", "VOUT", "SW", "LX", "PH", "PHASE")
_GROUND_NETS = {"GND", "PGND", "AGND", "GND_PWR", "0V"}


def _norm_net(name: str) -> str:
    return str(name).upper().replace("-", "_").replace("/", "")


def _matches_any(text: str, keywords: tuple) -> bool:
    text = _norm_net(text)
    return any(k in text for k in keywords)


def _detect_io_nets_from_ics(G, ic_refs: set) -> tuple:
    input_nets = set()
    output_nets = set()

    for ic_ref in ic_refs:
        data = G.nodes[ic_ref]
        roles = data.get("net_pin_roles", {}) or {}
        for net in data.get("nets", []):
            norm = _norm_net(net)
            if norm in _GROUND_NETS:
                continue
            pin_role = roles.get(net, "")
            if _matches_any(pin_role, _INPUT_PIN_KEYWORDS) or _matches_any(net, _INPUT_NET_KEYWORDS):
                input_nets.add(net)
            if _matches_any(pin_role, _OUTPUT_PIN_KEYWORDS) or _matches_any(net, _OUTPUT_NET_KEYWORDS):
                output_nets.add(net)

    return input_nets, output_nets


def _detect_side_refs(G, ic_refs: set) -> tuple:
    input_nets, output_nets = _detect_io_nets_from_ics(G, ic_refs)
    input_refs = set()
    output_refs = set()

    for ref, data in G.nodes(data=True):
        if ref in ic_refs:
            continue
        nets = set(data.get("nets", []))
        norm_nets = {_norm_net(n) for n in nets}
        if nets & input_nets or any(_matches_any(n, _INPUT_NET_KEYWORDS) for n in norm_nets):
            input_refs.add(ref)
        if nets & output_nets or any(_matches_any(n, _OUTPUT_NET_KEYWORDS) for n in norm_nets):
            output_refs.add(ref)

    return input_refs, output_refs, input_nets, output_nets


def _build_placement_order(G, connector_refs: set, sw_loop: list) -> list:
    """
    Build component placement order:
      1. Connectors first  â€” placed as fixed edge anchors
      2. SW loop next      â€” clustered tightly for low parasitic inductance
      3. Remaining by graph degree descending â€” most-connected first
    """
    placed  = set()
    order   = []

    for ref in connector_refs:
        if ref in G.nodes():
            order.append(ref)
            placed.add(ref)

    for ref in sorted(_detect_ics(G)):
        if ref in G.nodes() and ref not in placed:
            order.append(ref)
            placed.add(ref)

    rest = sorted(
        [n for n in G.nodes() if n not in placed],
        key=lambda n: (
            G.nodes[n].get("width_mm", 1.0) * G.nodes[n].get("height_mm", 1.0),
            10 if n in sw_loop else 0,
            G.degree(n),
        ),
        reverse=True,
    )
    order.extend(rest)
    return order


# â”€â”€ Connector rotation helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

# Base rotation for the screw-terminal footprint family. With J1/J2 fixed on
# the bottom edge, this maps the bottom-edge outward orientation to 0 degrees.
CONNECTOR_BASE_ROTATION = 180

# Absolute connector rotations are dangerous when RL can choose any edge:
# a connector that is correct at the bottom is wrong at the left/top/right.
CONNECTOR_ROTATION_OVERRIDE = {}

# Leave connector edge selection to PPO. The candidate generator snaps each
# connector candidate to its nearest board edge and applies the matching
# outward-facing rotation, so PPO can choose whether a connector belongs on
# the left, right, top, or bottom edge.
CONNECTOR_EDGE_OVERRIDE = {}

CONNECTOR_EDGE_ROTATION = {
    "top": 180,
    "right": 90,
    "bottom": 0,
    "left": 270,
}


def _connector_rotation_for_edge(ref: str, edge: str) -> int:
    if ref in CONNECTOR_ROTATION_OVERRIDE:
        return int(CONNECTOR_ROTATION_OVERRIDE[ref] % 360)
    return int(CONNECTOR_EDGE_ROTATION.get(edge, 0) % 360)



#  ENVIRONMENT

class PCBPlacementEnv(gym.Env):
    """
    Generalised PCB placement environment for power electronics circuits.

    Accepts any KiCad-extracted component graph.  All placement roles
    (connectors, ICs, SW-loop members) are inferred automatically from
    footprint names and schematic loop_group annotations.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        G,
        component_data: dict,
        grid_step_mm: float = 1.0,
        anchor_only: bool = False,
    ):
        super().__init__()

        self.G         = G
        self.board_w   = component_data["board"]["width_mm"]
        self.board_h   = component_data["board"]["height_mm"]
        self.comp_data = component_data["components"]
        self.grid_step = grid_step_mm
        self.anchor_only = bool(anchor_only)
        # edge_clearance_mm           = 0.5 mm  HARD geometric constraint for training
        #                                       and candidate generation.
        # preferred_edge_clearance_mm = 0.5 mm   soft preference via _ic_edge_reward.
        # The legalization pass relaxes edge_clearance_mm to 0.2 mm if 0.5 mm is
        # infeasible for a particular board.
        self.preferred_edge_clearance_mm = BOARD_EDGE_CLEARANCE_MM
        self.edge_clearance_mm           = BOARD_EDGE_CLEARANCE_DEFAULT_MM

        # Grid dimensions
        self.grid_cols = int(np.floor(self.board_w / self.grid_step))
        self.grid_rows = int(np.floor(self.board_h / self.grid_step))
        self.n_cells   = self.grid_cols * self.grid_rows

        #  Auto-detect component roles 
        self.connector_refs = _detect_connectors(G)
        self.ic_refs        = _detect_ics(G)
        self.sw_loop        = [n for n, d in G.nodes(data=True)
                               if d.get("loop_group") == "SW"]
        (
            self.input_refs,
            self.output_refs,
            self.ambiguous_refs,
            self.input_side_nets,
            self.switching_nets,
            self.output_side_nets,
        ) = self._auto_detect_io_by_topology(G, self.ic_refs)

        # SW + IC refs must keep away from connectors (they route to the edge)
        self.connector_keepaway_refs = (
            (set(self.sw_loop) | self.ic_refs) - self.connector_refs
        )

        # SW group and connectors are exempt from IC clearance
        # (they're the very components that need to be near the IC)
        self.ic_clearance_exceptions = set(self.sw_loop) | self.connector_refs

        # â”€â”€ Placement order â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        full_order = _build_placement_order(G, self.connector_refs, self.sw_loop)
        if self.anchor_only:
            anchor_refs = self.connector_refs | self.ic_refs
            self.components = [ref for ref in full_order if ref in anchor_refs]
        else:
            self.components = full_order
        self.n_components = len(self.components)

        # Sizes and offsets â€” read from graph node attributes (2% buffered)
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

        # Spaces. The action is a legal candidate index, not a raw grid cell.
        self.action_space = spaces.Discrete(MAX_CANDIDATES)
        self.observation_space = spaces.Box(
            low   = -1.0,
            high  = 1.0,
            shape = (
                self.n_components * 3
                + MAX_CANDIDATES * CANDIDATE_FEATURES
                + 1,
            ),
            dtype = np.float32,
        )

        print(f"\n[env] PCBPlacementEnv initialised")
        print(f"[env] Board      : {self.board_w:.2f} x {self.board_h:.2f} mm")
        print(f"[env] Grid       : {self.grid_cols} x {self.grid_rows} "
              f"({self.n_cells} cells, step={self.grid_step}mm)")
        print(f"[env] Components : {self.n_components} -> {self.components}")
        print(f"[env] Connectors : {sorted(self.connector_refs)}")
        print(f"[env] SW loop    : {self.sw_loop}")
        print(f"[env] ICs        : {sorted(self.ic_refs)}")
        print(f"[env] Input side : {sorted(self.input_refs)}")
        print(f"[env] Output side: {sorted(self.output_refs)}")
        print(f"[env] Ambiguous  : {sorted(self.ambiguous_refs)}")
        print(f"[env] Input nets : {sorted(self.input_side_nets)}")
        print(f"[env] Switching nets: {sorted(self.switching_nets)}")
        print(f"[env] Output nets: {sorted(self.output_side_nets)}")
        print(
            f"[env] Edge clearance : hard={BOARD_EDGE_CLEARANCE_DEFAULT_MM} mm, "
            f"preferred={BOARD_EDGE_CLEARANCE_MM} mm, "
            f"emergency={BOARD_EDGE_CLEARANCE_MIN_MM} mm"
        )

        self.reset()

    def _auto_detect_io_by_topology(self, G, ic_refs):
        """
        Automatically detect input/output components by tracing nets from IC pins.
        Propagates through inductors and diodes to find full input/output networks.

        Returns:
            input_refs: set of component references that belong to input side
            output_refs: set of component references that belong to output side
            ambiguous_refs: set of components connected to both input and output nets
            input_nets: set of net names identified as input nets
            switching_nets: set of net names identified as switching nodes
            output_nets: set of net names identified as output nets
        """
        input_nets = set()
        switching_nets = set()
        output_nets = set()

        input_refs = set()
        output_refs = set()
        ambiguous_refs = set()

        INPUT_PIN_KEYWORDS = {"VIN", "PVIN", "VCC", "VDD", "VBUS"}
        SWITCH_PIN_KEYWORDS = {"SW", "LX", "PH", "SWOUT"}
        OUTPUT_PIN_KEYWORDS = {"VOUT", "OUT"}

        def component_class(ref, data) -> str:
            cls = str(data.get("component_class", "")).lower()
            if cls:
                return cls

            fp = str(data.get("footprint", "")).lower()
            ref_prefix = ref[:1].upper() if ref else ""
            if ref_prefix == "L" or "inductor" in fp:
                return "inductor"
            if ref_prefix == "D" or "diode" in fp or "led" in fp:
                return "diode"
            if ref_prefix == "C" or "capacitor" in fp:
                return "capacitor"
            if ref_prefix == "R" or "resistor" in fp:
                return "resistor"
            if ref_prefix in {"J", "P"} or "connector" in fp or "terminal" in fp:
                return "connector"
            if ref_prefix == "U":
                return "ic"
            return ""

        def is_ground(net) -> bool:
            return _norm_net(net) in _GROUND_NETS

        def net_touches_class(net, class_name: str) -> bool:
            for other_ref, other_data in G.nodes(data=True):
                if net in set(other_data.get("nets", []) or []):
                    if component_class(other_ref, other_data) == class_name:
                        return True
            return False

        # Step 1: get seed nets from IC pins
        for ic_ref in ic_refs:
            if ic_ref not in G.nodes:
                continue
            ic_data = G.nodes[ic_ref]
            net_pin_roles = ic_data.get("net_pin_roles", {}) or {}

            for net, role in net_pin_roles.items():
                role_upper = str(role).upper().replace(" ", "")

                if role_upper in INPUT_PIN_KEYWORDS:
                    input_nets.add(net)
                elif role_upper in SWITCH_PIN_KEYWORDS:
                    switching_nets.add(net)
                elif role_upper in OUTPUT_PIN_KEYWORDS:
                    # Many power ICs name the switching pin OUT. If that OUT net
                    # directly touches an inductor, treat it as the switch node;
                    # the far side of the inductor becomes the real output net.
                    if role_upper == "OUT" and net_touches_class(net, "inductor"):
                        switching_nets.add(net)
                    else:
                        output_nets.add(net)

        # Step 2: propagate through input-side diodes (input source -> VIN net)
        for ref, data in G.nodes(data=True):
            comp_class = component_class(ref, data)
            comp_nets = list(data.get("nets", []) or [])

            if comp_class == "diode":
                if any(net in input_nets for net in comp_nets):
                    for net in comp_nets:
                        if net not in input_nets and not is_ground(net):
                            input_nets.add(net)
                            input_refs.add(ref)

        # Step 3: propagate through inductors (switching -> output)
        for ref, data in G.nodes(data=True):
            comp_class = component_class(ref, data)
            comp_nets = list(data.get("nets", []) or [])

            if comp_class == "inductor":
                if any(net in switching_nets for net in comp_nets):
                    for net in comp_nets:
                        if net not in switching_nets and not is_ground(net):
                            output_nets.add(net)
                            output_refs.add(ref)

        # Step 4: propagate through diodes (switching -> output)
        for ref, data in G.nodes(data=True):
            comp_class = component_class(ref, data)
            comp_nets = list(data.get("nets", []) or [])

            if comp_class == "diode":
                if any(net in switching_nets for net in comp_nets):
                    for net in comp_nets:
                        if net not in switching_nets and not is_ground(net):
                            output_nets.add(net)
                            output_refs.add(ref)

        # Step 5: classify all components by net membership
        for ref, data in G.nodes(data=True):
            if ref in ic_refs:
                continue

            comp_nets = set(data.get("nets", []) or [])
            if not comp_nets:
                continue

            connected_input = bool(comp_nets & input_nets)
            connected_output = bool(comp_nets & output_nets)
            connected_switching = bool(comp_nets & switching_nets)

            if connected_input and (connected_output or connected_switching):
                ambiguous_refs.add(ref)
            elif connected_input:
                input_refs.add(ref)
            elif connected_output or connected_switching:
                # Switching-node components are power-stage/output side.
                output_refs.add(ref)

        input_refs -= ambiguous_refs
        output_refs -= ambiguous_refs
        return input_refs, output_refs, ambiguous_refs, input_nets, switching_nets, output_nets

    #  RESET 

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Save final-episode state BEFORE clearing so the callback can read it
        # even after DummyVecEnv auto-resets (fixes the 0-metric reporting bug).
        # Use getattr because on the very first call from __init__ these don't exist yet.
        self.last_positions = dict(getattr(self, "positions", {}))
        self.last_rotations = dict(getattr(self, "rotations",  {}))
        self.positions       = {}
        self.rotations       = {}
        self._connector_edge = {}   # ref edge name, used by pcb_export
        self.current_step    = 0
        self.episode_reward  = 0.0
        self.placement_log   = []
        self.candidates      = []
        self._update_candidates()
        return self._get_obs(), {}

    # STEP 

    def step(self, action: int):
        ref = self.components[self.current_step]
        w, h = self.sizes.get(ref, (1.0, 1.0))
        invalid_action = False

        # Convert action (candidate index) to a pre-filtered legal placement.
        if not self.candidates:
            x = self.board_w / 2
            y = self.board_h / 2
            rotation = 0
            invalid_action = True
        elif action >= len(self.candidates):
            x, y, rotation, _ = self.candidates[0]
            invalid_action = True
        else:
            x, y, rotation, _ = self.candidates[int(action)]


        self.positions[ref] = (x, y)
        self.rotations[ref] = rotation
        if ref in self.connector_refs:
            edge = self._nearest_edge(x, y)
            self._connector_edge[ref] = edge
            rotation = _connector_rotation_for_edge(ref, edge)
            self.rotations[ref] = rotation

        reward = self._compute_reward(ref, x, y, w, h, rotation)
        if invalid_action:
            reward -= 5.0
        self.episode_reward += reward
        self.placement_log.append((ref, x, y, rotation, reward))

        self.current_step += 1
        done = (self.current_step >= self.n_components)
        if done:
            self.candidates = []
        else:
            self._update_candidates()

        info = {
            "ref":            ref,
            "position":       (x, y),
            "rotation":       rotation,
            "step_reward":    reward,
            "episode_reward": self.episode_reward,
            "invalid_action":  invalid_action,
        }

        return self._get_obs(), reward, done, False, info

    def _compute_reward(self, ref, x, y, w, h, rotation) -> float:
        # Reward
        reward = 0.0

        # Hard constraints 
        if self._has_overlap(ref, x, y, w, h, rotation):
            reward -= W_OVERLAP

        if not self._within_boundary(ref, x, y, w, h, rotation):
            reward -= W_BOUNDARY

        if ref in self.connector_refs:
            if not self._connector_on_edge(ref, x, y, w, h, rotation):
                reward -= W_CONN_EDGE
            reward += self._connector_spread_reward(ref, x, y)
        elif not self._within_edge_clearance(ref, x, y, w, h, rotation):
            reward -= W_BOUNDARY

        #  Soft constraints 

        # Connector keepaway for SW+IC components
        if self.connector_refs and ref in self.connector_keepaway_refs:
            reward += self._keepaway_reward(ref, x, y)
        reward += self._ic_connector_gap_reward(ref, x, y, w, h, rotation)

        if ref in self.ic_refs:
            reward += self._ic_edge_reward(ref, x, y, w, h, rotation)
            reward += self._ic_thermal_pad_reward(ref, x, y, rotation)
            reward += self._ic_corner_reward(ref, x, y)

        # IC clearance bubble â€” non-SW/non-connector components keep distance
        if ref not in self.ic_clearance_exceptions:
            reward += self._ic_clearance_reward(ref, x, y)
        if ref not in self.ic_refs:
            reward += self._ic_thermal_gap_reward(ref, x, y, w, h, rotation)

        reward += self._io_side_reward(ref)
        reward += self._power_flow_reward()

        # SW loop area minimisation (only once all SW members are placed)
        if self.sw_loop and all(r in self.positions for r in self.sw_loop):
            reward += self._sw_loop_reward()

        # Ratsnest (weighted centre-to-centre distances and crossings)
        reward += self._ratsnest_reward()
        reward += self._pad_ratsnest_reward()
        reward += self._crossing_reward()

        return reward

    def _sw_loop_reward(self) -> float:
        """Bounding-box area of SW loop ; O(n), avoids ConvexHull overhead."""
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

    def _pad_position(self, ref: str, pad: dict, rotation: int | float | None = None):
        """Return a pad anchor in board-local RL coordinates after rotation."""
        if ref not in self.positions:
            return None
        rot = self.rotations.get(ref, 0) if rotation is None else rotation
        dx, dy = self._rotate_vec(
            float(pad.get("x_offset", 0.0)),
            float(pad.get("y_offset", 0.0)),
            int(rot) % 360,
        )
        x, y = self.positions[ref]
        return (x + dx, y + dy)

    def _pads_for_net(self, ref: str, net: str) -> list[dict]:
        if ref not in self.G.nodes:
            return []
        return [
            pad for pad in self.G.nodes[ref].get("pads", []) or []
            if pad.get("net") == net
        ]

    def _pad_distance_for_net(self, a: str, b: str, net: str) -> float | None:
        pads_a = self._pads_for_net(a, net)
        pads_b = self._pads_for_net(b, net)
        if not pads_a or not pads_b:
            return None

        best = None
        for pa in pads_a:
            p1 = self._pad_position(a, pa)
            if p1 is None:
                continue
            for pb in pads_b:
                p2 = self._pad_position(b, pb)
                if p2 is None:
                    continue
                dist = float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))
                best = dist if best is None else min(best, dist)
        return best

    def _candidate_pad_distance_score(self, ref: str, x: float, y: float, rotation: int) -> float:
        """Candidate hint: prefer rotations whose connected pads face placed neighbours."""
        if ref not in self.G.nodes:
            return 0.0

        old_pos = self.positions.get(ref)
        old_rot = self.rotations.get(ref)
        self.positions[ref] = (x, y)
        self.rotations[ref] = int(rotation) % 360

        total = 0.0
        try:
            for other_ref in self.positions:
                if other_ref == ref or not self.G.has_edge(ref, other_ref):
                    continue
                data = self.G[ref][other_ref]
                edge_weight = float(data.get("weight", 1.0))
                for net in data.get("nets", []):
                    if net == "_sw_proximity":
                        continue
                    dist = self._pad_distance_for_net(ref, other_ref, net)
                    if dist is not None:
                        total -= edge_weight * dist
        finally:
            if old_pos is None:
                self.positions.pop(ref, None)
            else:
                self.positions[ref] = old_pos
            if old_rot is None:
                self.rotations.pop(ref, None)
            else:
                self.rotations[ref] = old_rot

        board_diag = max(float(np.hypot(self.board_w, self.board_h)), 1e-6)
        return total / board_diag

    def _pad_ratsnest_reward(self) -> float:
        """Weighted pad-to-pad ratsnest distance for placed connected pads."""
        total = 0.0
        used = 0
        for u, v, data in self.G.edges(data=True):
            if u not in self.positions or v not in self.positions:
                continue
            edge_weight = data.get("weight", 1)
            for net in data.get("nets", []):
                if net == "_sw_proximity":
                    continue
                dist = self._pad_distance_for_net(u, v, net)
                if dist is None:
                    continue
                total += edge_weight * dist
                used += edge_weight

        if used <= 0 or self._max_ratsnest <= 0:
            return 0.0
        return -W_PAD_RATSNEST * (total / self._max_ratsnest)

    def _ratsnest_segments(self) -> list[tuple[str, str, tuple[float, float], tuple[float, float]]]:
        segments = []
        for u, v in self.G.edges():
            if u in self.positions and v in self.positions:
                segments.append((u, v, self.positions[u], self.positions[v]))
        return segments

    @staticmethod
    def _orientation(a, b, c) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    @classmethod
    def _segments_intersect(cls, a, b, c, d) -> bool:
        # Ignore nearly-zero length ratsnest lines; they do not create routing crossings.
        if np.hypot(a[0] - b[0], a[1] - b[1]) < EPSILON:
            return False
        if np.hypot(c[0] - d[0], c[1] - d[1]) < EPSILON:
            return False

        o1 = cls._orientation(a, b, c)
        o2 = cls._orientation(a, b, d)
        o3 = cls._orientation(c, d, a)
        o4 = cls._orientation(c, d, b)

        # Count only proper crossings. Collinear/touching cases are ignored
        # because they are usually shared endpoints or visually ambiguous ratsnest hints.
        return (o1 * o2 < -EPSILON) and (o3 * o4 < -EPSILON)

    def _ratsnest_crossing_count(self) -> int:
        segments = self._ratsnest_segments()
        crossings = 0
        for i, (u1, v1, a, b) in enumerate(segments):
            refs1 = {u1, v1}
            for u2, v2, c, d in segments[i + 1:]:
                # Nets sharing a component naturally meet at that component;
                # that is not a crossing to penalise.
                if refs1.intersection((u2, v2)):
                    continue
                if self._segments_intersect(a, b, c, d):
                    crossings += 1
        return crossings

    def _crossing_reward(self) -> float:
        segments = self._ratsnest_segments()
        if len(segments) < 2:
            return 0.0
        crossings = self._ratsnest_crossing_count()
        return -W_CROSSING * (crossings / max(len(segments), 1))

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

    def _connector_spread_reward(self, ref, x, y) -> float:
        """Prefer input and output connectors on different board edges."""
        edge = self._nearest_edge(x, y)
        reward = 0.0

        for other_ref in self.connector_refs:
            if other_ref == ref or other_ref not in self.positions:
                continue

            other_edge = self._connector_edge.get(
                other_ref,
                self._nearest_edge(*self.positions[other_ref]),
            )

            different_role = (
                (ref in self.input_refs and other_ref in self.output_refs)
                or (ref in self.output_refs and other_ref in self.input_refs)
            )
            if not different_role:
                continue

            if edge == other_edge:
                reward -= W_CONN_SPREAD
            elif self._opposite_edges(edge, other_edge):
                reward += W_CONN_SPREAD
            else:
                reward += 0.5 * W_CONN_SPREAD

        return reward

    def _ic_clearance_reward(self, ref, x, y) -> float:
        """Penalise non-exempt components crowding any large IC."""
        penalty = 0.0
        for ic_ref in self.ic_refs:
            if ic_ref == ref or ic_ref not in self.positions:
                continue
            ix, iy = self.positions[ic_ref]
            dist   = np.sqrt((x - ix)**2 + (y - iy)**2)
            if dist < IC_CLEARANCE_MM:
                penalty -= W_IC_CLEARANCE * (1.0 - dist / IC_CLEARANCE_MM)
        return penalty

    #  GEOMETRY (offset-aware throughout)

    def _rect_gap(self, a, b) -> float:
        dx = max(a[0] - b[2], b[0] - a[2], 0.0)
        dy = max(a[1] - b[3], b[1] - a[3], 0.0)
        return float(np.hypot(dx, dy))

    def _ic_thermal_gap_reward(self, ref, x, y, w, h, rotation) -> float:
        penalty = 0.0
        rect = self._get_rect(ref, x, y, w, h, rotation)
        for ic_ref in self.ic_refs:
            if ic_ref == ref or ic_ref not in self.positions:
                continue
            ix, iy = self.positions[ic_ref]
            iw, ih = self.sizes.get(ic_ref, (1.0, 1.0))
            irot = self.rotations.get(ic_ref, 0)
            gap = self._rect_gap(rect, self._get_rect(ic_ref, ix, iy, iw, ih, irot))
            if gap < IC_THERMAL_GAP_MM:
                penalty -= W_IC_GAP * (1.0 - gap / IC_THERMAL_GAP_MM)
        return penalty

    def _ic_connector_gap_reward(self, ref, x, y, w, h, rotation) -> float:
        """Penalise real courtyard gap violations between ICs and connectors."""
        if ref not in self.ic_refs and ref not in self.connector_refs:
            return 0.0

        opposite_refs = self.connector_refs if ref in self.ic_refs else self.ic_refs
        rect = self._get_rect(ref, x, y, w, h, rotation)
        penalty = 0.0

        for other_ref in opposite_refs:
            if other_ref == ref or other_ref not in self.positions:
                continue
            ox, oy = self.positions[other_ref]
            ow, oh = self.sizes.get(other_ref, (1.0, 1.0))
            orot = self.rotations.get(other_ref, 0)
            gap = self._rect_gap(rect, self._get_rect(other_ref, ox, oy, ow, oh, orot))
            if gap < IC_CONNECTOR_GAP_MM:
                penalty -= W_IC_CONN_GAP * (1.0 - gap / IC_CONNECTOR_GAP_MM)
        return penalty

    def _get_rect(self, ref, x, y, w, h, rotation):
        """
        Return (x_min, y_min, x_max, y_max) of a component's courtyard
        in BOARD coordinates.

        x, y = component ORIGIN position on board.
        Courtyard centre = origin + ROTATED offset.

       
        KiCad clockwise rotation convention:
        0°:   (x_off, y_off)    -> no change
        90°:  (y_off, -x_off)   -> swap w/h
        180°: (-x_off, -y_off)  -> flip both
        270°: (-y_off, x_off)   -> swap w/h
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

    def _has_spacing_violation(self, ref, x, y, w, h, rotation) -> bool:
        new_rect = self._get_rect(ref, x, y, w, h, rotation)
        for placed_ref, (px, py) in self.positions.items():
            if placed_ref == ref:
                continue
            pw, ph = self.sizes.get(placed_ref, (1.0, 1.0))
            pr = self.rotations.get(placed_ref, 0)
            gap = self._rect_gap(new_rect, self._get_rect(placed_ref, px, py, pw, ph, pr))
            if gap + EPSILON < COMPONENT_MIN_GAP_MM:
                return True
        return False

    def _within_boundary(self, ref, x, y, w, h, rotation) -> bool:
        x_min, y_min, x_max, y_max = self._get_rect(ref, x, y, w, h, rotation)
        return (x_min >= 0 and y_min >= 0 and
                x_max <= self.board_w and y_max <= self.board_h)

    def _within_edge_clearance(self, ref, x, y, w, h, rotation) -> bool:
        x_min, y_min, x_max, y_max = self._get_rect(ref, x, y, w, h, rotation)
        m = self._edge_clearance()
        return (x_min >= m and y_min >= m and
                x_max <= self.board_w - m and y_max <= self.board_h - m)

    def _edge_clearance(self) -> float:
        # Returns the active hard edge clearance. Default = 0.5 mm.
        # The legalization utilities may lower this to 0.2 mm as a fallback.
        return float(getattr(self, "edge_clearance_mm", BOARD_EDGE_CLEARANCE_DEFAULT_MM))

    def _connector_on_edge(self, ref, x, y, w, h, rotation=0) -> bool:
        """True if connector courtyard touches at least one board edge."""
        x_min, y_min, x_max, y_max = self._get_rect(ref, x, y, w, h, rotation)
        tol = 1.0
        return (x_min <= tol or x_max >= self.board_w - tol or
                y_min <= tol or y_max >= self.board_h - tol)

    def _valid_resolved_position(self, ref, x, y, w, h, rotation) -> bool:
        if not self._within_boundary(ref, x, y, w, h, rotation):
            return False
        if ref in self.connector_refs:
            if not self._connector_on_edge(ref, x, y, w, h, rotation):
                return False
        elif not self._within_edge_clearance(ref, x, y, w, h, rotation):
            return False
        return (
            not self._has_overlap(ref, x, y, w, h, rotation)
            and not self._has_spacing_violation(ref, x, y, w, h, rotation)
        )

    def _nearest_edge(self, x, y) -> str:
        distances = {
            "left":   x,
            "right":  self.board_w - x,
            "top":    y,
            "bottom": self.board_h - y,
        }
        return min(distances, key=distances.get)

    @staticmethod
    def _opposite_edges(a: str, b: str) -> bool:
        return {a, b} in ({"left", "right"}, {"top", "bottom"})

    def _nearest_preferred_ic_edge(self, x, y) -> str:
        distances = {
            "left": x,
            "right": self.board_w - x,
            "top": y,
            "bottom": self.board_h - y,
        }
        allowed = {edge: distances[edge] for edge in IC_PREFERRED_EDGES}
        return min(allowed, key=allowed.get)

    def _edge_vector(self, edge: str) -> tuple:
        return {
            "left": (-1.0, 0.0),
            "right": (1.0, 0.0),
            "top": (0.0, -1.0),
            "bottom": (0.0, 1.0),
        }.get(edge, (0.0, 0.0))

    def _rotate_vec(self, x: float, y: float, rotation: int) -> tuple:
        rotation = int(rotation) % 360
        if rotation == 90:
            return y, -x
        if rotation == 180:
            return -x, -y
        if rotation == 270:
            return -y, x
        return x, y

    def _largest_pad_vector(self, ref: str, rotation: int = 0) -> tuple:
        pad = self.G.nodes[ref].get("largest_pad") if ref in self.G.nodes else None
        if not pad:
            return 0.0, 0.0
        return self._rotate_vec(float(pad.get("x_offset", 0.0)),
                                float(pad.get("y_offset", 0.0)),
                                rotation)

    def _ic_thermal_rotation(self, ref: str, edge: str) -> int:
        vx, vy = self._largest_pad_vector(ref, 0)
        if np.hypot(vx, vy) < 0.1:
            return 0
        ex, ey = self._edge_vector(edge)
        return max((0, 90, 180, 270),
                   key=lambda rot: self._rotate_vec(vx, vy, rot)[0] * ex +
                   self._rotate_vec(vx, vy, rot)[1] * ey)

    def _clamp_interior(self, ref, x, y, w, h, rotation):
        x_min, y_min, x_max, y_max = self._get_rect(ref, x, y, w, h, rotation)
        margin = self._edge_clearance()
        if x_min < margin:
            x += margin - x_min
        if x_max > self.board_w - margin:
            x -= x_max - (self.board_w - margin)
        if y_min < margin:
            y += margin - y_min
        if y_max > self.board_h - margin:
            y -= y_max - (self.board_h - margin)
        return x, y

    def _ic_edge_reward(self, ref, x, y, w, h, rotation) -> float:
        x_min, y_min, x_max, y_max = self._get_rect(ref, x, y, w, h, rotation)
        side_edge_dist = min(x_min, self.board_w - x_max)
        target = max(IC_EDGE_TARGET_MM, self._edge_clearance())
        return -W_IC_EDGE * min(side_edge_dist / target, 1.0)

    def _ic_thermal_pad_reward(self, ref, x, y, rotation) -> float:
        vx, vy = self._largest_pad_vector(ref, rotation)
        mag = float(np.hypot(vx, vy))
        if mag < 0.1:
            return 0.0
        ex, ey = self._edge_vector(self._nearest_preferred_ic_edge(x, y))
        return W_IC_THERMAL * ((vx * ex + vy * ey) / mag)

    def _ic_corner_reward(self, ref, x, y) -> float:
        """Softly prefer heat-generating ICs near a board corner."""
        corners = (
            (0.0, 0.0),
            (self.board_w, 0.0),
            (0.0, self.board_h),
            (self.board_w, self.board_h),
        )
        min_corner_dist = min(float(np.hypot(x - cx, y - cy)) for cx, cy in corners)
        target = max(min(self.board_w, self.board_h) * 0.45, 1e-6)
        return W_IC_CORNER * (1.0 - min(min_corner_dist / target, 1.0))

    def _io_side_reward(self, ref) -> float:
        if ref not in self.input_refs and ref not in self.output_refs:
            return 0.0
        ic_ref = next((r for r in self.ic_refs if r in self.positions), None)
        if ic_ref is None:
            return 0.0
        ix, iy = self.positions[ic_ref]
        placed_inputs = [r for r in self.input_refs if r in self.positions]
        placed_outputs = [r for r in self.output_refs if r in self.positions]
        if not placed_inputs or not placed_outputs:
            return 0.0

        input_cx = np.mean([self.positions[r][0] for r in placed_inputs])
        output_cx = np.mean([self.positions[r][0] for r in placed_outputs])
        input_cy = np.mean([self.positions[r][1] for r in placed_inputs])
        output_cy = np.mean([self.positions[r][1] for r in placed_outputs])
        dx = output_cx - input_cx
        dy = output_cy - input_cy

        if abs(dx) >= abs(dy):
            axis_delta = dx
            ref_offset = self.positions[ref][0] - ix
        else:
            axis_delta = dy
            ref_offset = self.positions[ref][1] - iy

        if abs(axis_delta) < 1e-6:
            return -W_IO_SIDE

        expected_sign = -np.sign(axis_delta) if ref in self.input_refs else np.sign(axis_delta)
        return W_IO_SIDE if np.sign(ref_offset) == expected_sign else -W_IO_SIDE

    def _centroid(self, refs) -> tuple[float, float] | None:
        pts = [self.positions[r] for r in refs if r in self.positions]
        if not pts:
            return None
        return (
            float(np.mean([p[0] for p in pts])),
            float(np.mean([p[1] for p in pts])),
        )

    @staticmethod
    def _point_dist(a, b) -> float:
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    def _cluster_spread(self, refs, center) -> float:
        pts = [self.positions[r] for r in refs if r in self.positions]
        if not pts or center is None:
            return 0.0
        return float(np.mean([self._point_dist(p, center) for p in pts]))

    def _power_flow_reward(self) -> float:
        """Reward coherent topology-based input -> IC -> output flow."""
        ic_ref = next((r for r in self.ic_refs if r in self.positions), None)
        if ic_ref is None:
            return 0.0

        board_diag = max(float(np.hypot(self.board_w, self.board_h)), 1e-6)
        ic_pos = self.positions[ic_ref]

        input_refs = [r for r in self.input_refs if r in self.positions and r != ic_ref]
        output_refs = [r for r in self.output_refs if r in self.positions and r != ic_ref]
        if not input_refs and not output_refs:
            return 0.0

        input_conn = self._centroid([r for r in input_refs if r in self.connector_refs])
        output_conn = self._centroid([r for r in output_refs if r in self.connector_refs])
        input_parts = self._centroid([r for r in input_refs if r not in self.connector_refs])
        output_parts = self._centroid([r for r in output_refs if r not in self.connector_refs])

        input_part_refs = [r for r in input_refs if r not in self.connector_refs]
        output_part_refs = [r for r in output_refs if r not in self.connector_refs]

        path_len = 0.0
        spread = 0.0

        if input_conn and input_parts:
            path_len += self._point_dist(input_conn, input_parts)
        if input_parts:
            path_len += self._point_dist(input_parts, ic_pos)
            spread += self._cluster_spread(input_part_refs, input_parts)
        elif input_conn:
            path_len += self._point_dist(input_conn, ic_pos)

        if output_parts:
            path_len += self._point_dist(ic_pos, output_parts)
            spread += self._cluster_spread(output_part_refs, output_parts)
        if output_conn and output_parts:
            path_len += self._point_dist(output_parts, output_conn)
        elif output_conn:
            path_len += self._point_dist(ic_pos, output_conn)

        return -W_POWER_FLOW * ((path_len + 0.5 * spread) / board_diag)

    #  CONNECTOR SNAP (offset-aware, with separation enforcement) 

    def _snap_connector_to_edge(self, ref, x, y, w, h):
        """
        Snap connector to nearest board edge with rotation-aware geometry.

        Rotation is computed first so overlap/boundary checks in this episode
        step use the same rotated dimensions as the final PCB export.
        """
        target_edge = CONNECTOR_EDGE_OVERRIDE.get(ref, self._nearest_edge(x, y))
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

            ox, oy   = self.positions[other_ref]
            ow, oh   = self.sizes.get(other_ref, (1.0, 1.0))
            o_rot    = self.rotations.get(other_ref, 0)

            # Apply the other connector's rotation so we use its actual
            # courtyard dimension along the edge (not the raw w/h).
            if o_rot in (90, 270):
                o_eff_w, o_eff_h = oh, ow   # width/height swap for 90Â°/270Â°
            else:
                o_eff_w, o_eff_h = ow, oh

            if target_edge in ("left", "right"):
                min_sep = (eff_h + o_eff_h) / 2 + CONNECTOR_SEPARATION_GAP_MM
                if abs(y - oy) < min_sep:
                    y = oy + min_sep if y >= oy else oy - min_sep
                    y = np.clip(y, eff_h / 2 - y_off,
                                self.board_h - eff_h / 2 - y_off)
            else:
                min_sep = (eff_w + o_eff_w) / 2 + CONNECTOR_SEPARATION_GAP_MM
                if abs(x - ox) < min_sep:
                    x = ox + min_sep if x >= ox else ox - min_sep
                    x = np.clip(x, eff_w / 2 - x_off,
                                self.board_w - eff_w / 2 - x_off)

        return x, y, rotation

    # OVERLAP RESOLUTION (spiral search) 

    def _resolve_overlap(self, ref, x, y, w, h, rotation,
                         max_attempts=50) -> tuple:
        """Search outward in a spiral for a non-overlapping valid position.

        Falls back to a full board scan if the spiral exhausts max_attempts
        without finding a free cell â€” guarantees resolution whenever any free
        cell exists on the board.
        """
        if not self._has_overlap(ref, x, y, w, h, rotation):
            return x, y

        step = self.grid_step
        # Phase 1: spiral search (fast, local) 
        for attempt in range(max_attempts):
            for dx, dy in self._spiral_offsets(attempt + 1):
                nx, ny = x + dx * step, y + dy * step
                if self._valid_resolved_position(ref, nx, ny, w, h, rotation):
                    return nx, ny

        # Phase 2: global grid scan (exhaustive fallback) 
        # Scan every grid cell ordered by Chebyshev distance from (x, y).
        cols = int(np.floor(self.board_w / step))
        rows = int(np.floor(self.board_h / step))
        candidates = []
        for ci in range(cols):
            for ri in range(rows):
                gx = (ci + 0.5) * step
                gy = (ri + 0.5) * step
                dist = max(abs(gx - x), abs(gy - y))
                candidates.append((dist, gx, gy))
        candidates.sort()
        for _, gx, gy in candidates:
            if self._valid_resolved_position(ref, gx, gy, w, h, rotation):
                return gx, gy

        return x, y   # board is genuinely full  penalty will apply

    @staticmethod
    def _spiral_offsets(radius: int):
        offsets = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if max(abs(dx), abs(dy)) == radius:
                    offsets.append((dx, dy))
        return offsets


    # -- CANDIDATE ACTIONS -------------------------------------------------

    def _update_candidates(self) -> None:
        if self.current_step >= self.n_components:
            self.candidates = []
            return
        ref = self.components[self.current_step]
        self.candidates = self._generate_candidates(ref)

    def _generate_candidates(self, ref: str) -> list:
        w, h = self.sizes.get(ref, (1.0, 1.0))
        raw = []
        seen = set()

        for col in range(self.grid_cols):
            for row in range(self.grid_rows):
                x = (col + 0.5) * self.grid_step
                y = (row + 0.5) * self.grid_step

                if ref in self.connector_refs:
                    cx, cy, rotation = self._snap_connector_to_edge(ref, x, y, w, h)
                    placements = [(cx, cy, rotation)]
                else:
                    if ref in self.ic_refs:
                        # ICs: one thermally-optimal rotation per grid cell
                        edge = self._nearest_preferred_ic_edge(x, y)
                        candidate_rotations = [self._ic_thermal_rotation(ref, edge)]
                    elif ref.upper().startswith("L"):
                        # Inductors: try all 4 orientations â€” rotation directly
                        # affects switching-loop area (a primary objective).
                        candidate_rotations = [0, 90, 180, 270]
                    else:
                        # Passive/discrete components: let PPO choose
                        # orientation together with position.
                        candidate_rotations = [0, 90, 180, 270]

                    placements = []
                    for rotation in candidate_rotations:
                        # Clamp origin so the rotated courtyard stays inside
                        # the board with the required edge clearance margin.
                        cx, cy = self._clamp_interior(ref, x, y, w, h, rotation)
                        placements.append((cx, cy, rotation))

                for cx, cy, rotation in placements:
                    key = (round(cx, 3), round(cy, 3), int(rotation) % 360)
                    if key in seen:
                        continue
                    seen.add(key)
                    if not self._valid_resolved_position(ref, cx, cy, w, h, rotation):
                        continue
                    score = self._candidate_score_hint(ref, cx, cy, rotation)
                    raw.append((cx, cy, int(rotation) % 360, score))

        raw.sort(key=lambda item: item[3], reverse=True)
        return raw[:MAX_CANDIDATES]

    def _candidate_score_hint(self, ref: str, x: float, y: float, rotation: int) -> float:
        board_diag = max(np.hypot(self.board_w, self.board_h), 1e-6)
        score = 0.0

        for other_ref, (ox, oy) in self.positions.items():
            dist = np.hypot(x - ox, y - oy) / board_diag
            edge_data = self.G.get_edge_data(ref, other_ref, default={})
            weight = float(edge_data.get("weight", 0.0))
            if weight:
                score -= weight * dist
            if ref in self.sw_loop and other_ref in self.sw_loop:
                score -= 2.0 * dist

        score += 0.4 * self._candidate_pad_distance_score(ref, x, y, rotation)

        if ref in self.ic_refs:
            w, h = self.sizes.get(ref, (1.0, 1.0))
            score += 0.2 * self._ic_thermal_pad_reward(ref, x, y, rotation)
            score += 0.25 * self._ic_edge_reward(ref, x, y, w, h, rotation)
            score += 0.25 * self._ic_corner_reward(ref, x, y)

        # Inductors: bias toward rotations that align the long axis with the
        # nearest SW-loop component (reduces switching-loop bounding-box area).
        if ref.upper().startswith("L") and ref in self.sw_loop:
            w, h   = self.sizes.get(ref, (1.0, 1.0))
            w_eff  = h if rotation in (90, 270) else w
            h_eff  = w if rotation in (90, 270) else h
            # Reward compact footprint along the more constrained axis
            score -= 0.05 * max(w_eff, h_eff)

        return float(score)

    def _candidate_obs(self) -> np.ndarray:
        obs = np.zeros(MAX_CANDIDATES * CANDIDATE_FEATURES, dtype=np.float32)
        for i, (x, y, rotation, score) in enumerate(self.candidates[:MAX_CANDIDATES]):
            base = i * CANDIDATE_FEATURES
            theta = np.deg2rad(rotation)
            obs[base] = x / max(self.board_w, 1e-6)
            obs[base + 1] = y / max(self.board_h, 1e-6)
            obs[base + 2] = np.sin(theta)
            obs[base + 3] = np.cos(theta)
            obs[base + 4] = np.tanh(score)
            obs[base + 5] = 1.0
        return obs
    # OBSERVATION / RENDER 

    def _get_obs(self) -> np.ndarray:
        comp_obs = np.zeros(self.n_components * 3, dtype=np.float32)
        for i, ref in enumerate(self.components):
            if ref in self.positions:
                x, y = self.positions[ref]
                comp_obs[i*3]   = x / self.board_w
                comp_obs[i*3+1] = y / self.board_h
                comp_obs[i*3+2] = 1.0
        progress = np.array([
            self.current_step / max(self.n_components, 1)
        ], dtype=np.float32)
        obs = np.concatenate([comp_obs, self._candidate_obs(), progress])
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
                  f"rot={rot:3d}Â°  group={grp:<6} {role}")
