"""Quick sanity check: human + greedy layouts for every cached circuit (J weights of the paper)."""
import contextlib, io, os, sys, time
from pathlib import Path
os.environ.setdefault("PCB_J_WEIGHTS", str(Path(__file__).resolve().parent / "results" / "rules" / "derived_weights_balanced.json"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from multicircuit.circuits import available_circuits, load_circuit
from multicircuit.core import Layout, build_instance, candidates

KEYS = ["c_wl", "c_cross", "c_loop_sw", "c_decap", "c_density", "c_io", "loop_hull_mm2", "crossings"]
for n in (sys.argv[1:] or available_circuits()):
    with contextlib.redirect_stdout(io.StringIO()):
        inst = build_instance(load_circuit(n))
    R = lambda m: [inst.refs[i] for i in np.where(m)[0]]
    print(f"== {n}: N={inst.n} nets={len(inst.nets)} pads={len(inst.pad_comp)} "
          f"loop_pads={len(inst.loop_pads)} grid={inst.grid_step:.2f} L_ref={inst.L_ref:.1f}")
    print(f"   SW={R(inst.is_sw)} heat={R(inst.is_heat)}")
    print(f"   in-conn={[inst.refs[i] for i in inst.input_conn]} out-conn={[inst.refs[i] for i in inst.output_conn]} "
          f"#in={inst.is_input.sum()} #out={inst.is_output.sum()}")
    if inst.human:
        L = Layout(inst); L.set_from_dict(inst.human); t = L.terms(); v = L.violations()
        print(f"   human  J={t['J']:.3f}", {k: round(t[k], 3) for k in KEYS}, {k: v[k] for k in v if v[k]})
    L = Layout(inst); t0 = time.time()
    for i in range(inst.n):
        cs = candidates(L, i)
        if cs is None:
            L.failed[i] = True; continue
        L.place(i, cs.x[0], cs.y[0], cs.rot[0]); L.terms()
    dt = time.time() - t0; t = L.terms(); v = L.violations()
    print(f"   greedy J={t['J']:.3f}", {k: round(t[k], 3) for k in KEYS}, "legal", v["legal"],
          f"{1000 * dt / inst.n:.1f} ms/step")
