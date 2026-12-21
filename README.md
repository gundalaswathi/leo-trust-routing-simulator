# LEO Trust Routing Simulator (DDTE-SSMP-QL-SR)

Discrete-slot Python simulator for evaluating **DDTE-SSMP-QL-SR** — pairing dual-channel Dempster-Shafer trust estimation (DDTE) and geometric wormhole detection with spatially separated node-disjoint multipath routing (SSMP) and tabular Q-learning (QL-SR) in a 66-satellite Walker-star LEO constellation.

## Repository Contents
- `simulator.py`: Full implementation of the Walker-star orbital geometry, blackhole/grayhole/wormhole/on-off attacks, DDTE (Algorithm 1), SSMP (Algorithm 2), QL-SR (Algorithm 3), Watchdog baseline, and benchmark runner.
- `requirements.txt`: Python dependencies (`numpy`).
- `.gitignore`: Standard Python ignore rules.

## Installation & Usage

```bash
pip install -r requirements.txt
python simulator.py
```

By default, `simulator.py` evaluates all 6 schemes (`SP`, `WD`, `DDTE-SP`, `DDTE+SSMP`, `Proposed`, and `Proposed (no-geo)`) across 20 independent random seeds (0–19) at a 20% malicious node fraction.

To test intermittent on-off attackers or different attacker densities, import `run_simulation`:

```python
from simulator import run_simulation
res = run_simulation(scheme="Proposed", seed=0, mal_frac=0.20, on_off=True, use_geo=True)
print(res)
```

## Reference
Gundala Swathi, *"Evaluating Evidential Trust, Geometric Wormhole Detection, and Reinforcement Learning for Attack-Resilient Inter-Satellite Routing in LEO Constellations,"* Vellore Institute of Technology, Vellore, India.
