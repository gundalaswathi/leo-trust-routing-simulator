import json
import numpy as np
from simulator import run_simulation, N_SATS, N_PLANES, SATS_PER_PLANE, N_SLOTS

schemes = [
    ("SP", "SP", True),
    ("WD", "WD", True),
    ("DDTE-SP", "DDTE-SP", True),
    ("DDTE+SSMP", "DDTE+SSMP", True),
    ("Proposed", "Proposed", True),
    ("Proposed (no-geo)", "Proposed", False),
]

results_all = {
    "meta": {
        "n_sats": N_SATS,
        "n_planes": N_PLANES,
        "sats_per_plane": SATS_PER_PLANE,
        "n_slots": N_SLOTS,
        "mal_frac": 0.20,
        "n_seeds": 20,
        "seeds": list(range(20)),
    },
    "static_20pct": {},
    "summary_20pct": {},
}

for label, base_scheme, use_geo in schemes:
    print(f"Running {label} (20 seeds)...")
    per_seed = []
    for s in range(20):
        res = run_simulation(scheme=base_scheme, seed=s, mal_frac=0.20, on_off=False, use_geo=use_geo)
        per_seed.append({
            "seed": s,
            "pdr": round(float(res["pdr"]), 6),
            "delay_ms": round(float(res["delay_ms"]), 3),
            "hops": round(float(res["hops"]), 3),
            "tpr_pct": round(float(res["tpr_pct"]), 3),
            "fpr_pct": round(float(res["fpr_pct"]), 3),
        })
    results_all["static_20pct"][label] = per_seed
    results_all["summary_20pct"][label] = {
        "pdr_mean": round(float(np.mean([r["pdr"] for r in per_seed])), 4),
        "delay_ms_mean": round(float(np.mean([r["delay_ms"] for r in per_seed])), 2),
        "hops_mean": round(float(np.mean([r["hops"] for r in per_seed])), 2),
        "tpr_pct_mean": round(float(np.mean([r["tpr_pct"] for r in per_seed])), 2),
        "fpr_pct_mean": round(float(np.mean([r["fpr_pct"] for r in per_seed])), 2),
    }

with open("results_all.json", "w", encoding="utf-8") as f:
    json.dump(results_all, f, indent=2)

print("Done! Saved results_all.json")
