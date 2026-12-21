"""Group inference for TE + the PREREG s5.5 gate.  usage: python analysis_te_group.py RESULTS_TE_DIR CALIBRATION_JSON
Gate (a) validation E3 (reported separately); (b) per-actor ESS >= 500 for BOTH series (ESS = valid frames / integrated autocorrelation time);
(c) KSG TE stable to knn in {3,4,5,8}: group-mean TE at the observed peak delay within 20% of the knn=4 value.
If the gate fails the TE results are EXPLORATORY and are labelled so; they are still computed and reported."""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_utils import signflip_pvalue, bh_fdr, cluster_bootstrap_peak
d, calf = sys.argv[1], sys.argv[2]
R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(os.path.join(d, "te_actor_*.pkl")))]; A = len(R)
cal = json.load(open(calf)); tau = cal["tau_int"]; tauA, tauV = tau[0], tau[cal["d_audio"]]
u = np.array(R[0]["delays"]); cor = lambda r, k: r[k]["obs"] - r[k]["sur"].mean(0)
D = {k: np.array([cor(r, k) for r in R]) for k in ("VtoA", "AtoV")}; net = D["VtoA"] - D["AtoV"]
out = dict(n_actors=A, delays=u.tolist(), S=R[0]["S"])
# ---- gate ----
ess = np.array([[r["n_frames"] / tauA, r["n_frames"] / tauV] for r in R])
out["gate_b_ESS"] = dict(tau_int_audio_PC1=tauA, tau_int_face_PC1=tauV, ESS_audio_min=float(ess[:, 0].min()), ESS_audio_median=float(np.median(ess[:, 0])),
                         ESS_face_min=float(ess[:, 1].min()), ESS_face_median=float(np.median(ess[:, 1])), n_actors_ESS_ge_500_both=int(((ess >= 500).all(1)).sum()), passed=bool((ess >= 500).all()))
gc = {}
for k in ("VtoA", "AtoV"):
    base = np.mean([r[k]["obs"] for r in R], 0); j = int(np.argmax(base))
    gc[k] = dict(peak_delay=int(u[j]), rel_change={kn: float((np.mean([r[k][f"knn{kn}"] for r in R], 0)[j] - base[j]) / base[j]) for kn in (3, 5, 8)})
gc["passed"] = bool(all(abs(v) <= 0.20 for k in ("VtoA", "AtoV") for v in gc[k]["rel_change"].values()))
out["gate_c_knn_stability"] = gc
out["gate_passed_overall_(b_and_c)"] = bool(out["gate_b_ESS"]["passed"] and gc["passed"])
out["status"] = "CONFIRMATORY" if out["gate_passed_overall_(b_and_c)"] else "EXPLORATORY (gate failed)"
# ---- per-delay tests (BH over 24 = 12 delays x 2 directions) ----
p = {k: np.array([signflip_pvalue(D[k][:, j], n_flips=100000, rng=j + (0 if k == "VtoA" else 100), alternative="greater")[0] for j in range(len(u))]) for k in D}
_, q = bh_fdr(np.concatenate([p["VtoA"], p["AtoV"]]), 0.05); q = {"VtoA": q[:len(u)], "AtoV": q[len(u):]}
pn = np.array([signflip_pvalue(net[:, j], n_flips=100000, rng=200 + j, alternative="two-sided")[0] for j in range(len(u))]); _, qn = bh_fdr(pn, 0.05)
for k in D:
    pk, ci, _ = cluster_bootstrap_peak(D[k], u, rng=5)
    out[k] = dict(D_mean=D[k].mean(0).tolist(), D_sem=(D[k].std(0, ddof=1) / np.sqrt(A)).tolist(), p=p[k].tolist(), p_bh=q[k].tolist(), n_sig_BH=int((q[k] <= .05).sum()),
                  peak_delay=float(pk), peak_ci=[float(ci[0]), float(ci[1])], k_hist=[r[k]["k"] for r in R], tau_e=[r[k]["tau_e"] for r in R],
                  gauss_mean=np.mean([r[k]["gauss"] for r in R], 0).tolist(), obs_mean=np.mean([r[k]["obs"] for r in R], 0).tolist())
out["net_VtoA_minus_AtoV"] = dict(mean=net.mean(0).tolist(), sem=(net.std(0, ddof=1) / np.sqrt(A)).tolist(), p=pn.tolist(), p_bh=qn.tolist(), n_sig_BH=int((qn <= .05).sum()),
                                   mean_over_delays=float(net.mean()), n_actors_positive=int((net.mean(1) > 0).sum()), p_mean_two_sided=float(signflip_pvalue(net.mean(1), n_flips=100000, rng=9, alternative="two-sided")[0]))
json.dump(out, open(os.path.join(d, "te_group.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k in ("status", "gate_b_ESS", "gate_c_knn_stability", "gate_passed_overall_(b_and_c)")}, indent=1, default=float))
for k in ("VtoA", "AtoV"):
    print(k, {a: b for a, b in out[k].items() if a in ("n_sig_BH", "peak_delay", "peak_ci")}, "D:", np.round(out[k]["D_mean"], 4).tolist())
print("net", {a: b for a, b in out["net_VtoA_minus_AtoV"].items() if not isinstance(b, list)}, np.round(out["net_VtoA_minus_AtoV"]["mean"], 4).tolist())
