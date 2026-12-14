"""Reproduce the simulation results of Padhi et al. (JAS 2024), Sec. 7.

python run_lunar.py [--n 15] [--quick]
Figures -> figures/lunar_*.png, summary -> figures/lunar_summary.txt
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mjg.plotstyle import plt, SERIES, PHASE_COLORS, limit_line, INK2
from mjg.lunar import fly_mission, PAR

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
LINES = []


def say(s=""):
    print(s, flush=True); LINES.append(s)


def by_phase(o, key, p):
    i = o["phase"] == p
    return o["t"][i], o[key][i]


def terminal_errors(o):
    out = {}
    for p in (1, 2, 3):
        i = np.where(o["phase"] == p)[0]
        j = i[-1] + 1 if i[-1] + 1 < len(o["t"]) else None
        r = o["r"][j] if j is not None else o["final"]["r"]
        v = o["v"][j] if j is not None else o["final"]["v"]
        beta = o["beta"][i[-1]]
        out[p] = (r, v, beta, o["t"][i[-1]] - o["t"][i[0]] + PAR["dt"])
    return out


# ------------------------------------------------------------ 1. Monte Carlo
def monte_carlo(n, rng):
    runs = []
    for k in range(n):
        ic = dict(x0=-9500 + rng.uniform(-2000, 2000), y0=rng.uniform(-100, 100),
                  z0=6000 + rng.uniform(-2000, 2000), u0=144 + rng.uniform(-5, 5),
                  v0=rng.uniform(-1, 1), w0=-44 + rng.uniform(-5, 5),
                  alpha0=rng.uniform(-1, 1), beta0=140 + rng.uniform(-5, 5))
        tgt = (rng.uniform(-100, 100), rng.uniform(-100, 100))
        o = fly_mission(ic=ic, retarget=tgt)
        o["target"] = tgt
        runs.append(o)
        f = o["final"]
        say(f"  run {k+1:2d}: z0={ic['z0']:6.0f} x0={ic['x0']:7.0f}  touchdown "
            f"pos err={np.linalg.norm(f['r'][:2]-np.array(tgt)):.3f} m "
            f"vz={f['v'][2]:+.3f} m/s  propellant={PAR['m0']-f['m']:.1f} kg")
    return runs


def plot_mc(runs):
    # trajectories (paper Figs. 5-6)
    fig = plt.figure(figsize=(11, 4.2))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    for o in runs:
        i = o["phase"] == 1
        ax.plot(o["r"][i, 0] / 1e3, o["r"][i, 1], o["r"][i, 2] / 1e3, color=SERIES[0], lw=0.9)
    ax.set_xlabel("downrange [km]"); ax.set_ylabel("crossrange [m]"); ax.set_zlabel("altitude [km]")
    ax.set_title("Phase I trajectories (cf. paper Fig. 5)")
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    for o in runs:
        for p in (2, 3):
            i = o["phase"] == p
            ax.plot(o["r"][i, 0], o["r"][i, 1], o["r"][i, 2], color=PHASE_COLORS[p], lw=0.9)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
    ax.set_title("Phase II (orange) / III (aqua) (cf. Fig. 6)")
    fig.tight_layout(); fig.savefig(f"{OUT}/lunar_01_trajectories.png"); plt.close(fig)

    # time histories (paper Figs. 7-16)
    spec = [("r", 2, "altitude [m]", "Fig. 7"), ("r", 1, "crossrange [m]", "Fig. 8"),
            ("r", 0, "downrange [m]", "Fig. 9"), ("v", 0, "downrange vel. [m/s]", "Fig. 10"),
            ("v", 1, "crossrange vel. [m/s]", "Fig. 11"), ("v", 2, "vertical vel. [m/s]", "Fig. 12"),
            ("beta", None, "thrust orientation β [deg]", "Fig. 13"), ("T", None, "thrust [N]", "Fig. 14"),
            ("tgo", None, "time-to-go tgo0 [s]", "Fig. 15"), ("Gamma", None, "tuning parameter Γ", "Fig. 16")]
    fig, axs = plt.subplots(2, 5, figsize=(17, 6.4))
    for ax, (key, idx, lab, ref) in zip(axs.flat, spec):
        for o in runs:
            for p in (1, 2, 3):
                t, y = by_phase(o, key, p)
                y = y[:, idx] if idx is not None else y
                ax.plot(t, y, color=PHASE_COLORS[p], lw=0.8)
        ax.set_title(f"{lab}  ({ref})", fontsize=8.5); ax.set_xlabel("time [s]")
        if key == "T":
            limit_line(ax, PAR["Tmax"], "upper limit"); limit_line(ax, PAR["Tmin"], "lower limit")
    for p, name in ((1, "Phase I"), (2, "Phase II"), (3, "Phase III")):
        axs[0, 0].plot([], [], color=PHASE_COLORS[p], label=name)
    axs[0, 0].legend(loc="upper right")
    fig.suptitle(f"Minimum-jerk guidance, {len(runs)} dispersed lunar runs", fontweight="bold")
    fig.tight_layout(); fig.savefig(f"{OUT}/lunar_02_time_histories.png"); plt.close(fig)


# ------------------------------------------------------- 2. robustness (7.2)
def robustness(rng):
    cases = []
    for c in range(5):
        times = np.sort(rng.uniform(15, 120, 3))
        pert = [(t, np.array([rng.uniform(-400, 400), rng.uniform(-40, 40), rng.uniform(-300, 300)]),
                 np.array([rng.uniform(-6, 6), rng.uniform(-1, 1), rng.uniform(-5, 5)])) for t in times]
        ic = dict(x0=-9500 + rng.uniform(-1500, 1500), z0=6000 + rng.uniform(-1500, 1500))
        o = fly_mission(ic=ic, perturb=pert, phases=(1,))
        f = o["final"]
        say(f"  case {c+1}: perturbations at t={np.round(times,1)} s -> end of Phase I "
            f"pos err={np.linalg.norm(f['r']-[0,0,100]):.3f} m  vel err={np.linalg.norm(f['v']):.4f} m/s "
            f"β_f={o['beta'][-1]:.2f}°")
        cases.append(o)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    for c, o in enumerate(cases):
        col = SERIES[c]
        axs[0].plot(o["r"][:, 0] / 1e3, o["r"][:, 2] / 1e3, color=col, label=f"case {c+1}")
        axs[1].plot(o["t"], o["tgo"], color=col)
        axs[2].plot(o["t"], o["T"], color=col)
        axs[3].plot(o["t"], o["beta"], color=col)
    axs[0].set(xlabel="downrange [km]", ylabel="altitude [km]", title="Trajectories (Figs. 17-18)")
    axs[1].set(xlabel="time [s]", ylabel="tgo0 [s]", title="Re-computed tgo0 (Fig. 19)")
    axs[2].set(xlabel="time [s]", ylabel="thrust [N]", title="Thrust (Fig. 20)")
    limit_line(axs[2], PAR["Tmax"], "upper"); limit_line(axs[2], PAR["Tmin"], "lower")
    axs[3].set(xlabel="time [s]", ylabel="β [deg]", title="Thrust orientation (Fig. 21)")
    axs[0].legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/lunar_03_path_perturbation.png"); plt.close(fig)


# ------------------------------------------------ 3. altitude excursion (7.3)
def excursion():
    ics = [(2600, -9500, -44), (2500, -10000, -44), (2300, -9000, -42),
           (2200, -9500, -44), (2350, -10800, -46)]
    res = {False: [], True: []}
    for exc in (False, True):
        for z0, x0, w0 in ics:
            o = fly_mission(ic=dict(z0=z0, x0=x0, w0=w0), phases=(1,), excursion=exc)
            res[exc].append(o)
    for c, (a, b) in enumerate(zip(res[False], res[True])):
        say(f"  case {c+1}: min altitude without correction {a['r'][:,2].min():7.1f} m"
            f" -> with correction {b['r'][:,2].min():6.1f} m   (target 100 m; "
            f"final err {np.linalg.norm(b['final']['r']-[0,0,100]):.3f} m, peak thrust {b['T'].max():.0f} N)")
    fig, axs = plt.subplots(2, 3, figsize=(14, 6.4))
    for row, exc in enumerate((False, True)):
        for c, o in enumerate(res[exc]):
            col = SERIES[c]
            axs[row, 0].plot(o["t"], o["r"][:, 2], color=col, label=f"case {c+1}")
            axs[row, 1].plot(o["t"], o["T"], color=col)
            axs[row, 2].plot(o["t"], o["tgo"], color=col)
        tag = "with Sec. 6 correction" if exc else "without correction"
        axs[row, 0].set(ylabel="altitude [m]", title=f"Altitude, {tag} ({'Fig. 26' if exc else 'Fig. 22'})")
        limit_line(axs[row, 0], 100, "terminal altitude 100 m")
        axs[row, 1].set(ylabel="thrust [N]", title=f"Thrust, {tag} ({'Fig. 27' if exc else 'Fig. 23'})")
        limit_line(axs[row, 1], PAR["Tmax"], "upper")
        axs[row, 2].set(ylabel="tgo0 [s]", title=f"tgo0, {tag} ({'Fig. 25' if exc else 'Fig. 24'})")
    for ax in axs[1]:
        ax.set_xlabel("time [s]")
    axs[0, 0].legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/lunar_04_altitude_excursion.png"); plt.close(fig)


# ----------------------------------------------------- 4. comparison (7.4)
def comparison():
    par = dict(PAR); par["T_hold"] = 1200.0      # Sec. 7.4 uses 1200 N hand-over
    mj = fly_mission(par=par, phases=(1, 2), retarget=(60.0, -40.0))
    i1 = mj["phase"] == 1
    tg1 = mj["tgo"][i1][0]
    ap = fly_mission(par=par, phases=(1, 2), retarget=(60.0, -40.0), guidance="apollo", tgo_apollo=tg1)
    ct = fly_mission(par=par, phases=(1, 2), retarget=(60.0, -40.0), guidance="ctvg", Gamma_ctvg=0.6, tgo_apollo=tg1)
    fig, axs = plt.subplots(2, 2, figsize=(12, 6.4))
    for o, name, col in ((mj, "minimum jerk", SERIES[0]), (ap, "2nd-order polynomial (Apollo)", SERIES[1]),
                         (ct, "CTVG", SERIES[2])):
        for col_i, p in enumerate((1, 2)):
            t, T = by_phase(o, "T", p); _, b = by_phase(o, "beta", p)
            _, Tc = by_phase(o, "Tcmd", p)
            axs[0, col_i].plot(t - t[0], Tc, color=col, label=name + " (commanded)")
            axs[0, col_i].plot(t - t[0], T, color=col, lw=0.8, ls=":")
            axs[1, col_i].plot(t - t[0], b, color=col, label=name)
        f = o["final"]
        say(f"  {name:32s}: initial commanded thrust {o['Tcmd'][0]:7.1f} N (hand-over 1200 N), "
            f"β_f(I)={by_phase(o,'beta',1)[1][-1]:6.2f}°, final err {np.linalg.norm(f['r']-[60,-40,20]):.3f} m")
    for c, p in enumerate((1, 2)):
        axs[0, c].set(title=f"Thrust, Phase {'I' if p==1 else 'II'} (Figs. {28 if p==1 else 29}); dotted = after rate limit", ylabel="thrust [N]")
        axs[1, c].set(title=f"β, Phase {'I' if p==1 else 'II'} (Figs. {30 if p==1 else 31})", ylabel="β [deg]", xlabel="time in phase [s]")
        limit_line(axs[0, c], PAR["Tmax"], "upper"); limit_line(axs[0, c], PAR["Tmin"], "lower")
        axs[0, c].set_ylim(0, 2000)
    axs[0, 0].legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/lunar_05_comparison.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=7); a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    say("=== Nominal run ===")
    o = fly_mission()
    for p, (r, v, b, d) in terminal_errors(o).items():
        say(f"  Phase {p}: duration {d:6.1f} s  end pos {np.round(r,3)}  end vel {np.round(v,4)}  β_end {b:6.2f}°")
    say(f"  propellant used: {PAR['m0']-o['final']['m']:.2f} kg")
    say(f"\n=== Monte Carlo ({a.n} runs, Table 1 dispersions, random re-target ±100 m) ===")
    runs = monte_carlo(a.n, rng); plot_mc(runs)
    say("\n=== Path perturbation robustness (Sec. 7.2) ==="); robustness(rng)
    say("\n=== Altitude-excursion prevention (Sec. 7.3) ==="); excursion()
    say("\n=== Comparison with Apollo polynomial & CTVG (Sec. 7.4) ==="); comparison()
    say(f"\nwall time {time.time()-t0:.0f} s")
    open(f"{OUT}/lunar_summary.txt", "w", encoding="utf-8").write("\n".join(LINES))
