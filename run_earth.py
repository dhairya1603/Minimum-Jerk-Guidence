"""Minimum-jerk guidance for a spacecraft landing on Earth.

Experiments
  1. nominal three-phase mission (no wind)
  2. retro-propulsion plume / drag interaction (peripheral vs central nozzles)
  3. ablation: which Earth-specific model terms matter (central nozzle + wind)
  4. oblateness (J2) & Earth rotation at several pad latitudes
  5. altitude-excursion prevention in the atmosphere
  6. Monte Carlo with IC, atmosphere, aero, plume, engine and wind dispersions

python run_earth.py [--n 30] [--seed 3]
"""
import argparse, os, sys, time, copy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mjg.plotstyle import plt, SERIES, PHASE_COLORS, limit_line, INK2
from mjg.earth.sim import EarthLanding
from mjg.earth.vehicle import Vehicle
from mjg.earth.geodesy import LandingFrame

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
LINES = []
R0, V0 = np.array([-2500.0, 0.0, 5000.0]), np.array([35.0, 0.0, -150.0])


def say(s=""):
    print(s, flush=True); LINES.append(s)


def shear_wind(speed10, direction_deg):
    """Power-law (1/7) boundary-layer profile above 10 m, capped at 1 km;
    direction = where the wind blows TO, measured in the pad frame X-Y plane."""
    d = np.radians(direction_deg)
    u = np.array([np.cos(d), np.sin(d), 0.0])
    def w(h):
        hh = np.clip(h, 1.0, 1000.0)
        return speed10 * (hh / 10.0) ** (1 / 7) * u
    return w


def metrics(o, m0):
    f = o["final"]
    i1 = o["phase"] == 1
    tf = o["t"][i1] + o["tgo"][i1]
    aT = o["T"][:, None] * o["b"] / o["m"][:, None]
    jerk = np.linalg.norm(np.diff(aT, axis=0), axis=1) / 0.1
    sat = np.mean((o["T"] >= o["Tmax"] - 1) | (o["T"] <= o["Tmin"] + 1)) * 100
    brate = np.degrees(np.arccos(np.clip(np.sum(o["b"][1:] * o["b"][:-1], axis=1), -1, 1))) / 0.1
    return dict(pos=np.linalg.norm(f["r"][:2] - o.get("target", np.zeros(2))), vz=f["v"][2],
                vh=np.linalg.norm(f["v"][:2]), tilt=o["tilt"][-1], prop=m0 - f["m"],
                drift=tf.max() - tf.min(), sat=sat, jrms=np.sqrt(np.mean(jerk**2)),
                jmax=jerk.max(), brate=brate.max(), T=f["t"], depleted=f["depleted"],
                zmin1=o["r"][i1, 2].min())


# --------------------------------------------------------------- 1 nominal
def nominal():
    sim = EarthLanding()
    o = sim.fly(R0, V0)
    m = metrics(o, sim.veh.m0)
    for p in (1, 2, 3):
        i = np.where(o["phase"] == p)[0]
        say(f"  Phase {p}: {o['t'][i[-1]]-o['t'][i[0]]+0.1:5.1f} s, throttle {o['throttle'][i].min():.2f}-{o['throttle'][i].max():.2f}, "
            f"max q {o['q'][i].max():6.0f} Pa, max Mach {o['M'][i].max():.2f}, CT range {o['CT'][i].min():.2f}-{min(o['CT'][i].max(),99):.2f}")
    say(f"  touchdown: pos err {m['pos']:.3f} m, vz {m['vz']:+.3f} m/s, vh {m['vh']:.3f} m/s, "
        f"tilt {m['tilt']:.2f} deg, propellant {m['prop']:.0f} kg of {sim.veh.m0-sim.veh.m_dry:.0f} kg, Γ0(I)={sim.G1:.2f}")
    fig = plt.figure(figsize=(17, 9.5))
    ax = fig.add_subplot(3, 5, 1, projection="3d")
    for p in (1, 2, 3):
        i = o["phase"] == p
        ax.plot(o["r"][i, 0] / 1e3, o["r"][i, 1] / 1e3, o["r"][i, 2] / 1e3, color=PHASE_COLORS[p])
    ax.set_xlabel("downrange [km]"); ax.set_ylabel("cross [km]"); ax.set_zlabel("alt [km]")
    ax.set_title("trajectory (pad frame)")
    spec = [("r", 2, "altitude above pad [m]"), ("r", 0, "downrange [m]"), ("v", 2, "vertical velocity [m/s]"),
            ("v", 0, "downrange velocity [m/s]"), ("T", None, "thrust [kN]"), ("throttle", None, "throttle [-]"),
            ("tilt", None, "thrust-axis tilt from vertical [deg]"), ("q", None, "dynamic pressure [Pa]"),
            ("M", None, "Mach number"), ("CT", None, "thrust coefficient CT = T/(qS)"),
            ("eta", None, "drag retained with plume η"), ("Fa", "n", "aerodynamic force [kN]"),
            ("tgo", None, "time-to-go [s]"), ("Gamma", None, "tuning parameter Γ")]
    for k, (key, idx, lab) in enumerate(spec):
        ax = fig.add_subplot(3, 5, k + 2)
        for p in (1, 2, 3):
            i = o["phase"] == p
            y = o[key][i]
            if idx == "n": y = np.linalg.norm(y, axis=1) / 1e3
            elif idx is not None: y = y[:, idx]
            if key == "T": y = y / 1e3
            ax.plot(o["t"][i], y, color=PHASE_COLORS[p], label=f"Phase {p}")
        if key == "T":
            ax.plot(o["t"], o["Tmax"] / 1e3, color=INK2, ls="--", lw=1, label="limits (vary with p_amb)")
            ax.plot(o["t"], o["Tmin"] / 1e3, color=INK2, ls="--", lw=1)
            ax.legend(loc="upper right")
        if key == "CT": ax.set_yscale("log")
        if key == "r" and idx == 2: ax.legend(loc="upper right")
        ax.set_title(lab, fontsize=8.5); ax.set_xlabel("time [s]")
    fig.suptitle("Earth landing, minimum-jerk guidance - nominal mission (pad 28.5°N, J2-J4 gravity, US76)", fontweight="bold")
    fig.tight_layout(); fig.savefig(f"{OUT}/earth_01_nominal.png"); plt.close(fig)
    return o


# ------------------------------------------------------------ 2 plume model
def plume_study():
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
    CT = np.logspace(-2, 1.2, 300)
    for k, noz in enumerate(("peripheral", "central")):
        v = Vehicle(nozzle=noz)
        axs[0].semilogx(CT, [v.eta(c) for c in CT], color=SERIES[k], label=f"{noz} nozzles")
    axs[0].axvline(1, color=INK2, lw=0.8, ls=":"); axs[0].axvline(3, color=INK2, lw=0.8, ls=":")
    axs[0].set(title="drag retained η(CT) (Korzun et al. 2009 trend)", xlabel="CT = T/(q S)", ylabel="η")
    axs[0].legend()
    for k, noz in enumerate(("peripheral", "central")):
        sim = EarthLanding(vehicle=Vehicle(nozzle=noz), onboard_vehicle=Vehicle(nozzle=noz))
        o = sim.fly(R0, V0, phases=(1,))
        Fa = np.linalg.norm(o["Fa"], axis=1) / 1e3
        axs[1].plot(o["t"], Fa, color=SERIES[k], label=noz)
        axs[2].plot(o["t"], o["T"] / 1e3, color=SERIES[k], label=noz)
        axs[3].plot(o["t"], o["CT"], color=SERIES[k], label=noz)
        say(f"  {noz:10s}: aero force at ignition {Fa[0]:6.1f} kN, aero impulse in Phase I "
            f"{np.sum(Fa)*0.1:7.0f} kN·s, thrust impulse {np.sum(o['T'])*0.1/1e3:7.0f} kN·s, "
            f"propellant {sim.veh.m0-o['final']['m']:.0f} kg")
    axs[1].set(title="aerodynamic force, Phase I", xlabel="time [s]", ylabel="kN")
    axs[2].set(title="thrust, Phase I", xlabel="time [s]", ylabel="kN")
    axs[3].set(title="thrust coefficient", xlabel="time [s]", ylabel="CT", yscale="log")
    axs[1].legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/earth_02_plume_interaction.png"); plt.close(fig)


# --------------------------------------------------------------- 3 ablation
def ablation():
    for noz in ("peripheral", "central"):
        say(f"  -- {noz} nozzles --")
        _ablation(noz)


def _ablation(noz):
    wind = shear_wind(10.0, 90.0)
    cases = [("full Earth model (proposed)", {}),
             ("plume-blind aero model", dict(plume_aware=False)),
             ("no aero model (lunar law as is)", dict(aero_aware=False)),
             ("spherical gravity onboard", dict(nzonal_onboard=0)),
             ("IMU acceleration state", dict(accel_state="imu"))]
    say(f"  {'case':34s} {'td err':>8s} {'|v| td':>8s} {'prop':>6s} {'tgo drift':>9s} {'sat %':>6s} {'jerk rms':>9s} {'max slew':>9s}")
    res = []
    for name, kw in cases:
        sim = EarthLanding(vehicle=Vehicle(nozzle=noz), onboard_vehicle=Vehicle(nozzle=noz),
                           wind=wind, **kw)
        sim.max_steps = 2500
        o = sim.fly(R0, V0)
        m = metrics(o, sim.veh.m0)
        ok = (m["pos"] < 1 and abs(m["vz"]) < 0.5 and not m["depleted"])
        say(f"  {name:34s} {m['pos']:8.2f} {np.hypot(m['vz'],m['vh']):8.2f} {m['prop']:6.0f} {m['drift']:9.2f} "
            f"{m['sat']:6.1f} {m['jrms']:9.3f} {m['brate']:8.1f}°/s  {'OK' if ok else 'FAILED'}")
        res.append((name, o, ok))
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    for k, (name, o, ok) in enumerate(res):
        i = o["phase"] == 1
        axs[0].plot(o["t"][i], o["T"][i] / 1e3, color=SERIES[k], label=name + ("" if ok else " (failed)"))
        axs[1].plot(o["t"][i], o["tgo"][i] + o["t"][i], color=SERIES[k])
        axs[2].plot(o["t"][i], o["r"][i, 2], color=SERIES[k])
    axs[0].set(title=f"thrust, Phase I ({noz} nozzles, 10 m/s wind)", xlabel="time [s]", ylabel="kN")
    axs[1].set(title="predicted touchdown time t + tgo (flat = consistent)", xlabel="time [s]", ylabel="s", ylim=(40, 90))
    axs[2].set(title="altitude, Phase I", xlabel="time [s]", ylabel="m", ylim=(-500, 5200))
    axs[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/earth_03_ablation_{noz}.png"); plt.close(fig)


# ------------------------------------------------------------- 4 oblateness
def oblateness():
    say(f"  {'lat':>4s} {'|g_eff| J4 [m/s2]':>17s} {'|g| sph-J2 [mm/s2]':>19s} {'J2-J4 [mm/s2]':>14s} | "
        f"{'td err J2':>9s} {'drift J2':>8s} | {'td err sph':>10s} {'drift sph':>9s}")
    for lat in (0.0, 28.5, 52.0, 75.0):
        L = LandingFrame(lat, 0.0)
        g4, g2, g0 = (L.g_eff_L(np.zeros(3), n) for n in (4, 2, 0))
        row = []
        for nz in (2, 0):
            sim = EarthLanding(lat=lat, lon=0.0, nzonal_onboard=nz)
            o = sim.fly(R0, V0, phases=(1,))
            i = o["phase"] == 1; tf = o["t"][i] + o["tgo"][i]
            row.append((np.linalg.norm(o["final"]["r"] - [0, 0, 100]), tf.max() - tf.min()))
        say(f"  {lat:4.0f} {np.linalg.norm(g4):17.5f} {np.linalg.norm(g2-g0)*1e3:19.2f} {np.linalg.norm(g4-g2)*1e3:14.3f} | "
            f"{row[0][0]:9.3f} {row[0][1]:8.2f} | {row[1][0]:10.3f} {row[1][1]:9.2f}")


# -------------------------------------------------------------- 5 excursion
def excursion():
    r0, v0 = np.array([-2500.0, 0.0, 1800.0]), np.array([50.0, 0.0, -120.0])
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.6))
    for k, exc in enumerate((False, True)):
        sim = EarthLanding()
        o = sim.fly(r0, v0, phases=(1,), excursion=exc, tgo_targets=(45.0, 25, 15))
        f = o["final"]
        say(f"  excursion correction {'ON ' if exc else 'OFF'}: min altitude {o['r'][:,2].min():7.1f} m (target 100 m), "
            f"end err {np.linalg.norm(f['r']-[0,0,100]):.3f} m, peak thrust {o['T'].max()/1e3:.0f} kN")
        lab = "with Sec. 6 correction" if exc else "without correction"
        axs[0].plot(o["r"][:, 0], o["r"][:, 2], color=SERIES[k], label=lab)
        axs[1].plot(o["t"], o["T"] / 1e3, color=SERIES[k])
        axs[2].plot(o["t"], o["tgo"], color=SERIES[k])
    limit_line(axs[0], 100, "100 m gate"); limit_line(axs[0], 0, "ground")
    axs[0].set(title="Phase I altitude vs downrange", xlabel="downrange [m]", ylabel="altitude [m]")
    axs[1].set(title="thrust", xlabel="time [s]", ylabel="kN")
    axs[2].set(title="time-to-go", xlabel="time [s]", ylabel="s")
    axs[0].legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/earth_05_excursion.png"); plt.close(fig)


# ------------------------------------------------------------ 6 Monte Carlo
def mc_case(seed, k):
    """Dispersed case k (independently seeded, so any run can be replayed)."""
    rng = np.random.default_rng([seed, k])
    r0 = R0 + np.array([rng.uniform(-1000, 1000), rng.uniform(-200, 200), rng.uniform(-1000, 1000)])
    v0 = V0 + np.array([rng.uniform(-10, 10), rng.uniform(-5, 5), rng.uniform(-15, 15)])
    truth = Vehicle(CA_scale=rng.uniform(0.9, 1.1), eta_scale=rng.uniform(0.75, 1.25),
                    thrust_scale=rng.uniform(0.98, 1.02), isp_scale=rng.uniform(0.99, 1.01),
                    rho_scale=rng.uniform(0.85, 1.15))
    wind = (rng.uniform(0, 12), rng.uniform(0, 360))
    tgt = (rng.uniform(-50, 50), rng.uniform(-50, 50))
    return r0, v0, truth, wind, tgt, rng


def run_case(seed, k):
    r0, v0, truth, wind, tgt, rng = mc_case(seed, k)
    sim = EarthLanding(vehicle=truth, wind=shear_wind(*wind), nav_noise=(0.05, 0.01), rng=rng)
    sim.max_steps = 2500
    o = sim.fly(r0, v0, retarget=tgt); o["target"] = np.array(tgt)
    m = metrics(o, truth.m0); m["o"] = o
    m["case"] = dict(r0=r0, v0=v0, wind=wind, tgt=tgt, CA=truth.CA_scale, eta=truth.eta_scale,
                     thrust=truth.thrust_scale, rho=truth.rho_scale)
    return m


def monte_carlo(n, seed):
    runs = []
    for k in range(n):
        m = run_case(seed, k)
        runs.append(m)
        say(f"  run {k+1:2d}: td err {m['pos']:6.3f} m  vz {m['vz']:+.3f}  vh {m['vh']:.3f} m/s  tilt {m['tilt']:5.2f}°  "
            f"prop {m['prop']:5.0f} kg  sat {m['sat']:4.1f}%  {'DEPLETED' if m['depleted'] else ''}")
    _mc_report(runs, n)


def _mc_report(runs, n):
    P = np.array([m["pos"] for m in runs]); VZ = np.array([m["vz"] for m in runs])
    PR = np.array([m["prop"] for m in runs])
    say(f"  -> touchdown error: mean {P.mean():.3f} m, max {P.max():.3f} m; |vz| max {np.abs(VZ).max():.3f} m/s; "
        f"propellant mean {PR.mean():.0f} kg, max {PR.max():.0f} kg (capacity {Vehicle().m0-Vehicle().m_dry:.0f} kg)")
    fig, axs = plt.subplots(2, 3, figsize=(15, 7))
    for m in runs:
        o = m["o"]
        for p in (1, 2, 3):
            i = o["phase"] == p
            axs[0, 0].plot(o["r"][i, 0], o["r"][i, 2], color=PHASE_COLORS[p], lw=0.7)
            axs[0, 1].plot(o["t"][i], o["T"][i] / 1e3, color=PHASE_COLORS[p], lw=0.7)
            axs[0, 2].plot(o["t"][i], o["tilt"][i], color=PHASE_COLORS[p], lw=0.7)
            axs[1, 0].plot(o["t"][i], o["tgo"][i], color=PHASE_COLORS[p], lw=0.7)
        axs[1, 1].plot(o["final"]["r"][0] - o["target"][0], o["final"]["r"][1] - o["target"][1], "o",
                       color=SERIES[0], ms=5, mec="white", mew=1)
    axs[1, 2].hist(PR, bins=12, color=SERIES[0], edgecolor="white")
    axs[0, 0].set(title="altitude vs downrange", xlabel="downrange [m]", ylabel="altitude [m]")
    axs[0, 1].set(title="thrust", xlabel="time [s]", ylabel="kN")
    axs[0, 2].set(title="thrust-axis tilt from vertical", xlabel="time [s]", ylabel="deg")
    axs[1, 0].set(title="time-to-go", xlabel="time [s]", ylabel="s")
    axs[1, 1].set(title="touchdown miss relative to (re-)target", xlabel="x [m]", ylabel="y [m]")
    axs[1, 1].set_aspect("equal", adjustable="datalim")
    axs[1, 2].set(title=f"propellant used (capacity {Vehicle().m0-Vehicle().m_dry:.0f} kg)", xlabel="kg", ylabel="runs")
    for p in (1, 2, 3):
        axs[0, 0].plot([], [], color=PHASE_COLORS[p], label=f"Phase {p}")
    axs[0, 0].legend()
    fig.suptitle(f"Earth landing Monte Carlo ({n} runs): IC, density ±15 %, CA ±10 %, plume η ±25 %, "
                 "thrust ±2 %, Isp ±1 %, wind 0-12 m/s, re-target ±50 m", fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/earth_06_montecarlo.png"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--only", default="123456"); a = ap.parse_args()
    rng = np.random.default_rng(a.seed); t0 = time.time()
    if "1" in a.only: say("=== 1. Nominal Earth mission ==="); nominal()
    if "2" in a.only: say("\n=== 2. Retro-propulsion plume / drag interaction ==="); plume_study()
    if "3" in a.only: say("\n=== 3. Ablation: which Earth model terms matter (10 m/s wind) ==="); ablation()
    if "4" in a.only: say("\n=== 4. Oblateness & rotation vs pad latitude (Phase I, end-of-phase error) ==="); oblateness()
    if "5" in a.only: say("\n=== 5. Altitude-excursion prevention ==="); excursion()
    if "6" in a.only: say(f"\n=== 6. Monte Carlo ({a.n} runs) ==="); monte_carlo(a.n, a.seed)
    say(f"\nwall time {time.time()-t0:.0f} s")
    open(f"{OUT}/earth_summary_{a.only}.txt", "w", encoding="utf-8").write("\n".join(LINES))
