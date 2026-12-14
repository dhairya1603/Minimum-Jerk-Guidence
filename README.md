# Minimum-jerk guidance: lunar paper reproduction and Earth landing

Python implementation of the attitude-constrained minimum-jerk explicit guidance of
Padhi, Banerjee, Sai Kumar & Parvathi (J. Astronaut. Sci. 71:20, 2024), plus an
extension to a spacecraft landing on **Earth** with:

* US Standard Atmosphere 1976, wind with a boundary-layer profile
* full aerodynamics of a blunt capsule (axial + normal / cross-flow force vs Mach, α)
* **retro-propulsion plume against the oncoming flow**: drag shielding η(C_T),
  C_T = T/(qS), for peripheral or central nozzles; thrust loss from ambient back-pressure
* **Earth oblateness** (J2, J3, J4 on the WGS-84 ellipsoid) and Earth rotation
  (Coriolis + centrifugal)
* thrust, thrust-rate, attitude-slew and propellant limits

Only `numpy` and `matplotlib` are required.

```
pip install numpy matplotlib
python run_lunar.py           # reproduces paper Sec. 7 (Figs. 5-31), ~3-4 min
python run_earth.py           # Earth experiments + 30-run Monte Carlo, ~5 min
python run_earth.py --only 1  # just the nominal Earth mission
```

Figures go to `figures/`, and numeric results to `figures/*_summary*.txt`.
**Read `docs/TECHNICAL_NOTE.md`** for the equations, the corrections to the printed
paper, every Earth-specific change, and the results.

## Layout

| Path | Contents |
|---|---|
| `mjg/minjerk.py` | the guidance law: Eqs. 21–26, time-to-go quartic (corrected), Γ auto-tuning (Eq. 38), altitude-excursion prevention (Sec. 6) |
| `mjg/polyroots.py` | closed-form quartic/cubic solver (App. 2) with Newton polishing |
| `mjg/thrust.py` | thrust and thrust-rate limiter (Eqs. 54–58) |
| `mjg/baselines.py` | 2nd-order polynomial (Apollo) guidance and CTVG, for the Sec. 7.4 comparison |
| `mjg/lunar.py` | lunar truth model and phase sequencer |
| `mjg/earth/atmosphere.py` | US76 |
| `mjg/earth/geodesy.py` | WGS-84, J2–J4 gravity, pad-fixed landing frame |
| `mjg/earth/vehicle.py` | capsule, engines, aerodynamics, plume-interaction model |
| `mjg/earth/sim.py` | Earth closed loop: force inversion, model-consistent acceleration state, thrust estimator, constraint-aware time-to-go |
| `run_lunar.py`, `run_earth.py` | experiments and plots |

## Using the Earth simulator

```python
from mjg.earth.sim import EarthLanding
from mjg.earth.vehicle import Vehicle

sim = EarthLanding(lat=28.5, lon=-80.6, az=90,            # pad and downrange azimuth
                   vehicle=Vehicle(nozzle="peripheral"),  # truth vehicle (dispersions: CA_scale, rho_scale, ...)
                   wind=lambda h: [0, 8, 0])               # wind in pad frame [m/s]
out = sim.fly(rL0=[-2500, 0, 5000], vL0=[35, 0, -150], retarget=(20, -10))
print(out["final"])            # touchdown position/velocity/mass
```

Vehicle aero/plume coefficients are engineering estimates. Replace `Vehicle.M_tab`,
`CA_tab`, `CNa`, `Cdc` and `eta()` with data for your configuration.
