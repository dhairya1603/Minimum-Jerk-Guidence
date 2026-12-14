# Minimum-jerk explicit guidance: lunar reproduction and Earth-return extension

Reference paper: R. Padhi, A. Banerjee, P. S. V. S. Sai Kumar, S. P. Parvathi,
*Attitude Constrained Robust Explicit Guidance for Terminal Phase of Autonomous
Lunar Soft-Landing*, J. Astronaut. Sci. 71:20 (2024).

This note covers (1) what was implemented to reproduce the paper, (2) corrections
to the printed equations, and (3) every change needed to fly the same guidance law
to a soft landing on Earth, with the evidence for each change.

---------------------------------------------------------------------------------

## 1. The guidance law (unchanged core, `mjg/minjerk.py`)

Working in time-to-go τ = t_f − t with the double-integrator model r̈ = a and jerk
u = ȧ as pseudo-control, minimising ½∫uᵀu with hard r, v, a boundary conditions at
both ends gives the explicit acceleration command (paper Eqs. 21–24):

    Z_r = r − r_f + v_f T − a_f T²/2,   Z_v = v − v_f + a_f T,   Z_a = a − a_f
    c1 =  10 Z_r/T³ +  4 Z_v/T² +   Z_a/(2T)
    c2 = −15 Z_r/T⁴ −  7 Z_v/T³ −   Z_a/T²
    c3 =   6 Z_r/T⁵ +  3 Z_v/T⁴ +   Z_a/(2T³)
    a(τ) = 20 c3 τ³ + 12 c2 τ² + 6 c1 τ + a_f

The time-to-go T is chosen by minimising a second cost,
J_a = Γ T + ½∫(a − ā)ᵀ(a − ā)dτ with ā = (a0 + a_f)/2. Setting dJ_a/dT = 0 gives a
quartic with no cubic term, which is solved in closed form (Ferrari/Cardano, App. 2).
Γ is re-tuned every cycle (Eq. 38) so that, without disturbances, the re-solved T
equals the predicted T − Δt (Sec. 5). Sec. 6 detects and removes altitude excursions
by re-solving T so that the planned altitude minimum touches z_f.

### 1.1 Corrections to the printed equations (verified symbolically with SymPy)

| Eq. | Printed | Correct |
|---|---|---|
| (31), (35a) | t⁴ coefficient `3a0ᵀa0 + 3a_fᵀa_f + a0ᵀa_f + 35ΔaᵀΔa (+70Γ)` | **`70Γ + 47/4 a0ᵀa0 + 37/2 a0ᵀa_f + 47/4 a_fᵀa_f`** |
| (33) | linear term `−1200 (v0 − v_f)ᵀ(r0 − r_f)` | **`−1200 (v0 + v_f)ᵀ(r0 − r_f)`** ((35d) is right) |
| (35e) | `−1800 (r0ᵀr0 + 2r0ᵀr_f − r_fᵀr_f)` | **`−1800 (r0 − r_f)ᵀ(r0 − r_f)`** |
| (41) | `c_z3 t⁵ + c_z3 t⁴ …` | `c_z3 t⁵ + c_z2 t⁴ …` |
| (102) | `d = 2b2³/27 − b2b1/3 + c` | `d = 2b2³/27 − b2b1/3 + b0` |

Check: for a0 = a_f = A with r, v consistent with constant acceleration, the optimum
is a ≡ A, so the integral in J_a must vanish. With the corrected coefficients it is
exactly zero; with the printed ones it is 35 A²T⁴/(70T³) ≠ 0. The corrected quartic's
root also matches a brute-force numerical minimisation of J_a to 1e-3 s.
Eq. (52) (excursion quintic) was re-derived and is **correct as printed**.

### 1.2 Implementation choices the paper leaves open

* **Acceleration "state" fed to the law.** I use the *guidance-model* acceleration:
  applied thrust/m plus model gravity (the accelerometer's specific force plus model
  gravity). Feeding the truth kinematic acceleration (spherical-Moon gravity and
  centripetal terms of ~0.01 m/s²) makes the Γ-tuned time-to-go drift by
  +0.35 s per 0.1 s step and stretches Phase I from 175 s to 196 s. With the model
  acceleration Phase I takes 171 s (paper ≈170 s).
* **Countdown below 8 s.** As the state converges the quartic's coefficients all go
  to zero and its root stalls (seen as tgo stuck at ≈8 s, loitering). Below 8 s,
  T is counted down instead of re-solved. Coefficients are still refreshed down to
  2 s, then frozen (paper Sec. 7).
* **Thrust-feasibility guard (extension).** When the Sec. 6 correction would shorten
  T so much that the planned thrust exceeds 95 % of T_max, T is bisected back
  toward the uncorrected value. This trades a residual excursion for keeping the
  terminal constraints. The paper notes the problem but proposes no remedy.
* Exact quintic (companion matrix) and the paper's quartic + ½-convex-combination
  are both available (`excursion_mode="exact" | "paper"`).

## 2. Lunar reproduction (`run_lunar.py`)

Truth model: spherical Moon, rotating pad frame (Coriolis + centrifugal), variable
mass, Isp 300 s, thrust 640–1600 N, ±35 N/s rate limit (Eqs. 54–58), 0.1 s guidance
cycle, RK4 propagation. Guidance model: flat Moon, constant g (as in the paper).
Γ0 values exactly as in Sec. 7.1.

| Result | Paper | This reproduction |
|---|---|---|
| Phase I / II / III duration | ≈170 / 75 / 45 s | 171 / 62 / 37 s nominal (II, III depend on re-target distance) |
| Γ range | ≈ −0.1 … 0.2 | −0.13 … 0.16 |
| Touchdown (15 dispersed runs, Table 1) | "pin-point" | < 5 mm, v_z ≈ −0.011 m/s |
| Terminal β | 90° | 90.00° every phase |
| Path perturbation recovery (5 cases) | recovered | end-of-Phase-I error < 2 cm |
| Altitude excursion (5 cases, dips to −139 m) | prevented | min altitude ≥ 90 m, final error ≈ 2 cm |
| Hand-over continuity (1200 N) | only min-jerk | min-jerk 1199 N; Apollo-2nd-order 772 N; CTVG 1132 N |
| Terminal attitude | CTVG fails | CTVG β_f = 96.8° |

Figures: `figures/lunar_01..05_*.png` (paper Fig. numbers are given in each panel title).

---------------------------------------------------------------------------------

## 3. Earth-return extension (`mjg/earth/`, `run_earth.py`)

### 3.1 Scenario and vehicle

A 4.5 m blunt capsule (13.2 t at ignition, 5.4 t propellant) descends heat-shield
first near terminal velocity (≈150 m/s at 5 km). It lights **forebody retro-engines
whose plumes exhaust into the oncoming flow**, then flies the paper's three-phase
terminal sequence: Phase I to a hover gate 100 m above the pad, Phase II re-target
to 20 m above a site within ±50 m, Phase III 1-D vertical descent. Engines:
260 kN vacuum, 30–100 % throttle, Isp_vac 310 s, 0.30 m² exit area, ±150 kN/s,
thrust-direction slew ≤ 20°/s. Pad at 28.5° N by default.

### 3.2 Truth environment (all new)

| Effect | Model |
|---|---|
| Earth shape | WGS-84 ellipsoid; pad frame Z = geodetic up, X = downrange azimuth |
| Gravity / oblateness | zonal J2, J3, J4 (checked against the gradient of the potential to 1e-8 m/s²) |
| Rotation | integration in ECEF: −2ω×v − ω×(ω×r) |
| Atmosphere | US Standard Atmosphere 1976 (0–86 km), density dispersion |
| Wind | 1/7-power boundary-layer profile (10 m reference), any direction |
| Aerodynamics | axial C_A(M)·cos α along the body axis + normal force (C_Nα sinα\|cosα\| + side cross-flow drag) |
| **Plume–freestream interaction** | aero force multiplied by η(C_T), C_T = T/(q S). Peripheral nozzles: η = 1/(1+e^{(C_T−2)/0.35}) (drag kept for C_T ≲ 1, lost by C_T ≈ 3). Central nozzle: η = e^{−C_T/0.15} (little or no drag kept). Trend from Korzun, Braun & Cruz (2009) and Jarvinen & Adams data. |
| Engine back-pressure | T = throttle·T_vac − p_amb·A_e; mass flow set by throttle; thrust limits vary with altitude |
| Actuators | thrust-magnitude bounds, thrust-rate limit, thrust-direction slew-rate limit, propellant depletion |

### 3.3 Changes to the guidance scheme for Earth

The law in §1 is kept intact: it still plans *total kinematic acceleration* in the
pad frame. Everything around it changes.

1. **Terminal conditions.** a_f = 0 at the hover gates and at touchdown, i.e. thrust
   balances gravity (plus any wind load). This keeps the paper's attitude constraint
   (β_f = 90°) exactly when there is no wind.
2. **Force inversion (the main change).** The commanded acceleration is turned
   into a thrust vector through the onboard force model:

       m a_cmd = F_T + F_aero(b = F_T/|F_T|, C_T = |F_T|/(qS)) + m (g_J2(r) − ω×(ω×r) − 2ω×v)

   Aerodynamic force depends on the attitude (b ∥ F_T, because the engines are strapped
   down) and on C_T through the plume shielding η, so this is solved by a damped
   fixed-point iteration (≤ 8 iterations, converges in 2–4).
3. **Acceleration state = model-consistent estimate:**
   a = (k̂·T·b + F_aero,onboard)/m + g_J2 − ω×(ω×r) − 2ω×v.
   This preserves the paper's thrust/attitude continuity, while wind, density and
   aero errors enter as position and velocity disturbances that the closed loop
   corrects. Feeding the raw accelerometer instead ("IMU state") **diverges** whenever
   aerodynamics is significant (see ablation): wind and aero errors of 0.1–1 m/s²
   push the Γ-tuned time-to-go into a runaway (tgo → 0, Γ → large, thrust saturates).
4. **Altitude-dependent thrust limits** (exit-pressure loss) in the limiter, and a
   **thrust-direction slew-rate limit**.
5. **Onboard thrust-scale estimator.** k̂ is a first-order filter of
   ((m f_IMU − F_aero,onboard)·b)/T, updated only for q < 30 Pa (where aero
   uncertainty cannot bias it) and clamped to ±5 %. Without it, a 2 % thrust error
   left touchdown v_z at up to ±0.45 m/s through the final 2 s with frozen
   coefficients; with it, |v_z| ≈ 0.02–0.05 m/s.
6. **Constraint-aware initial time-to-go (replaces hand-tuned Γ0).** On Earth, drag
   nearly balances weight at ignition, so the minimum-throttle floor is close. A fixed
   T can then plan sub-minimum thrust for half the phase, followed by a saturated
   hover-slam (seen in the Monte Carlo before this change: Phase I ended 23 m above
   ground instead of at the 100 m gate). Now candidate T ∈ [15, 120] s are scanned:
   each min-jerk plan is inverted through the onboard force model (gravity,
   Coriolis, aero with plume shielding), candidates whose thrust leaves
   [1.05 T_min(h), 0.90 T_max(h)] are rejected, and the feasible T with the least
   thrust impulse (≈ propellant) is chosen. Γ0 = Γ(T) then comes from Eq. (38).
   After that the paper's Γ-update runs unchanged. Phases II/III use Γ(25 s), Γ(15 s).
7. Phase III horizontal station-keeping uses PID (an integral term rejects the
   ground-level crosswind load), and it holds the re-targeted site. Phase III ends at
   ground contact, so the reported touchdown velocity is the contact velocity.

### 3.4 Results (from `figures/earth_summary_*.txt`)

**Nominal (no wind):** auto-selected T = 56 s. Phase I 58.8 s, II 25.9 s, III 15.1 s;
throttle 0.31–0.80; max q 8.7 kPa (M 0.48). Touchdown error < 1 mm, contact
v_z = −0.04 m/s, attitude vertical, 4,227 kg of 5,400 kg propellant used.

**Plume interaction (Phase I):** with peripheral nozzles aerodynamics still provides
39 % of the decelerating impulse (3,959 kN·s aero vs 6,227 kN·s thrust). With a
central nozzle the drag collapses at ignition (113 kN → 0.9 kN), and Phase I needs
25 % more thrust impulse and ≈460 kg more propellant.

**Ablation, 10 m/s wind (which model terms are necessary):**

| Guidance variant | Peripheral nozzles | Central nozzle |
|---|---|---|
| Full Earth model (proposed) | OK; 4,336 kg; jerk RMS 0.53 | OK; 4,630 kg; jerk RMS 0.39 |
| Plume-blind aero model (assumes engine-off drag) | **fails** (5.2 km miss) | **fails** (6.0 km miss, 54 % saturated) |
| No aero model (lunar law unchanged) | lands, but +558 kg (+13 %) and 4× time-to-go drift | OK (drag is gone anyway) |
| Spherical gravity onboard | OK | OK |
| Raw IMU acceleration state | **fails** (diverges) | OK (no aero left to mis-measure) |

The plume-aware aero model and the model-consistent acceleration state are what
decide success or failure. The plume-blind variant fails with both nozzle layouts.
During development, with other vehicle sizings, the "no aero model" variant
sometimes failed outright as well, so its peripheral-nozzle pass is marginal, not
robust.

**Oblateness:** the J2 term changes |g| by 14–30 mm/s² relative to a sphere
over the latitudes tested (J3/J4 add < 0.2 mm/s²). Over a ≈1-minute closed-loop descent,
feedback absorbs this: the end-of-Phase-I error changes by only a few cm
(0.14 m with J2 onboard vs 0.12–0.17 m spherical). J2 matters more for longer arcs
and open-loop predictions (e.g. the backup tgo fits), and it is free to include.

**Altitude excursion in the atmosphere:** an aggressive low start
(1.8 km, −120 m/s, 2.5 km downrange) dips to 85 m. With the Sec. 6 correction the
minimum is 99.7 m, and Phase I still ends within 0.35 m.

**Monte Carlo (40 runs, every run independently seeded and replayable with
`run_case(seed, k)`):** IC ±1 km / ±200 m / ±10–15 m/s, density ±15 %, C_A ±10 %,
plume η ±25 %, thrust ±2 %, Isp ±1 %, wind 0–12 m/s any direction, re-target
±50 m, navigation noise 5 cm / 1 cm/s.
**40/40 safe landings**: mean miss 0.028 m, worst 0.39 m; worst contact |v_z|
0.34 m/s; attitude within 0.3° of vertical; propellant mean 4,378 kg, worst 5,108 kg
of 5,400 kg (5 % margin). Before changes 5–6 were added, the same campaign had
2–3 failures (propellant depletion and a saturated hover-slam).

## 4. Limitations and next steps

* Aero and plume coefficients are engineering estimates for a generic blunt body;
  substitute CFD or wind-tunnel tables (`Vehicle.M_tab/CA_tab`, `eta()`).
* Attitude dynamics are represented only by a slew-rate limit (no rigid-body pitch
  loop, no aero moments, no plume-induced moment or instability at high C_T).
* The scenario is subsonic (the capsule is near terminal velocity). For a
  supersonic-retropropulsion start, extend `CA_tab` and validate η vs Mach.
* Hovering phases are propellant-expensive on Earth (≈30 kg/s). A production design
  would shorten Phase II/III or merge them; the framework supports any phase list.
* The excursion fix and the guidance cost do not include thrust bounds (as in the
  paper). Only the initial-tgo scan, the feasibility guard and the limiter enforce
  them.
* Occasionally the time-to-go quartic briefly selects a distant root (a spike in
  tgo for a few cycles, visible in the Monte Carlo plot). Rate-limiting tgo changes
  or choosing the root closest to the prediction when the minimum jumps would
  remove this.
* The thrust-scale estimator assumes the onboard mass is known; mass and thrust
  errors are not separable from one accelerometer axis.
