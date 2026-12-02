# SINGULARITY — Architecture

This document describes how SINGULARITY renders a black hole: the coordinate
systems, the geodesic equations, the numerical methods, the emission model, the
GPU pipeline, and the limits of what is simulated.

## 1. Design principles

1. **The lensing is the simulation.** Every pixel is produced by integrating a
   null geodesic through a curved spacetime. There is no screen-space warp, no
   pre-rendered background, and no painted "photon ring".
2. **Separate physics from presentation.** The metrics, geodesic integrators,
   disk model and redshift model are plain Python modules with no rendering
   dependency. The GLSL implementation mirrors them, and the Python reference
   integrator is used for the scientific overlay and for validation.
3. **HDR first.** The ray tracer writes unbounded radiance to a floating-point
   target; exposure, bloom and tone mapping happen afterwards.
4. **Scale-free geometry.** Geometry is expressed in units of the gravitational
   radius `M = GM/c²` (geometric units `G = c = 1`). Changing the mass changes
   the physical readouts and the disk temperature, not the shape of the image.

## 2. Technology

| Layer | Choice |
| --- | --- |
| Language | Python 3.11+ (tested on 3.14) |
| Window + UI | Qt 6 via PySide6 |
| OpenGL binding | moderngl (4.3 core profile) |
| Shaders | GLSL 4.30 fragment shaders |
| Numerics | NumPy, optional SciPy for validation |
| Capture | Pillow |

Qt was selected over an embedded browser and over immediate-mode game UIs
because it provides accessible, native, high-quality typography and layout while
still allowing a full-window OpenGL viewport. Panda3D is a capable engine, but
it adds a scene-graph and asset pipeline that this application does not need:
the scene is one full-screen ray-traced pass plus a small line overlay. Using a
raw GPU fragment shader gives complete control over the geodesic integrator.

The GL viewport is backed by a Qt `QOpenGLWidget`. Rendering happens into
offscreen floating-point framebuffers at a configurable resolution scale; the
final composite is presented into Qt's framebuffer. UI panels are ordinary Qt
widgets layered above the viewport. No browser, JavaScript, or web runtime is
involved.

## 3. Units and coordinates

* `G = c = 1`.
* `M` is the black-hole mass in metres, `M = GM_vac/c²`.
* Lengths are in `M`; the Schwarzschild radius is `r_s = 2M`.
* The spin parameter is dimensionless, `a = J/(M²c)`, with `|a| ≤ 1`.
* The accretion disk lies in the `z = 0` plane, and the spin axis is `+z`
  (Z-up world).
* Physical readouts convert geometric lengths to km/AU using the selected mass.

Two coordinate descriptions are used:

* **Boyer–Lindquist (BL)** coordinates `(t, r, θ, φ)` for analytic quantities:
  horizons, photon orbits, ISCO, circular-orbit angular velocity and the
  redshift factors.
* **Cartesian Kerr–Schild (KS)** coordinates `(t, x, y, z)` for ray
  integration. KS is horizon-penetrating: the metric is regular at `r_+`, and
  rays can be integrated in Cartesian form without coordinate singularities.

The two are related by

```
x = (r cos φ − a sin φ) sin θ
y = (r sin φ + a cos φ) sin θ
z = r cos θ
```

and `r` is recovered from Cartesian position by the closed-form solution of

```
r⁴ − (x² + y² + z² − a²) r² − a² z² = 0.
```

## 4. Null geodesics

### 4.1 Schwarzschild: exact planar orbit equation

For a non-rotating hole every null geodesic is planar. The renderer constructs
the plane containing the camera position and the ray direction, then integrates
the exact Schwarzschild orbit equation for `u(φ) = 1/r(φ)`:

```
d²u/dφ² = −u + 3 M u².
```

This is derived from the null geodesic equation and is exact in Schwarzschild
coordinates; the only approximation is the numerical integration. The initial
conditions are

```
u(0) = 1/r₀
du/dφ(0) = −u₀ cot ψ
```

where `ψ` is the coordinate angle between the ray and the outward radial
direction. A static observer at `r₀` measures an angle `α` with
`sin α = sin ψ √(1 − r_s/r₀)`; the ray is built from the camera's local
orthonormal frame using this relation. The impact parameter is
`b = r₀ sin ψ`.

Integration is fourth-order Runge–Kutta in `φ` with a step that shrinks near
the photon sphere (`r = 3M`). A ray is terminated when:

* it crosses the horizon (`r ≤ 2M`): the pixel is black;
* it escapes beyond `r_esc` (default 400M): the asymptotic direction is used to
  sample the star field;
* it reaches the maximum winding budget: treated as captured (this only affects
  a vanishingly thin neighbourhood of the critical curve).

The disk plane is crossed at fixed orbital phase values because the ray plane
and the equatorial plane intersect in a line. Those crossings are solved
analytically, and the radius at each crossing is obtained by interpolating
`u(φ)`. This yields the primary image, the secondary image and higher-order
images without special cases.

### 4.2 Kerr: Hamiltonian integration in Kerr–Schild coordinates

For a rotating hole the renderer integrates the full 4D null geodesic in
Cartesian Kerr–Schild coordinates. The metric is

```
g_μν = η_μν + f l_μ l_ν
f = 2 M r³ / (r⁴ + a² z²)
l_μ = (1, (r x + a y)/(r² + a²), (r y − a x)/(r² + a²), z/r)
```

with inverse

```
g^μν = η^μν − f l^μ l^ν,   l^μ = (−1, l_x, l_y, l_z).
```

For a photon with conserved energy `E = −p_t` and spatial covariant momentum
`p`, the Hamiltonian is

```
H = ½ g^μν p_μ p_ν = ½ (−E² + |p|² − f S²),
S = E + l·p.
```

The equations of motion are

```
dx/dλ = p − f S l
dp/dλ = ½ S² ∇f + f S ∇(l·p)
```

with analytic derivatives of `f` and `l` with respect to `x, y, z`. The time
coordinate is not integrated because the spacetime is stationary.

The camera is a static observer outside the ergosphere. Its local orthonormal
tetrad is built at the camera position by projecting the coordinate basis
vectors orthogonal to `u = ∂_t/√(−g_tt)` and Gram–Schmidt orthonormalising
them. A pixel direction `d` in the camera frame maps to the null covector
`p^μ = u^μ + d·e^μ`; lowering indices and normalising `E` produces the initial
state. This makes the field of view a physically measured angle, not a
coordinate artefact.

Integration is adaptive fourth-order Runge–Kutta with a step proportional to
the areal radius (clamped near the hole). Rays terminate when `r < r_+` (black),
when `r > r_esc` (sky), or after the winding/step budget. The disk plane
(`z = 0`) is detected by sign changes and the crossing point is reconstructed by
Hermite interpolation.

The integrator conserves the Hamiltonian to roughly `10⁻¹²` over a typical ray
and reproduces the analytic Bardeen critical curve for `a = 0.5` and `a = 0.9`
to better than 1% at the finite observer radius used in the test suite.

### 4.3 What is exact and what is numerical

* The metric, the null geodesic equations, the horizon, photon-orbit and ISCO
  formulas are exact (in the idealised Kerr/Schwarzschild spacetime).
* Ray paths are computed numerically. Truncated winding budgets and finite
  step sizes introduce sub-percent errors near the critical curve.
* The accretion flow is a **relativistic thin-disk model**, not a GRMHD
  simulation. The temperature profile is the standard Shakura–Sunyaev /
  Novikov–Thorne-inspired law and the emitted radiation is approximated as a
  local blackbody. Turbulence is procedural.
* The camera is a static observer; no camera motion aberration is applied
  (relativistic aberration of the *disk* radiation is included through the
  photon geodesics and the `g` factor).
* The star field and nebulae are procedural art, not an astronomical catalogue.

## 5. Accretion disk

The disk occupies `r_in ≤ r ≤ r_out` in the equatorial plane. `r_in` is the
ISCO by default. The temperature follows

```
T(r) = T_peak · f(r/r_in) / f_max
f(x) = x^(−3/4) (1 − x^(−1/2))^(1/4)
```

which peaks at `x = 49/36`. Emission is modulated by procedural turbulence:
multi-octave value noise in `(log r, φ − Ω(r)t, z/h)` plus spiral density waves.
The inner disk is hotter and brighter; the outer disk fades smoothly.

For a photon with conserved `E` and `L_z`, hitting a circularly orbiting emitter
with angular velocity `Ω`, the observed-to-emitted frequency ratio is

```
g = E / [u^t (E − Ω L_z)]
  = 1 / [u^t (1 − Ω ξ)],      ξ = L_z/E
u^t = 1 / √(−(g_tt + 2Ω g_tφ + Ω² g_φφ))
```

evaluated in BL coordinates at the hit radius. The observed specific intensity
is `I_obs = g⁴ I_emit` and the observed blackbody temperature is `T_obs = g
T_emit`. This produces Doppler beaming, Doppler colour shift and gravitational
redshift in one consistent factor. Prograde and retrograde disks are supported;
the prograde ISCO for a rapidly spinning hole sits close to the horizon.

The disk is treated as optically thick at the first plane crossing; light that
would pass through is not accumulated. A soft volumetric glow above and below
the midplane is added as an explicitly labelled visual layer, not as a
radiative-transfer result.

## 6. Background and lensing

After a ray escapes, its asymptotic direction samples a procedural sky:

* three layers of hashed stars with blackbody-inspired colours and HDR
  intensities;
* a tilted Milky-Way-like band with fractal dust;
* faint emission nebulae and a few distant galaxies.

Because the sky is sampled with the *lensed* direction, stars are stretched into
arcs and an Einstein ring appears automatically. There is no separate Einstein
ring shader. The photon ring is likewise a consequence of disk light that
completes one or more half-orbits before escaping.

## 7. Rendering pipeline

```
ray-trace (RGBA16F, render_scale)
    │  HDR radiance, geodesic + disk + sky
    ▼
bright pass ──► downsample chain (6 mips) ──► upsample + additive bloom
    │
    ▼
composite: exposure → ACES tone map → grade → vignette → dither → FXAA
    │
    ▼
Qt viewport (sRGB)
```

The scientific overlay (geodesic polylines, horizon/photon/ISCO rings) is drawn
in a separate thin-line pass on top of the composite when enabled.

Quality presets control the render scale, maximum integration steps, winding
budget, disk noise octaves, bloom levels and FXAA. See `singularity/config.py`.

## 8. Scientific mode

The Python reference integrator (independent of the shader) traces selected
rays. Clicking the viewport launches a ray and draws its 3D path, reporting the
fate, closest approach, total bending angle, number of half-orbits, conserved
quantities and the redshift at the disk. A 2D equatorial diagram shows the
horizon, ergosphere, photon orbits, ISCO and the projected ray path.

The panel distinguishes coordinate quantities (BL radius, KS Cartesian
coordinates) from what a local static observer measures (proper circumference,
local angle, observed temperature).

## 9. Performance strategy

* One fragment shader does the expensive work; no large data is transferred
  between CPU and GPU per frame.
* Resolution scale, integration steps and noise octaves are decoupled from the
  UI resolution.
* Bloom uses a fixed mip chain (a handful of small draw calls).
* The Schwarzschild and Kerr paths are compiled as separate program variants;
  unused code is removed by the GLSL preprocessor.
* Shader sources are compiled once at start-up; Qt's GL context is reused.
* The ray tracer is resolution-bound; a 4060-class GPU can run the High preset
  at 1440p, but no FPS claim is made here. The app displays the measured FPS.

## 10. Repository layout

```
main.py                   launcher
singularity/
  app.py                  QApplication, CLI, main window bootstrap
  config.py               state, quality presets, persistence
  presets.py              documented astrophysical presets
  physics/                metrics, geodesics, disk, redshift, units
  engine/                 renderer, camera, shaders, overlay
  ui/                     theme, widgets, panels, main window
tests/                    physics, units, config, preset tests
docs/                     this document, physics notes, performance notes
scripts/                  offline still renderer
```

## 11. Known limitations

* No polarised radiative transfer, no Comptonisation, no jet, no GRMHD.
* The disk is geometrically thin with an artistic glow; no self-consistent
  vertical structure.
* The observed disk is a blackbody approximation; real Sgr A*/M87* emission is
  optically thin and radiatively inefficient.
* The camera is static; no relativistic aberration from camera motion.
* Secondary images are included up to the configured winding budget.
* Procedural sky is artistic; it is not a real star catalogue.
* Physical mass changes readouts and disk temperature, but not the scale-free
  image geometry.
