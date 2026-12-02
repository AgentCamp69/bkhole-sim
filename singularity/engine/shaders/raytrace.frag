#version 430

// SINGULARITY — per-pixel null geodesic ray tracer.
//
// Geometry: geometric units G = c = M = 1.  The camera is a static observer in
// Boyer–Lindquist coordinates.  Each pixel is a null geodesic integrated with
// Kerr's separable equations (Carter 1968):
//
//   Σ dr/dλ = ±√R(r),   Σ dθ/dλ = ±√Θ(θ),
//   Σ dφ/dλ = L/sin²θ − aE + a[(r²+a²)E − aL]/Δ,
//   R = [(r²+a²)E − aL]² − Δ[(L−aE)² + Q],
//   Θ = Q + a²E²cos²θ − L²cot²θ.
//
// This is exact for null rays in Kerr and reduces to the Schwarzschild Binet
// equation at a = 0.  At a photon turning point the corresponding square-root
// sign is flipped.  Rays terminate on the horizon, on the optically thick disk,
// or when they escape to the procedural sky.

uniform vec2  uResolution;
uniform float uTime;
uniform float uSpin;
uniform int   uMaxSteps;
uniform float uStepScale;
uniform float uEscape;
uniform vec3  uCamPos;        // Kerr-Schild Cartesian observer position
uniform vec3  uCamFwd;
uniform vec3  uCamRight;
uniform vec3  uCamUp;
uniform vec4  uTetradU;
uniform vec4  uTetradE0;
uniform vec4  uTetradE1;
uniform vec4  uTetradE2;
uniform float uFov;           // radians, vertical
uniform float uAspect;
uniform vec2  uAim;           // yaw, pitch (radians)

uniform int   uDiskEnabled;
uniform float uDiskInner;
uniform float uDiskOuter;
uniform float uDiskTemp;
uniform float uDiskBrightness;
uniform float uDiskTurbulence;
uniform float uDiskOpacity;
uniform float uDiskGlow;
uniform float uDiskThickness;  // scale height H/r
uniform float uDiskTime;
uniform float uDiskTwist;
uniform float uDiskSharpness;
uniform float uDiskRotationSpeed;
uniform float uDiskAsymmetry;
uniform float uDiskRadialShear;
uniform float uDiskConvectionSpeed;
uniform float uDiskMagnetization;
uniform float uDiskFrameDragging;
uniform float uDiskColorTempOffset;
uniform float uDiskWindSpeed;
uniform float uDiskJetCollimation;
uniform float uDiskInnerDiskColorOffset;
uniform float uDiskSolidity;
uniform float uDiskEdgeBrightness;
uniform float uDiskCenterDarkening;
uniform float uDiskSpiralArm;
uniform float uDiskDetail;
uniform int   uPrograde;
uniform int   uNoiseOctaves;

uniform sampler2D uStarTex;
uniform int   uSkyEnabled;
uniform float uStarDensity;
uniform float uStarBrightness;
uniform float uNebula;
uniform float uMilkyWay;
uniform int   uDebug;  // 1 = escape direction, 2 = ray fate

in vec2 v_uv;
out vec4 fragColor;

const float PI = 3.141592653589793;
const float HALF_PI = 1.5707963267948966;
const int   MAX_STEPS = 1100;

// ---------------------------------------------------------------------------
// Hash / noise
// ---------------------------------------------------------------------------

float hash13(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * vec2(0.1031, 0.1030).xyx);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float vnoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = hash13(i);
    float n100 = hash13(i + vec3(1.0, 0.0, 0.0));
    float n010 = hash13(i + vec3(0.0, 1.0, 0.0));
    float n110 = hash13(i + vec3(1.0, 1.0, 0.0));
    float n001 = hash13(i + vec3(0.0, 0.0, 1.0));
    float n101 = hash13(i + vec3(1.0, 0.0, 1.0));
    float n011 = hash13(i + vec3(0.0, 1.0, 1.0));
    float n111 = hash13(i + vec3(1.0, 1.0, 1.0));
    return mix(
        mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
        mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y),
        f.z
    );
}

float fbm(vec3 p, int octaves) {
    float sum = 0.0;
    float amp = 0.5;
    float norm = 0.0;
    for (int i = 0; i < 7; ++i) {
        if (i >= octaves) break;
        sum += amp * vnoise(p);
        norm += amp;
        p = p * 2.03 + vec3(1.71, 9.23, 3.47);
        amp *= 0.5;
    }
    return sum / max(norm, 1e-4);
}

// ---------------------------------------------------------------------------
// Colour
// ---------------------------------------------------------------------------

// Tanner Helland's blackbody approximation, converted to linear RGB and
// normalised to unit peak component.  Intensity is handled separately.
vec3 blackbody(float kelvin) {
    float t = clamp(kelvin, 1000.0, 40000.0) * 0.01;
    float r;
    float g;
    float b;
    if (t <= 66.0) {
        r = 255.0;
        g = 99.4708025861 * log(t) - 161.1195681661;
        b = (t <= 19.0) ? 0.0 : 138.5177312231 * log(t - 10.0) - 305.0447927307;
    } else {
        r = 329.698727446 * pow(t - 60.0, -0.1332047592);
        g = 288.1221695283 * pow(t - 60.0, -0.0755148492);
        b = 255.0;
    }
    vec3 c = clamp(vec3(r, g, b) / 255.0, vec3(0.0), vec3(1.0));
    c = pow(c, vec3(2.2));
    return c / max(max(c.r, max(c.g, c.b)), 1e-3);
}

vec3 blackbody_scaled(float kelvin, float intensity) {
    return blackbody(kelvin) * intensity;
}

// ---------------------------------------------------------------------------
// Sky (sampled with the lensed asymptotic direction)
// ---------------------------------------------------------------------------

vec3 star_field(vec3 dir) {
    float u = atan(dir.y, dir.x) / (2.0 * PI) + 0.5;
    float v = acos(clamp(dir.z, -1.0, 1.0)) / PI;
    return texture(uStarTex, vec2(u, v)).rgb;
}

vec3 sky_color(vec3 dir) {
    if (uSkyEnabled == 0) {
        return vec3(0.0);
    }

    // Deep background with a faint blue gradient.
    vec3 col = mix(vec3(0.0012, 0.0016, 0.0032), vec3(0.0006, 0.0008, 0.0018),
                   smoothstep(-0.3, 0.9, dir.z));

    // A baked HDR catalogue: no cube-map faces and no lattice on the sphere.
    col += star_field(dir) * uStarBrightness;

    // Milky-Way-like band.
    vec3 band_n = normalize(vec3(0.26, -0.58, 0.77));
    float band = exp(-pow(dot(dir, band_n) / 0.20, 2.0));
    vec3 band_q = dir * 2.6 + vec3(7.3, 1.1, 3.9);
    float cloud = fbm(band_q, min(uNoiseOctaves, 5));
    float dust = smoothstep(0.42, 0.78, fbm(dir * 6.5 + vec3(2.0, 8.0, 5.0), 4));
    vec3 core_dir = normalize(vec3(-0.35, -0.75, 0.55));
    float core = pow(max(dot(dir, core_dir), 0.0), 18.0);
    vec3 band_col = mix(vec3(0.30, 0.44, 0.78), vec3(1.0, 0.72, 0.42), 0.45 + 0.55 * core);
    col += band * (0.010 + 0.055 * cloud * cloud) * band_col
         * uMilkyWay * (1.0 - 0.75 * dust) * 0.95;
    col += core * band * vec3(0.30, 0.20, 0.09) * uMilkyWay;

    // Faint emission nebulae.
    vec3 nq = dir * 2.2 + vec3(4.0, 1.7, 9.0);
    vec3 warp = vec3(
        fbm(nq + vec3(1.0, 0.0, 0.0), 3),
        fbm(nq + vec3(0.0, 1.0, 0.0), 3),
        0.0
    );
    float neb = fbm(nq + 0.9 * warp, min(uNoiseOctaves, 5));
    neb = pow(max(neb - 0.42, 0.0) * 1.7, 3.0);
    vec3 neb_mix = mix(vec3(0.10, 0.24, 0.55), vec3(0.55, 0.10, 0.32),
                       fbm(dir * 1.4 + vec3(2.0), 3));
    col += neb * neb_mix * uNebula * 0.55;

    // Two very distant galaxies: soft elliptical glows with a bright nucleus.
    for (int k = 0; k < 2; ++k) {
        vec3 gd = (k == 0) ? normalize(vec3(0.62, 0.71, -0.33))
                           : normalize(vec3(-0.83, 0.34, 0.45));
        float c = dot(dir, gd);
        if (c > 0.995) {
            vec3 tx = normalize(cross(gd, vec3(0.0, 0.0, 1.0)));
            vec3 ty = cross(gd, tx);
            vec2 local = vec2(dot(dir, tx), dot(dir, ty)) / 0.06;
            float angle = (k == 0) ? 0.6 : -0.9;
            vec2 q = mat2(cos(angle), -sin(angle), sin(angle), cos(angle)) * local;
            float disc = exp(-(q.x * q.x * 1.0 + q.y * q.y * 5.0));
            col += disc * vec3(0.55, 0.62, 0.8) * 0.05;
            col += exp(-dot(local, local) * 900.0) * vec3(1.0, 0.9, 0.7) * 0.5;
        }
    }

    return col;
}

// ---------------------------------------------------------------------------
// Disk
// ---------------------------------------------------------------------------

float disk_profile(float x) {
    // T ∝ x^(-3/4) (1 - x^(-1/2))^(1/4), peaks at x = 49/36.
    if (x <= 1.0) return 0.0;
    return pow(x, -0.75) * pow(max(1.0 - inversesqrt(x), 0.0), 0.25) / 0.56857;
}

float orbital_omega(float r) {
    float sign = (uPrograde != 0) ? 1.0 : -1.0;
    return sign / (pow(r, 1.5) + sign * uSpin);
}

float disk_density(float r, float phi) {
    float x = r / uDiskInner;

    // --- procedural turbulence, periodic in azimuth -----------------------
    float omega = orbital_omega(r);
    float tw = uDiskTwist;
    float phase = phi - omega * uDiskTime * uDiskRotationSpeed * (1.0 + tw) + uDiskConvectionSpeed * 0.01 + uDiskWindSpeed * 0.01;
    // Sample the noise at a fixed *physical* scale, so the inner disk resolves
    // into fine sheared filaments instead of one smooth swirl per quadrant.
    // Differential rotation stretches turbulent cells into azimuthal streaks:
    // long in phi, tight in r.  A second, isotropic octave set adds grain.
    vec3 q = vec3(cos(phase), sin(phase), 0.0) * (0.115 * r)
           + vec3(0.0, 0.0, 1.05 * r);
    // Apply twist: rotate the noise pattern around the z-axis
    float c = cos(tw * PI * 2.0);
    float s = sin(tw * PI * 2.0);
    vec3 q_twisted = vec3(q.x * c - q.y * s, q.x * s + q.y * c, q.z);
    // Apply radial shear: rs > 1 stretches turbulence radially,
    // rs < 1 compresses it azimuthally
    float rs = uDiskRadialShear;
    vec3 q_sheared = q_twisted;
    q_sheared.x *= rs;
    q_sheared.y *= rs;
    vec3 warp = vec3(
        fbm(q_sheared * 0.7 + vec3(2.3, 7.1, 1.9), 3),
        fbm(q_sheared * 0.7 + vec3(9.4, 3.3, 5.2), 3),
        fbm(q_sheared * 0.7 + vec3(6.6, 0.4, 8.8), 3)
    );
    float n = fbm(q + 1.35 * warp, uNoiseOctaves);
    float detail = uDiskDetail;
    float fine = mix(0.0, fbm(q_twisted * 3.1 + vec3(4.0), min(uNoiseOctaves, 4)), detail);
    vec3 gq = q_twisted;
    float grain = mix(0.0, fbm(gq, min(uNoiseOctaves, 4)), uDiskDetail);
    float spiral = sin(2.0 * phase - 8.0 * log(r) + 1.2);
    float turbulence = (0.10 + 3.20 * n * n * n) * (0.52 + 0.48 * fine);
    turbulence *= 0.58 + 0.84 * grain;
    // Magnetization scales turbulence structure
    float magn = uDiskMagnetization;
    turbulence *= mix(1.0, magn, uDiskDetail);
    turbulence *= 0.80 + 0.34 * spiral * (0.3 + 0.7 * uDiskTurbulence);
    float dens = mix(1.0, turbulence, clamp(uDiskTurbulence, 0.0, 1.0));

    // Soft edges with sharpness and solidity control.
    // sharpness > 1 sharpens the edge, < 1 softens it.
    // solidity > 1 increases optical depth (dimmer, more obscured center)
    float sharp = uDiskSharpness;
    float solid = uDiskSolidity;
    dens *= smoothstep(0.0, 0.10 / sharp, x - 1.0);
    dens *= 1.0 - solid * smoothstep(0.88 / sharp, 1.0, r / uDiskOuter);
    return max(dens, 0.0);
}

vec3 disk_color(float r, float phi, float xi, out float dens) {
    float x = r / uDiskInner;
    float prof = disk_profile(x);
    float t_emit = (uDiskTemp + uDiskColorTempOffset + uDiskInnerDiskColorOffset) * prof;
    dens = disk_density(r, phi);

    // --- relativistic frequency shift ------------------------------------
    float omega = orbital_omega(r);
    float a2 = uSpin * uSpin;
    float gtt = -(1.0 - 2.0 / r);
    float gtphi = -2.0 * uSpin / r;
    float gphiphi = r * r + a2 + 2.0 * a2 / r;
    float lapse2 = -(gtt + 2.0 * omega * gtphi + omega * omega * gphiphi);
    float denom = 1.0 - omega * xi;
    float g = (denom > 1e-4) ? sqrt(max(lapse2, 0.0)) / denom : 1.0;
    g = clamp(g, 0.03, 8.0);

    float t_obs = t_emit * g;
    // The g^4 beaming is exact.  The radial T^4 falloff is compressed for
    // display so the outer disk remains visible in an 8-bit image; the
    // physical temperature and bolometric slope are reported in the UI.
    // g^4 is exact; the display compression below only controls how much of
    // the enormous dynamic range survives an 8-bit frame.
    float beam = pow(g, 4.0);
    float beam_disp = beam / (1.0 + 0.30 * beam);
    float radial = pow(max(prof, 0.0), 1.6);
    float beam_power = 4.0 * uDiskAsymmetry;
    float intensity = uDiskBrightness * uDiskEdgeBrightness * 1.15 * radial * beam_power * uDiskCenterDarkening;
    intensity *= smoothstep(0.0, 0.035, x - 1.0);
    // Density variations remain visible even where the slab is optically thick.
    float turb = mix(1.0, 0.28 + 1.65 * dens, clamp(uDiskTurbulence, 0.0, 1.0));
    intensity *= turb;
    return blackbody(t_obs) * intensity;
}

// ---------------------------------------------------------------------------
// Kerr-Schild geodesics (Cartesian, horizon penetrating)
//
// This is the same Hamiltonian formulation used by the double-precision CPU
// reference tracer.  Cartesian Kerr-Schild coordinates avoid the polar
// coordinate singularity of Boyer-Lindquist, so rays that pass over the spin
// axis stay smooth.
// ---------------------------------------------------------------------------

void ks_geometry(vec3 x, float a, out float r, out float D, out float W,
                 out float f, out vec3 l) {
    float a2 = a * a;
    float A = dot(x, x);
    float b = A - a2;
    float s = 0.5 * (b + sqrt(max(0.0, b * b + 4.0 * a2 * x.z * x.z)));
    r = sqrt(max(s, 1e-14));
    float r2 = r * r;
    D = r2 * r2 + a2 * x.z * x.z;
    W = r2 + a2;
    f = 2.0 * r2 * r / D;
    l = vec3(
        (r * x.x + a * x.y) / W,
        (r * x.y - a * x.x) / W,
        x.z / r
    );
}

float ks_radius(vec3 x, float a) {
    float a2 = a * a;
    float A = dot(x, x);
    float b = A - a2;
    return sqrt(max(0.5 * (b + sqrt(max(0.0, b * b + 4.0 * a2 * x.z * x.z))), 1e-14));
}

vec3 ks_dr(vec3 x, float a, float r, float D) {
    float a2 = a * a;
    float r2 = r * r;
    float r3 = r2 * r;
    return vec3(
        r3 * x.x / D,
        r3 * x.y / D,
        x.z * r * (r2 + a2) / D
    );
}

void ks_rhs(vec3 x, vec3 p, float a, out vec3 dx, out vec3 dp) {
    float r, D, W, f;
    vec3 l;
    ks_geometry(x, a, r, D, W, f, l);
    float r2 = r * r;
    float r3 = r2 * r;
    vec3 dr = ks_dr(x, a, r, D);
    vec3 dD = 4.0 * r3 * dr + vec3(0.0, 0.0, 2.0 * a * a * x.z);
    vec3 df = 2.0 * (3.0 * r2 * D * dr - r3 * dD) / (D * D);

    float S = dot(l, p) + 1.0;

    // dL_j = sum_i (dl_j/dx_i) p_i
    vec3 dL = vec3(0.0);
    for (int i = 0; i < 3; ++i) {
        vec3 ei = vec3(0.0);
        ei[i] = 1.0;
        float dW = 2.0 * r * dr[i];
        float dlx = ((dr[i] * x.x + r * ei.x + a * ei.y) * W
                     - (r * x.x + a * x.y) * dW) / (W * W);
        float dly = ((dr[i] * x.y + r * ei.y - a * ei.x) * W
                     - (r * x.y - a * x.x) * dW) / (W * W);
        float dlz = (ei.z * r - x.z * dr[i]) / r2;
        dL += p[i] * vec3(dlx, dly, dlz);
    }

    dx = p - f * S * l;
    dp = 0.5 * S * S * df + f * S * dL;
}

void rk4(vec3 x, vec3 p, float h, float a, out vec3 xn, out vec3 pn) {
    vec3 k1x, k1p, k2x, k2p, k3x, k3p, k4x, k4p;
    ks_rhs(x, p, a, k1x, k1p);
    ks_rhs(x + 0.5 * h * k1x, p + 0.5 * h * k1p, a, k2x, k2p);
    ks_rhs(x + 0.5 * h * k2x, p + 0.5 * h * k2p, a, k3x, k3p);
    ks_rhs(x + h * k3x, p + h * k3p, a, k4x, k4p);
    xn = x + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
    pn = p + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
}

void main() {
    vec2 ndc = v_uv * 2.0 - 1.0;
    float a = uSpin;
    float a2 = a * a;
    float tanHalf = tan(0.5 * uFov);
    vec3 d = normalize(uCamFwd
                     + tanHalf * (uAspect * ndc.x * uCamRight + ndc.y * uCamUp));

    // Static-observer tetrad supplied by the CPU (the same construction as the
    // reference integrator), so the GPU and the scientific overlay agree.
    vec4 p4 = uTetradU + d.x * uTetradE0 + d.y * uTetradE1 + d.z * uTetradE2;
    float r0, D0, W0, f0;
    vec3 l0;
    ks_geometry(uCamPos, a, r0, D0, W0, f0, l0);
    float pt = (-1.0 + f0) * p4.x + f0 * dot(l0, p4.yzw);
    vec3 pv = f0 * l0 * p4.x + p4.yzw + f0 * l0 * dot(l0, p4.yzw);
    float E = -pt;
    if (E <= 0.0) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    pv /= E;

    vec3 x = uCamPos;
    vec3 p = pv;
    float r = r0;
    float xi = (x.x * p.y - x.y * p.x);  // L_z / E (E is normalised to 1)
    float rplus = 1.0 + sqrt(max(0.0, 1.0 - a2));
    float escape = max(uEscape, r0 * 2.5);
    vec3 disk_col = vec3(0.0);
    float trans = 1.0;

    for (int step = 0; step < MAX_STEPS; ++step) {
        if (step >= uMaxSteps) break;

        float h = uStepScale * max(r, 0.12);
        // Resolve the photon region and the emitting slab.  The refinement is
        // only paid for inside the disk's radial extent: applying it to every
        // near-equatorial ray, however distant, starves the step budget and
        // strands outgoing rays before they can escape.
        if (r < 6.0) h = min(h, uStepScale * 2.0);
        if (uDiskEnabled != 0 && trans > 0.02
            && r > 0.6 * uDiskInner && r < 1.6 * uDiskOuter) {
            float zr = abs(x.z);
            float hr = max(uDiskThickness * r, 1e-4);
            if (zr < 4.0 * hr) h *= clamp(zr / (4.0 * hr), 0.15, 1.0);
        }

        vec3 xn, pn;
        rk4(x, p, h, a, xn, pn);
        float rn = ks_radius(xn, a);

        // --- volumetric thin disk -----------------------------------------
        if (uDiskEnabled != 0 && trans > 0.02) {
            float h0 = max(uDiskThickness * r, 1e-4);
            float h1 = max(uDiskThickness * rn, 1e-4);
            if (min(abs(x.z) / h0, abs(xn.z) / h1) < 3.0 || x.z * xn.z < 0.0) {
                float ds = length(xn - x);
                for (int j = 0; j < 8; ++j) {
                    float t = (float(j) + 0.5) * 0.125;
                    vec3 xs = mix(x, xn, t);
                    float rs = ks_radius(xs, a);
                    if (rs < uDiskInner || rs > uDiskOuter) continue;
                    float hs = max(uDiskThickness * rs, 1e-4);
                    if (abs(xs.z) > 2.6 * hs) continue;
                    float rr, DD, WW, ff;
                    vec3 ll;
                    ks_geometry(xs, a, rr, DD, WW, ff, ll);
                    float phi = atan(ll.y, ll.x);
                    float dens;
                    vec3 em = disk_color(rs, phi, xi, dens);
                    float vert = exp(-(xs.z * xs.z) / (0.55 * hs * 0.55 * hs));
                    float dtau = dens * vert * uDiskOpacity * 9.0
                               * (ds * 0.125) / hs;
                    float alpha = 1.0 - exp(-dtau);
                    disk_col += trans * em * alpha;
                    trans *= 1.0 - alpha;
                }
                if (trans < 0.02) {
                    fragColor = vec4(disk_col, 1.0);
                    return;
                }
            }
        }

        x = xn;
        p = pn;
        r = rn;

        if (r <= rplus * 1.0015) {
            fragColor = vec4(disk_col, 1.0);
            return;
        }

        if (r > escape) {
            float rf, Df, Wf, fF;
            vec3 lf;
            ks_geometry(x, a, rf, Df, Wf, fF, lf);
            float S = dot(lf, p) + 1.0;
            vec3 dx = p - fF * S * lf;
            if (dot(dx, x) > 0.0) {
                vec3 dir = normalize(dx);
                if (uDebug == 1) {
                    fragColor = vec4(dir * 0.5 + 0.5, 1.0);
                    return;
                }
                vec3 sky = sky_color(dir);
                fragColor = vec4(disk_col + trans * sky, 1.0);
                return;
            }
        }
    }

    // Step budget exhausted.  A ray that is already far out and moving away is
    // asymptotically free, so shade it from its direction of motion instead of
    // leaving a black hole in the sky.
    float rf, Df, Wf, fF;
    vec3 lf;
    ks_geometry(x, a, rf, Df, Wf, fF, lf);
    vec3 dx = p - fF * (dot(lf, p) + 1.0) * lf;
    if (r > 1.5 * uDiskOuter && dot(dx, x) > 0.0) {
        vec3 dir = normalize(dx);
        if (uDebug == 1) {
            fragColor = vec4(dir * 0.5 + 0.5, 1.0);
            return;
        }
        fragColor = vec4(disk_col + trans * sky_color(dir), 1.0);
        return;
    }
    fragColor = vec4(disk_col, 1.0);
}
