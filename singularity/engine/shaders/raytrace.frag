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
uniform vec3  uCamera;        // r, theta, phi (BL)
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
uniform int   uPrograde;
uniform int   uNoiseOctaves;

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

vec2 cube_uv(vec3 d) {
    vec3 a = abs(d);
    if (a.x >= a.y && a.x >= a.z) {
        return vec2(d.z, d.y) / a.x;
    } else if (a.y >= a.z) {
        return vec2(d.x, d.z) / a.y;
    }
    return vec2(d.x, d.y) / a.z;
}

float star_layer(vec3 dir, float grid, float seed, float density, out vec3 tint) {
    vec2 uv = cube_uv(dir) * 0.5 + 0.5;
    vec2 gp = uv * grid;
    vec2 id = floor(gp);
    vec2 f = fract(gp);
    float h = hash21(id + seed);
    if (h > density) {
        tint = vec3(0.0);
        return 0.0;
    }
    vec2 sp = vec2(hash21(id + seed + 13.41), hash21(id + seed + 71.23));
    float d = length(f - sp);
    float mag = pow(hash21(id + seed + 3.77), 7.0);
    float size = 0.012 + 0.022 * mag;
    float core = exp(-d * d / (size * size) * 2.2);
    float halo = exp(-d / (size * 3.5)) * 0.035;
    float temp = mix(2900.0, 16000.0, pow(hash21(id + seed + 9.13), 2.2));
    tint = blackbody(temp);
    return (core + halo) * (0.05 + 3.4 * mag);
}

vec3 sky_color(vec3 dir) {
    if (uSkyEnabled == 0) {
        return vec3(0.0);
    }

    // Deep background with a faint blue gradient.
    vec3 col = mix(vec3(0.0012, 0.0016, 0.0032), vec3(0.0006, 0.0008, 0.0018),
                   smoothstep(-0.3, 0.9, dir.z));

    // Stars: a bright layer and a dense faint layer.
    vec3 tint;
    float s1 = star_layer(dir, 38.0, 11.0, 0.34 * uStarDensity, tint);
    col += tint * s1 * 3.0 * uStarBrightness;
    float s2 = star_layer(dir, 104.0, 47.0, 0.28 * uStarDensity, tint);
    col += tint * s2 * 1.1 * uStarBrightness;

    // Milky-Way-like band.
    vec3 band_n = normalize(vec3(0.26, -0.58, 0.77));
    float band = exp(-pow(dot(dir, band_n) / 0.24, 2.0));
    vec3 band_q = dir * 2.6 + vec3(7.3, 1.1, 3.9);
    float cloud = fbm(band_q, min(uNoiseOctaves, 5));
    float dust = smoothstep(0.42, 0.78, fbm(dir * 6.5 + vec3(2.0, 8.0, 5.0), 4));
    vec3 core_dir = normalize(vec3(-0.35, -0.75, 0.55));
    float core = pow(max(dot(dir, core_dir), 0.0), 18.0);
    vec3 band_col = mix(vec3(0.30, 0.44, 0.78), vec3(1.0, 0.72, 0.42), 0.45 + 0.55 * core);
    col += band * (0.010 + 0.055 * cloud * cloud) * band_col
         * uMilkyWay * (1.0 - 0.65 * dust) * 1.8;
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
    float phase = phi - omega * uDiskTime;
    vec3 q = vec3(cos(phase), sin(phase), 0.42 * log(r)) * 7.0;
    vec3 warp = vec3(
        fbm(q * 0.7 + vec3(2.3, 7.1, 1.9), 3),
        fbm(q * 0.7 + vec3(9.4, 3.3, 5.2), 3),
        fbm(q * 0.7 + vec3(6.6, 0.4, 8.8), 3)
    );
    float n = fbm(q + 1.35 * warp, uNoiseOctaves);
    float fine = fbm(q * 3.1 + vec3(4.0), min(uNoiseOctaves, 4));
    float spiral = sin(2.0 * phase - 8.0 * log(r) + 1.2);
    float turbulence = (0.12 + 2.10 * n * n) * (0.66 + 0.34 * fine);
    turbulence *= 0.80 + 0.34 * spiral * (0.3 + 0.7 * uDiskTurbulence);
    float dens = mix(1.0, turbulence, clamp(uDiskTurbulence, 0.0, 1.0));

    // Soft edges.
    dens *= smoothstep(0.0, 0.10, x - 1.0);
    dens *= 1.0 - smoothstep(0.88, 1.0, r / uDiskOuter);
    return max(dens, 0.0);
}

vec3 disk_color(float r, float phi, float xi, out float dens) {
    float x = r / uDiskInner;
    float prof = disk_profile(x);
    float t_emit = uDiskTemp * prof;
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
    float beam_disp = beam / (1.0 + 0.018 * beam);
    float radial = pow(max(prof, 0.0), 1.6);
    float intensity = uDiskBrightness * 3.2 * radial * beam_disp;
    intensity *= smoothstep(0.0, 0.035, x - 1.0);
    // Density variations remain visible even where the slab is optically thick.
    intensity *= mix(1.0, 0.45 + 1.0 * dens, clamp(uDiskTurbulence, 0.0, 1.0));
    return blackbody(t_obs) * intensity;
}

// ---------------------------------------------------------------------------
// Geodesic integration
// ---------------------------------------------------------------------------

struct Constants {
    float E;
    float L;
    float Q;
    float a2;
    float r;
    float th;
    float ph;
    float sr;
    float sth;
    float E2;
};

float radial_potential(float r, float E, float L, float Q, float a2) {
    float delta = r * r - 2.0 * r + a2;
    float A = E * (r * r + a2) - uSpin * L;
    float B = (L - uSpin * E) * (L - uSpin * E) + Q;
    return A * A - delta * B;
}

float polar_potential(float th, float E, float L, float Q, float a2) {
    float st = sin(th);
    float ct = cos(th);
    float Ls = L / max(st, 1e-4);
    return Q + ct * ct * (a2 * E * E - Ls * Ls);
}

// Roots of Theta(theta) = 0 in u = cos^2(theta).  The allowed polar range
// lies between them; a null ray reflects at each turning point.
vec2 polar_turns(float E, float L, float Q, float a2) {
    float A = -a2 * E * E;
    float B = a2 * E * E - Q - L * L;
    float C = Q;
    if (abs(A) < 1e-7) {
        return vec2(clamp(C / max(Q + L * L, 1e-9), 0.0, 1.0), -1.0);
    }
    float disc = B * B - 4.0 * A * C;
    if (disc < 0.0) return vec2(-1.0);
    float s = sqrt(disc);
    return vec2((-B + s) / (2.0 * A), (-B - s) / (2.0 * A));
}

vec3 geodesic_deriv(vec3 y, float E, float L, float Q, float a2) {
    float r = y.x;
    float th = y.y;
    float st = sin(th);
    float sigma = r * r + a2 * cos(th) * cos(th);
    float delta = r * r - 2.0 * r + a2;
    float R = radial_potential(r, E, L, Q, a2);
    float T = polar_potential(th, E, L, Q, a2);
    float dr = sqrt(max(R, 0.0)) / sigma;
    float dth = sqrt(max(T, 0.0)) / sigma;
    float dph = (L / max(st * st, 1e-6) - uSpin * E
               + uSpin * ((r * r + a2) * E - uSpin * L) / max(delta, 1e-8)) / sigma;
    return vec3(dr, dth, dph);
}

void main() {
    vec2 ndc = v_uv * 2.0 - 1.0;
    float camR = uCamera.x;
    float camTh = uCamera.y;
    float camPh = uCamera.z;
    float st0 = sin(camTh);
    float ct0 = cos(camTh);

    // Camera local frame: forward points at the hole; screen-right is +φ and
    // screen-up is north (−θ).
    vec3 fwd = normalize(vec3(-1.0, -tan(uAim.y), tan(uAim.x)));
    vec3 right = normalize(vec3(fwd.z, 0.0, -fwd.x));
    vec3 up = cross(right, fwd);
    float tanHalf = tan(0.5 * uFov);
    vec3 dloc = normalize(fwd + tanHalf * (uAspect * ndc.x * right + ndc.y * up));

    // Static-observer tetrad (BL coordinates).
    float a = uSpin;
    float a2 = a * a;
    float sigma0 = camR * camR + a2 * ct0 * ct0;
    float delta0 = camR * camR - 2.0 * camR + a2;
    float gtt = -(1.0 - 2.0 * camR / sigma0);
    float gtphi = -2.0 * a * camR * st0 * st0 / sigma0;
    float gphiphi = (camR * camR + a2 + 2.0 * a2 * camR * st0 * st0 / sigma0)
                  * st0 * st0;

    float ut = 1.0 / sqrt(max(-gtt, 1e-6));
    float er = sqrt(max(delta0, 1e-6) / sigma0);
    float eth = 1.0 / sqrt(sigma0);
    float bph = 1.0 / sqrt(max(gphiphi - gtphi * gtphi / gtt, 1e-6));
    float aph = -bph * gtphi / gtt;

    float pt = ut + aph * dloc.z;
    float pr = er * dloc.x;
    float pth = eth * dloc.y;
    float pph = bph * dloc.z;

    float p_t = gtt * pt + gtphi * pph;
    float p_ph = gtphi * pt + gphiphi * pph;
    float p_th = sigma0 * pth;

    float E = -p_t;
    float L = p_ph;
    float Q = p_th * p_th + ct0 * ct0 * (L * L / max(st0 * st0, 1e-6) - a2 * E * E);

    float sr = (pr >= 0.0) ? 1.0 : -1.0;
    float sth = (pth >= 0.0) ? 1.0 : -1.0;

    Constants C;
    C.E = E; C.L = L; C.Q = Q; C.a2 = a2;
    C.r = camR; C.th = camTh; C.ph = camPh;
    C.sr = sr; C.sth = sth; C.E2 = E * E;

    float r = camR;
    float th = camTh;
    float ph = camPh;
    vec3 disk_col = vec3(0.0);
    float trans = 1.0;
    float escape = max(uEscape, camR * 2.5);

    for (int step = 0; step < MAX_STEPS; ++step) {
        if (step >= uMaxSteps) break;

        float st = sin(th);
        float ct = cos(th);
        float sigma = r * r + a2 * ct * ct;
        float delta = r * r - 2.0 * r + a2;

        float R = radial_potential(r, E, L, Q, a2);
        float T = polar_potential(th, E, L, Q, a2);
        if (R < 0.0) { sr = -sr; R = 0.0; }
        if (T < 0.0) {
            // We stepped across a polar turning point.  Snap back to the
            // nearest root and reverse; simply flipping the sign here would
            // leave the ray stuck where sqrt(Theta) = 0.
            vec2 tu = polar_turns(E, L, Q, a2);
            float u = ct * ct;
            float best = -1.0;
            if (tu.x >= 0.0 && tu.x <= 1.0) best = tu.x;
            if (tu.y >= 0.0 && tu.y <= 1.0
                && (best < 0.0 || abs(tu.y - u) < abs(best - u))) best = tu.y;
            if (best >= 0.0) {
                float tt = acos(clamp(sqrt(best), 0.0, 1.0));
                if (th > HALF_PI) tt = PI - tt;
                th = tt + (th < HALF_PI ? 0.002 : -0.002);
                sth = (th < HALF_PI) ? 1.0 : -1.0;
                ct = cos(th);
                T = 0.0;
            } else if (th < HALF_PI) {
                // No turning point before the pole: pass through it.
                th = 0.002;
                ph += PI;
                sth = 1.0;
                ct = cos(th);
                T = 0.0;
            } else {
                th = PI - 0.002;
                ph += PI;
                sth = -1.0;
                ct = cos(th);
                T = 0.0;
            }
        }

        float h = uStepScale * max(r, 0.08);
        // Resolve the emitting slab: near the plane the vertical scale height
        // is much smaller than r, so the radial step alone is too coarse.
        if (uDiskEnabled != 0) {
            float zr = abs(ct) * r;
            float hr = max(uDiskThickness * r, 1e-4);
            if (zr < 4.0 * hr) h *= clamp(zr / (4.0 * hr), 0.12, 1.0);
        }

        vec3 y = vec3(r, th, ph);
        vec3 k1 = geodesic_deriv(y, E, L, Q, a2);
        k1.x *= sr;
        k1.y *= sth;

        vec3 y2 = y + 0.5 * h * k1;
        vec3 k2 = geodesic_deriv(y2, E, L, Q, a2);
        k2.x *= sr;
        k2.y *= sth;

        vec3 y3 = y + 0.5 * h * k2;
        vec3 k3 = geodesic_deriv(y3, E, L, Q, a2);
        k3.x *= sr;
        k3.y *= sth;

        vec3 y4 = y + h * k3;
        vec3 k4 = geodesic_deriv(y4, E, L, Q, a2);
        k4.x *= sr;
        k4.y *= sth;

        vec3 yn = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        float rn = yn.x;
        float thn = yn.y;
        float phn = yn.z;
        bool bounced = false;

        // --- volumetric thin disk -------------------------------------------
        // The disk is an optically thick, geometrically thin slab with a
        // Gaussian vertical profile.  Integrating the slab (rather than
        // stopping on z = 0) softens the silhouette and lets the near surface
        // rise above the shadow, as a real thin disk does.
        if (uDiskEnabled != 0 && trans > 0.02) {
            float z0 = r * cos(th);
            float z1 = rn * cos(thn);
            float h0 = max(uDiskThickness * r, 1e-4);
            float h1 = max(uDiskThickness * rn, 1e-4);
            if (min(abs(z0) / h0, abs(z1) / h1) < 3.0 || z0 * z1 < 0.0) {
                float rm = 0.5 * (r + rn);
                float thm = 0.5 * (th + thn);
                float ds = sqrt((rn - r) * (rn - r)
                              + rm * rm * (thn - th) * (thn - th)
                              + rm * rm * sin(thm) * sin(thm)
                                * (phn - ph) * (phn - ph));
                float xi = L / E;
                for (int j = 0; j < 8; ++j) {
                    float t = (float(j) + 0.5) * 0.125;
                    float rs = mix(r, rn, t);
                    float ths = mix(th, thn, t);
                    float phs = mix(ph, phn, t);
                    if (rs < uDiskInner || rs > uDiskOuter) continue;
                    float hs = max(uDiskThickness * rs, 1e-4);
                    float zs = rs * cos(ths);
                    if (abs(zs) > 2.6 * hs) continue;
                    float dens;
                    vec3 em = disk_color(rs, phs, xi, dens);
                    float vert = exp(-(zs * zs) / (0.55 * hs * 0.55 * hs));
                    float dtau = dens * vert * uDiskOpacity * 9.0
                               * (ds * 0.125) / hs;
                    float a = 1.0 - exp(-dtau);
                    disk_col += trans * em * a;
                    trans *= 1.0 - a;
                }
                if (trans < 0.02) {
                    fragColor = vec4(disk_col, 1.0);
                    return;
                }
            }
        }

        // Polar reflection (θ stays in [0, π]); crossing a pole flips φ by π.
        if (thn < 0.0) {
            thn = -thn;
            phn += PI;
            sth = -sth;
            bounced = true;
        } else if (thn > PI) {
            thn = 2.0 * PI - thn;
            phn += PI;
            sth = -sth;
            bounced = true;
        }
        if (rn < 0.0) {
            rn = 0.02;
            sr = 1.0;
            bounced = true;
        }

        // Radial turning point: clamp and flip.
        float Rn = radial_potential(rn, E, L, Q, a2);
        if (Rn < 0.0) {
            rn = r;
            sr = -sr;
            bounced = true;
        }

        r = rn;
        th = thn;
        ph = phn;

        // Horizon capture.
        float rplus = 1.0 + sqrt(max(0.0, 1.0 - a2));
        if (r <= rplus * 1.0015) {
            fragColor = vec4(disk_col, 1.0);
            return;
        }

        // Escape: only if moving outward.
        if (r > escape) {
            float stn = sin(th);
            float ctn = cos(th);
            float sig = r * r + a2 * ctn * ctn;
            float R2 = radial_potential(r, E, L, Q, a2);
            float T2 = polar_potential(th, E, L, Q, a2);
            float drdl = sr * sqrt(max(R2, 0.0)) / sig;
            if (drdl > 0.0) {
                float dthdl = sth * sqrt(max(T2, 0.0)) / sig;
                float dphdl = (L / max(stn * stn, 1e-6) - a * E
                             + a * ((r * r + a2) * E - a * L) / max(r * r - 2.0 * r + a2, 1e-8)) / sig;
                vec3 e_r = vec3(stn * cos(ph), stn * sin(ph), ctn);
                vec3 e_th = vec3(ctn * cos(ph), ctn * sin(ph), -stn);
                vec3 e_ph = vec3(-sin(ph), cos(ph), 0.0);
                vec3 dir = normalize(drdl * e_r + r * dthdl * e_th + r * stn * dphdl * e_ph);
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

    // Budget exhausted: only a vanishing neighbourhood of the critical curve.
    fragColor = vec4(disk_col, 1.0);
}
