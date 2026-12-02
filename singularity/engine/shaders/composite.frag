#version 430

// HDR composite: exposure, filmic tone mapping, grade, vignette, grain, dither.
uniform sampler2D uHdr;
uniform sampler2D uBloom;
uniform float uExposure;       // in stops
uniform float uBloomIntensity;
uniform float uVignette;
uniform float uGrain;
uniform float uTime;
uniform vec2 uResolution;
uniform float uAspect;

in vec2 v_uv;
out vec4 fragColor;

const mat3 ACES_IN = mat3(
    0.59719, 0.07600, 0.02840,
    0.35458, 0.90834, 0.13383,
    0.04823, 0.01566, 0.83777
);
const mat3 ACES_OUT = mat3(
     1.60475, -0.10208, -0.00327,
    -0.53108,  1.10813, -0.07276,
    -0.07367, -0.00605,  1.07602
);

vec3 rrt_odt(vec3 v) {
    vec3 a = v * (v + 0.0245786) - 0.000090537;
    vec3 b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return a / b;
}

vec3 aces_fitted(vec3 c) {
    c = ACES_IN * c;
    c = rrt_odt(c);
    c = ACES_OUT * c;
    return clamp(c, 0.0, 1.0);
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

void main() {
    vec2 uv = v_uv;
    vec3 hdr = texture(uHdr, uv).rgb;
    vec3 bloom = texture(uBloom, uv).rgb;

    // Slight lateral chromatic aberration, strongest at the frame edge.
    float edge = length((uv - 0.5) * vec2(uAspect, 1.0));
    float ca = 0.00055 * smoothstep(0.35, 0.95, edge);
    if (ca > 0.0) {
        vec2 d = (uv - 0.5) * ca;
        hdr.r = texture(uHdr, uv + d).r;
        hdr.b = texture(uHdr, uv - d).b;
    }

    hdr += bloom * uBloomIntensity;
    hdr *= exp2(uExposure);

    vec3 mapped = aces_fitted(hdr);

    // Restrained filmic grade: cool shadows, warm highlights.
    float luma = dot(mapped, vec3(0.2126, 0.7152, 0.0722));
    vec3 cool = mapped * vec3(0.94, 0.985, 1.06);
    vec3 warm = mapped * vec3(1.04, 1.00, 0.94);
    mapped = mix(cool, warm, smoothstep(0.15, 0.8, luma));
    mapped = mix(vec3(luma), mapped, 1.04);
    mapped = clamp(mapped, 0.0, 1.0);
    mapped = pow(mapped, vec3(1.0 / 2.2));

    // Vignette and a very subtle grain, applied in display space.
    float vig = 1.0 - uVignette * smoothstep(0.35, 0.95, edge);
    mapped *= vig;
    float grain = (hash12(gl_FragCoord.xy + fract(uTime) * 1337.0) - 0.5) * uGrain;
    mapped += grain;

    // 8-bit dithering to keep the dark sky gradients clean.
    float dith = (hash12(gl_FragCoord.xy * 1.37 + 17.0) - 0.5) / 255.0;
    mapped += dith;

    fragColor = vec4(mapped, 1.0);
}
