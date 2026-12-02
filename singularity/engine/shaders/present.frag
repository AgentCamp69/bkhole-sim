#version 430

// Final presentation pass: downsample supersampled frames and optionally apply
// a compact FXAA.  The composite pass has already tone-mapped to display space.
uniform sampler2D uTexture;
uniform vec2 uSrcTexel;    // 1 / source resolution
uniform vec2 uDstTexel;    // 1 / target resolution
uniform int uUseFxaa;
uniform int uBoxFilter;

in vec2 v_uv;
out vec4 fragColor;

float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

vec3 box_sample(vec2 uv) {
    // 12-tap rotated-grid downsample; adequate for up to 2x supersampling.
    vec3 c = texture(uTexture, uv).rgb * 0.16;
    c += texture(uTexture, uv + vec2(-0.75, -0.25) * uSrcTexel).rgb * 0.08;
    c += texture(uTexture, uv + vec2( 0.25, -0.75) * uSrcTexel).rgb * 0.08;
    c += texture(uTexture, uv + vec2( 0.75,  0.25) * uSrcTexel).rgb * 0.08;
    c += texture(uTexture, uv + vec2(-0.25,  0.75) * uSrcTexel).rgb * 0.08;
    c += texture(uTexture, uv + vec2(-1.75,  0.35) * uSrcTexel).rgb * 0.06;
    c += texture(uTexture, uv + vec2( 1.75, -0.35) * uSrcTexel).rgb * 0.06;
    c += texture(uTexture, uv + vec2(-0.35, -1.75) * uSrcTexel).rgb * 0.06;
    c += texture(uTexture, uv + vec2( 0.35,  1.75) * uSrcTexel).rgb * 0.06;
    c += texture(uTexture, uv + vec2(-1.25,  1.25) * uSrcTexel).rgb * 0.05;
    c += texture(uTexture, uv + vec2( 1.25, -1.25) * uSrcTexel).rgb * 0.05;
    c += texture(uTexture, uv + vec2( 1.25,  1.25) * uSrcTexel).rgb * 0.05;
    c += texture(uTexture, uv + vec2(-1.25, -1.25) * uSrcTexel).rgb * 0.05;
    return c;
}

vec3 fxaa(vec2 uv) {
    vec3 rgbM = texture(uTexture, uv).rgb;
    vec3 rgbNW = texture(uTexture, uv + vec2(-1.0, -1.0) * uSrcTexel).rgb;
    vec3 rgbNE = texture(uTexture, uv + vec2( 1.0, -1.0) * uSrcTexel).rgb;
    vec3 rgbSW = texture(uTexture, uv + vec2(-1.0,  1.0) * uSrcTexel).rgb;
    vec3 rgbSE = texture(uTexture, uv + vec2( 1.0,  1.0) * uSrcTexel).rgb;

    float lM = luma(rgbM);
    float lNW = luma(rgbNW);
    float lNE = luma(rgbNE);
    float lSW = luma(rgbSW);
    float lSE = luma(rgbSE);
    float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
    float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
    if (lMax - lMin < max(0.02, lMax * 0.10)) {
        return rgbM;
    }

    vec2 dir = vec2(
        -((lNW + lNE) - (lSW + lSE)),
         ((lNW + lSW) - (lNE + lSE))
    );
    float reduce = max((lNW + lNE + lSW + lSE) * 0.03125, 1.0 / 128.0);
    float rcpMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
    dir = clamp(dir * rcpMin, vec2(-8.0), vec2(8.0)) * uSrcTexel;

    vec3 rgbA = 0.5 * (
        texture(uTexture, uv + dir * (1.0 / 3.0 - 0.5)).rgb +
        texture(uTexture, uv + dir * (2.0 / 3.0 - 0.5)).rgb
    );
    vec3 rgbB = rgbA * 0.5 + 0.25 * (
        texture(uTexture, uv - dir * 0.5).rgb +
        texture(uTexture, uv + dir * 0.5).rgb
    );
    float lB = luma(rgbB);
    return (lB < lMin || lB > lMax) ? rgbA : rgbB;
}

void main() {
    vec3 col;
    if (uBoxFilter != 0) {
        col = box_sample(v_uv);
    } else if (uUseFxaa != 0) {
        col = fxaa(v_uv);
    } else {
        col = texture(uTexture, v_uv).rgb;
    }
    fragColor = vec4(col, 1.0);
}
