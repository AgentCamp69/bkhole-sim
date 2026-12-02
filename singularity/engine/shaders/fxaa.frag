#version 430

// Compact FXAA-style edge antialiasing for the final LDR image.
uniform sampler2D uTexture;
uniform vec2 uTexel;

in vec2 v_uv;
out vec4 fragColor;

float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

void main() {
    vec3 rgbM = texture(uTexture, v_uv).rgb;
    vec3 rgbNW = texture(uTexture, v_uv + vec2(-1.0, -1.0) * uTexel).rgb;
    vec3 rgbNE = texture(uTexture, v_uv + vec2( 1.0, -1.0) * uTexel).rgb;
    vec3 rgbSW = texture(uTexture, v_uv + vec2(-1.0,  1.0) * uTexel).rgb;
    vec3 rgbSE = texture(uTexture, v_uv + vec2( 1.0,  1.0) * uTexel).rgb;

    float lM = luma(rgbM);
    float lNW = luma(rgbNW);
    float lNE = luma(rgbNE);
    float lSW = luma(rgbSW);
    float lSE = luma(rgbSE);
    float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
    float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
    if (lMax - lMin < max(0.025, lMax * 0.12)) {
        fragColor = vec4(rgbM, 1.0);
        return;
    }

    vec2 dir = vec2(
        -((lNW + lNE) - (lSW + lSE)),
         ((lNW + lSW) - (lNE + lSE))
    );
    float reduce = max((lNW + lNE + lSW + lSE) * 0.03125, 1.0 / 128.0);
    float rcpMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
    dir = clamp(dir * rcpMin, vec2(-8.0), vec2(8.0)) * uTexel;

    vec3 rgbA = 0.5 * (
        texture(uTexture, v_uv + dir * (1.0 / 3.0 - 0.5)).rgb +
        texture(uTexture, v_uv + dir * (2.0 / 3.0 - 0.5)).rgb
    );
    vec3 rgbB = rgbA * 0.5 + 0.25 * (
        texture(uTexture, v_uv + dir * -0.5).rgb +
        texture(uTexture, v_uv + dir *  0.5).rgb
    );
    float lB = luma(rgbB);
    fragColor = vec4((lB < lMin || lB > lMax) ? rgbA : rgbB, 1.0);
}
