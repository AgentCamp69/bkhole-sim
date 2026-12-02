#version 430

// 13-tap downsample (Jimenez / COD-style bloom chain).
uniform sampler2D uTexture;
uniform vec2 uTexel;
uniform int uFirstPass;
uniform float uThreshold;
uniform float uKnee;

in vec2 v_uv;
out vec4 fragColor;

vec3 downsample13(vec2 uv, vec2 texel) {
    vec3 A = texture(uTexture, uv + texel * vec2(-2.0,  2.0)).rgb;
    vec3 B = texture(uTexture, uv + texel * vec2( 0.0,  2.0)).rgb;
    vec3 C = texture(uTexture, uv + texel * vec2( 2.0,  2.0)).rgb;
    vec3 D = texture(uTexture, uv + texel * vec2(-2.0,  0.0)).rgb;
    vec3 E = texture(uTexture, uv).rgb;
    vec3 F = texture(uTexture, uv + texel * vec2( 2.0,  0.0)).rgb;
    vec3 G = texture(uTexture, uv + texel * vec2(-2.0, -2.0)).rgb;
    vec3 H = texture(uTexture, uv + texel * vec2( 0.0, -2.0)).rgb;
    vec3 I = texture(uTexture, uv + texel * vec2( 2.0, -2.0)).rgb;
    vec3 J = texture(uTexture, uv + texel * vec2(-1.0,  1.0)).rgb;
    vec3 K = texture(uTexture, uv + texel * vec2( 1.0,  1.0)).rgb;
    vec3 L = texture(uTexture, uv + texel * vec2(-1.0, -1.0)).rgb;
    vec3 M = texture(uTexture, uv + texel * vec2( 1.0, -1.0)).rgb;

    vec3 result = (J + K + L + M) * 0.125;
    result += (A + C + G + I) * 0.03125;
    result += (B + D + F + H) * 0.0625;
    result += E * 0.125;
    return result;
}

void main() {
    vec3 c = downsample13(v_uv, uTexel);
    if (uFirstPass == 1) {
        // Soft-knee threshold in luminance.
        float lum = max(c.r, max(c.g, c.b));
        float knee = max(uKnee, 1e-4);
        float soft = clamp(lum - uThreshold + knee, 0.0, 2.0 * knee);
        soft = soft * soft / (4.0 * knee);
        float contribution = max(soft, lum - uThreshold) / max(lum, 1e-4);
        c *= contribution;
    }
    fragColor = vec4(max(c, vec3(0.0)), 1.0);
}
