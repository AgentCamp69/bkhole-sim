#version 430

// 9-tap tent upsample.  Drawn additively into the next larger mip.
uniform sampler2D uTexture;
uniform vec2 uTexel;

in vec2 v_uv;
out vec4 fragColor;

void main() {
    vec3 sum = vec3(0.0);
    sum += texture(uTexture, v_uv + uTexel * vec2(-1.0, -1.0)).rgb;
    sum += texture(uTexture, v_uv + uTexel * vec2( 0.0, -1.0)).rgb * 2.0;
    sum += texture(uTexture, v_uv + uTexel * vec2( 1.0, -1.0)).rgb;
    sum += texture(uTexture, v_uv + uTexel * vec2(-1.0,  0.0)).rgb * 2.0;
    sum += texture(uTexture, v_uv).rgb * 4.0;
    sum += texture(uTexture, v_uv + uTexel * vec2( 1.0,  0.0)).rgb * 2.0;
    sum += texture(uTexture, v_uv + uTexel * vec2(-1.0,  1.0)).rgb;
    sum += texture(uTexture, v_uv + uTexel * vec2( 0.0,  1.0)).rgb * 2.0;
    sum += texture(uTexture, v_uv + uTexel * vec2( 1.0,  1.0)).rgb;
    fragColor = vec4(sum / 16.0, 1.0);
}
