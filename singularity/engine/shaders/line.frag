#version 430

in vec3 v_color;
in float v_point;
out vec4 fragColor;

void main() {
    if (v_point > 0.5) {
        vec2 d = gl_PointCoord - 0.5;
        float r = length(d);
        if (r > 0.5) discard;
        fragColor = vec4(v_color, smoothstep(0.5, 0.1, r));
    } else {
        fragColor = vec4(v_color, 1.0);
    }
}
