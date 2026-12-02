#version 430

in vec3 in_pos;
in vec3 in_color;
uniform mat4 uViewProj;
uniform float uPoint;   // 0 for lines, 1 for points (fattened in fragment shader)

out vec3 v_color;
out float v_point;

void main() {
    v_color = in_color;
    v_point = uPoint;
    gl_Position = uViewProj * vec4(in_pos, 1.0);
    gl_PointSize = 7.0;
}
