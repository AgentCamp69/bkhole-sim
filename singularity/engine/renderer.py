"""GPU renderer: geodesic pass, HDR bloom chain, tone mapping and presentation.

The renderer owns no window.  It can draw into any moderngl framebuffer, which
lets the same code serve the Qt viewport and the offline still renderer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import moderngl
import numpy as np

from ..config import SimulationConfig
from .camera import OrbitCamera
from ..physics.geodesics import static_tetrad
from .sky import generate_star_texture

SHADER_DIR = Path(__file__).resolve().parent / "shaders"


@dataclass
class RenderStats:
    width: int = 0
    height: int = 0
    render_width: int = 0
    render_height: int = 0
    frame_ms: float = 0.0
    steps: int = 0
    quality: str = "high"
    bloom_levels: int = 0


class RenderTargets:
    """All GPU targets for one viewport size."""

    def __init__(
        self,
        ctx: moderngl.Context,
        width: int,
        height: int,
        quality_scale: float,
        bloom_levels: int,
    ) -> None:
        self.ctx = ctx
        self.width = width
        self.height = height
        self.render_width = max(64, round(width * quality_scale))
        self.render_height = max(64, round(height * quality_scale))
        rw, rh = self.render_width, self.render_height

        self.hdr_tex = ctx.texture((rw, rh), 4, dtype="f2")
        self.hdr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hdr_tex.repeat_x = False
        self.hdr_tex.repeat_y = False
        self.hdr_fbo = ctx.framebuffer(color_attachments=[self.hdr_tex])

        self.bloom_texs: list[moderngl.Texture] = []
        self.bloom_fbos: list[moderngl.Framebuffer] = []
        self.bloom_sizes: list[tuple[int, int]] = []
        w, h = rw, rh
        for _ in range(bloom_levels):
            w = max(2, w // 2)
            h = max(2, h // 2)
            tex = ctx.texture((w, h), 4, dtype="f2")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            fbo = ctx.framebuffer(color_attachments=[tex])
            self.bloom_texs.append(tex)
            self.bloom_fbos.append(fbo)
            self.bloom_sizes.append((w, h))
            if w <= 4 or h <= 4:
                break

        self.ldr_tex = ctx.texture((rw, rh), 4)
        self.ldr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.ldr_tex.repeat_x = False
        self.ldr_tex.repeat_y = False
        self.ldr_fbo = ctx.framebuffer(color_attachments=[self.ldr_tex])

    @property
    def bloom_level_count(self) -> int:
        return len(self.bloom_fbos)

    def release(self) -> None:
        for fbo in [self.hdr_fbo, self.ldr_fbo, *self.bloom_fbos]:
            fbo.release()
        for tex in [self.hdr_tex, self.ldr_tex, *self.bloom_texs]:
            tex.release()


class Renderer:
    """Full-screen geodesic renderer with a bloom + ACES post chain."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.prog_ray = self._program("fullscreen.vert", "raytrace.frag")
        self.prog_down = self._program("fullscreen.vert", "bloom_down.frag")
        self.prog_up = self._program("fullscreen.vert", "bloom_up.frag")
        self.prog_composite = self._program("fullscreen.vert", "composite.frag")
        self.prog_present = self._program("fullscreen.vert", "present.frag")

        vertices = np.array(
            [
                -1.0, -1.0,
                1.0, -1.0,
                -1.0, 1.0,
                -1.0, 1.0,
                1.0, -1.0,
                1.0, 1.0,
            ],
            dtype="f4",
        )
        self.vbo = ctx.buffer(vertices.tobytes())
        self.vaos = {
            "ray": ctx.vertex_array(self.prog_ray, [(self.vbo, "2f", "in_pos")]),
            "down": ctx.vertex_array(self.prog_down, [(self.vbo, "2f", "in_pos")]),
            "up": ctx.vertex_array(self.prog_up, [(self.vbo, "2f", "in_pos")]),
            "composite": ctx.vertex_array(self.prog_composite, [(self.vbo, "2f", "in_pos")]),
            "present": ctx.vertex_array(self.prog_present, [(self.vbo, "2f", "in_pos")]),
        }

        self.star_tex = self._build_star_texture()
        self.targets: RenderTargets | None = None
        self.last_stats = RenderStats()
        self.frame_index = 0

        # State that is set once; everything is a full-screen triangle/quad.
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        ctx.disable(moderngl.BLEND)

    def _build_star_texture(self) -> moderngl.Texture:
        stars = generate_star_texture()
        height, width, _ = stars.shape
        rgba = np.ones((height, width, 4), dtype=np.float16)
        rgba[:, :, :3] = stars.astype(np.float16)
        texture = self.ctx.texture((width, height), 4, rgba.tobytes(), dtype="f2")
        texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
        texture.repeat_x = True
        texture.repeat_y = False
        return texture

    # -- setup ---------------------------------------------------------------

    def _program(self, vertex: str, fragment: str) -> moderngl.Program:
        vs = (SHADER_DIR / vertex).read_text(encoding="utf-8")
        fs = (SHADER_DIR / fragment).read_text(encoding="utf-8")
        try:
            return self.ctx.program(vertex_shader=vs, fragment_shader=fs)
        except Exception as exc:  # pragma: no cover - depends on driver
            raise RuntimeError(
                f"failed to compile {vertex} + {fragment}:\n{exc}"
            ) from exc

    def _uniform(self, prog: moderngl.Program, name: str, value) -> None:
        try:
            member = prog[name]
        except KeyError:
            return
        member.value = value

    def _ensure_targets(self, width: int, height: int, config: SimulationConfig) -> RenderTargets:
        quality = config.quality
        scale = quality.effective_scale
        levels = quality.bloom_levels
        t = self.targets
        if t is not None and (
            t.width == width
            and t.height == height
            and t.render_width == max(64, round(width * scale))
            and t.bloom_level_count == levels
        ):
            return t
        if t is not None:
            t.release()
        self.targets = RenderTargets(self.ctx, width, height, scale, levels)
        return self.targets

    def release(self) -> None:
        if self.targets is not None:
            self.targets.release()
            self.targets = None
        self.star_tex.release()
        for vao in self.vaos.values():
            vao.release()
        self.vbo.release()
        for prog in (
            self.prog_ray,
            self.prog_down,
            self.prog_up,
            self.prog_composite,
            self.prog_present,
        ):
            prog.release()

    # -- rendering -----------------------------------------------------------

    def render(
        self,
        config: SimulationConfig,
        camera: OrbitCamera,
        width: int,
        height: int,
        wall_time: float = 0.0,
        disk_time: float = 0.0,
        target: moderngl.Framebuffer | None = None,
    ) -> RenderStats:
        """Render one frame into ``target`` (default: the context screen)."""
        width = max(2, int(width))
        height = max(2, int(height))
        ctx = self.ctx
        started = time.perf_counter()
        quality = config.quality
        t = self._ensure_targets(width, height, config)
        rw, rh = t.render_width, t.render_height

        # --- ray tracing ----------------------------------------------------
        t.hdr_fbo.use()
        ctx.viewport = (0, 0, rw, rh)
        ctx.clear(0.0, 0.0, 0.0, 1.0)

        p = self.prog_ray
        self._uniform(p, "uResolution", (float(rw), float(rh)))
        self._uniform(p, "uTime", float(wall_time))
        self._uniform(p, "uSpin", float(config.spin))
        self._uniform(p, "uMaxSteps", int(quality.max_steps))
        self._uniform(p, "uStepScale", float(quality.step_scale))
        self._uniform(p, "uEscape", float(quality.escape_radius))
        position = camera.world_position(config.spin)
        forward, right, up = camera.ray_frame()
        tetrad_u, tetrad_e = static_tetrad(position, config.spin)
        self._uniform(p, "uCamPos", tuple(float(v) for v in position))
        self._uniform(p, "uCamFwd", tuple(float(v) for v in forward))
        self._uniform(p, "uCamRight", tuple(float(v) for v in right))
        self._uniform(p, "uCamUp", tuple(float(v) for v in up))
        self._uniform(p, "uTetradU", tuple(float(v) for v in tetrad_u))
        self._uniform(p, "uTetradE0", tuple(float(v) for v in tetrad_e[0]))
        self._uniform(p, "uTetradE1", tuple(float(v) for v in tetrad_e[1]))
        self._uniform(p, "uTetradE2", tuple(float(v) for v in tetrad_e[2]))
        self._uniform(p, "uFov", float(np.radians(config.camera.fov)))
        self._uniform(p, "uAspect", float(rw / rh))

        disk = config.disk
        inner = max(1.01, float(config.disk_inner))
        outer = max(inner * 1.05, float(disk.outer_radius))
        self._uniform(p, "uDiskEnabled", 1 if disk.enabled else 0)
        self._uniform(p, "uDiskInner", inner)
        self._uniform(p, "uDiskOuter", outer)
        self._uniform(p, "uDiskTemp", float(disk.temperature))
        self._uniform(p, "uDiskBrightness", float(disk.brightness))
        self._uniform(p, "uDiskTurbulence", float(disk.turbulence))
        self._uniform(p, "uDiskOpacity", float(disk.opacity))
        self._uniform(p, "uDiskGlow", float(disk.glow))
        self._uniform(p, "uDiskThickness", float(disk.thickness))
        self._uniform(p, "uDiskTime", float(disk_time))
        self._uniform(p, "uPrograde", 1 if disk.prograde else 0)
        self._uniform(p, "uNoiseOctaves", int(quality.noise_octaves))
        self._uniform(p, "uDiskTwist", float(disk.twist))
        self._uniform(p, "uDiskDetail", float(disk.detail))
        self._uniform(p, "uDiskSharpness", float(disk.sharpness))
        self._uniform(p, "uDiskRotationSpeed", float(disk.rotation_speed))
        self._uniform(p, "uDiskAsymmetry", float(disk.asymmetry))
        self._uniform(p, "uDiskRadialShear", float(disk.radial_shear))
        self._uniform(p, "uDiskConvectionSpeed", float(disk.convection_speed))
        self._uniform(p, "uDiskMagnetization", float(disk.magnetization))
        self._uniform(p, "uDiskFrameDragging", float(disk.frame_dragging))
        self._uniform(p, "uDiskColorTempOffset", float(disk.color_temperature_offset))
        self._uniform(p, "uDiskWindSpeed", float(disk.wind_speed))
        self._uniform(p, "uDiskJetCollimation", float(disk.jet_collimation))
        self._uniform(p, "uDiskInnerDiskColorOffset", float(disk.inner_disk_color_offset))
        self._uniform(p, "uDiskSolidity", float(disk.solidity))
        self._uniform(p, "uDiskEdgeBrightness", float(disk.edge_brightness))
        self._uniform(p, "uDiskCenterDarkening", float(disk.center_darkening))
        self._uniform(p, "uDiskSpiralArm", float(disk.spiral_arm))

        sky = config.sky
        self._uniform(p, "uSkyEnabled", 1 if sky.enabled else 0)
        self.star_tex.use(2)
        self._uniform(p, "uStarTex", 2)
        self._uniform(p, "uStarDensity", float(sky.star_density))
        self._uniform(p, "uStarBrightness", float(sky.star_brightness))
        self._uniform(p, "uNebula", float(sky.nebula))
        self._uniform(p, "uMilkyWay", float(sky.milky_way))
        self._uniform(p, "uDebug", int(getattr(config, "debug_view", 0)))

        self.vaos["ray"].render(moderngl.TRIANGLES)

        # --- bloom: down chain ---------------------------------------------
        down = self.prog_down
        src_tex = t.hdr_tex
        src_w, src_h = rw, rh
        for i, (fbo, size) in enumerate(zip(t.bloom_fbos, t.bloom_sizes)):
            fbo.use()
            ctx.viewport = (0, 0, size[0], size[1])
            ctx.clear(0.0, 0.0, 0.0, 1.0)
            self._uniform(down, "uTexture", 0)
            src_tex.use(0)
            self._uniform(down, "uTexel", (1.0 / src_w, 1.0 / src_h))
            self._uniform(down, "uFirstPass", 1 if i == 0 else 0)
            self._uniform(down, "uThreshold", float(config.render.bloom_threshold))
            self._uniform(down, "uKnee", 0.6)
            self.vaos["down"].render(moderngl.TRIANGLES)
            src_tex = t.bloom_texs[i]
            src_w, src_h = size

        # --- bloom: additive up chain --------------------------------------
        up = self.prog_up
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        for i in range(t.bloom_level_count - 2, -1, -1):
            size = t.bloom_sizes[i]
            src_size = t.bloom_sizes[i + 1]
            t.bloom_fbos[i].use()
            ctx.viewport = (0, 0, size[0], size[1])
            self._uniform(up, "uTexture", 0)
            t.bloom_texs[i + 1].use(0)
            self._uniform(up, "uTexel", (1.0 / src_size[0], 1.0 / src_size[1]))
            self.vaos["up"].render(moderngl.TRIANGLES)
        ctx.disable(moderngl.BLEND)

        # --- composite ------------------------------------------------------
        t.ldr_fbo.use()
        ctx.viewport = (0, 0, rw, rh)
        ctx.clear(0.0, 0.0, 0.0, 1.0)
        comp = self.prog_composite
        self._uniform(comp, "uHdr", 0)
        t.hdr_tex.use(0)
        self._uniform(comp, "uBloom", 1)
        t.bloom_texs[0].use(1) if t.bloom_texs else None
        r = config.render
        self._uniform(comp, "uExposure", float(r.exposure))
        self._uniform(comp, "uBloomIntensity", float(r.bloom))
        self._uniform(comp, "uVignette", float(r.vignette))
        self._uniform(comp, "uGrain", float(r.grain))
        self._uniform(comp, "uTime", float(wall_time))
        self._uniform(comp, "uResolution", (float(rw), float(rh)))
        self._uniform(comp, "uAspect", float(rw / rh))
        self.vaos["composite"].render(moderngl.TRIANGLES)

        # --- present to the target -----------------------------------------
        if target is None:
            target = ctx.screen
        target.use()
        target.viewport = (0, 0, width, height)
        ctx.clear(0.0, 0.0, 0.0, 1.0)
        pres = self.prog_present
        self._uniform(pres, "uTexture", 0)
        t.ldr_tex.use(0)
        self._uniform(pres, "uSrcTexel", (1.0 / rw, 1.0 / rh))
        self._uniform(pres, "uDstTexel", (1.0 / width, 1.0 / height))
        scaled = quality.effective_scale
        use_fxaa = 1 if (quality.fxaa and scaled < 1.01) else 0
        self._uniform(pres, "uUseFxaa", use_fxaa)
        self._uniform(pres, "uBoxFilter", 1 if scaled >= 1.01 else 0)
        self.vaos["present"].render(moderngl.TRIANGLES)

        ctx.finish()
        elapsed = (time.perf_counter() - started) * 1000.0
        self.frame_index += 1
        self.last_stats = RenderStats(
            width=width,
            height=height,
            render_width=rw,
            render_height=rh,
            frame_ms=elapsed,
            steps=quality.max_steps,
            quality=quality.key,
            bloom_levels=t.bloom_level_count,
        )
        return self.last_stats

    # -- capture -------------------------------------------------------------

    def render_to_image(
        self,
        config: SimulationConfig,
        camera: OrbitCamera,
        width: int,
        height: int,
        wall_time: float = 0.0,
        disk_time: float = 0.0,
    ) -> "np.ndarray":
        """Render into an offscreen LDR target and return an RGB uint8 array."""
        ctx = self.ctx
        tex = ctx.texture((width, height), 4)
        fbo = ctx.framebuffer(color_attachments=[tex])
        try:
            self.render(
                config,
                camera,
                width,
                height,
                wall_time=wall_time,
                disk_time=disk_time,
                target=fbo,
            )
            data = fbo.read(components=3, dtype="f1")
        finally:
            fbo.release()
            tex.release()
        arr = np.frombuffer(data, dtype=np.uint8).reshape((height, width, 3))
        return np.flipud(arr).copy()

    def save_image(
        self,
        config: SimulationConfig,
        camera: OrbitCamera,
        path: str | Path,
        width: int,
        height: int,
        wall_time: float = 0.0,
        disk_time: float = 0.0,
    ) -> Path:
        from PIL import Image

        arr = self.render_to_image(config, camera, width, height, wall_time, disk_time)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr, "RGB").save(path)
        return path
