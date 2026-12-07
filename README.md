# bkhole-sim

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests: 45 pass](https://img.shields.io/badge/tests-45-passing-green.svg)](https://github.com/AgentCamp69/bkhole-sim)
[![GitHub stars](https://img.shields.io/github/stars/AgentCamp69/bkhole-sim.svg)](https://github.com/AgentCamp69/bkhole-sim/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/AgentCamp69/bkhole-sim.svg)](https://github.com/AgentCamp69/bkhole-sim/network/members)

## 🌀 Black Hole Simulator
aaaaaaa
aaaaaaa
A real-time black hole accretion disk simulator based on [Event Horizon Telescope](https://eventhorizontelescope.org/) observations and general relativity simulations.

![sgr_a* render](renders/check_sgr_a.png)
![M87* render](renders/check_m87.png)
![Schwarzschild render](renders/check_schwarzschild.png)

## 🆕 New Disk Control Parameters

Customize the disk with **17 incremental parameters** — each added as a committed feature:

| Parameter | Range | Description |
|-----------|-------|-------------|
| `twist` | [0, 1] | Azimuthal turbulence rotation |
| `detail` | [0, 1] | Fine-grain turbulence amount |
| `sharpness` | [1.0, 10.0] | Edge sharpness |
| `rotation_speed` | [0.5, 3.0] | Disk rotation speed |
| `asymmetry` | [1.0, 3.0] | Doppler beaming |
| `radial_shear` | [0.1, 3.0] | Radial vs azimuthal shear |
| `convection_speed` | [-3.0, 3.0] | Convection motion |
| `magnetization` | [0.0, 2.0] | Magnetic field strength |
| `frame_dragging` | [0.1, 3.0] | GR frame dragging |
| `color_temperature_offset` | [-50, 50] K | Temp shift |
| `wind_speed` | [-3.0, 3.0] | Disk wind |
| `jet_collimation` | [0.01, 5.0] | Jet focusing |
| `inner_disk_color_offset` | [-10, 10] | Inner disk color |
| `solidity` | [0.01, 2.0] | Disk opacity |
| `edge_brightness` | [0.0, 3.0] | Edge luminosity |
| `center_darkening` | [0.1, 3.0] | Center darkening |
| `spiral_arm` | [0.1, 3.0] | Spiral arm prominence |

Each parameter has a **UI slider** in the physics panel and is accessible via `config.disk.*`.

## 🎛️ User Interface

The app features a physics panel with sliders for all disk parameters, preset management, and spacetime controls:

- **Presets**: `sgr_a`, `m87`, `schwarzschild` (with twist values set)
- **New experimental quality preset**: mid-speed, mid-resolution between high and insane
- **All 45 existing tests pass**

![UI physics panel](renders/presets.png)

## 🚀 Quick Start

```bash
python main.py
```

Control the disk with sliders or set parameters programmatically:

```python
from singularity.config import SimulationConfig
config = SimulationConfig()
config.disk.twist = 0.3
config.disk.detail = 0.8
config.disk.sharpness = 2.0
# ... all 17 parameters
config.validate()
```

## 📜 License

MIT — see [LICENSE](LICENSE) for details.

## 📖 Architecture

See [ARCHITECTURE.md](docs/ARCHITECTURE.md) for technical details.
</README>
