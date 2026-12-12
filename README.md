<div align="center">
  <h1>(EE535) Robotics - Final Project</h1>
  <p>
    <b>UNIST EE535: Robotics (Fall 2026)</b><br>
    Drone Localization in Low-Light and High-Speed Environments with Monocular Event Camera-based Depth Estimation Model
  </p>
</div>

<div align="center">
  <p><b>Seongmin Kim</b> (seongmin [at] unist.ac.kr)</p>
</div>

We compare monocular RGB and synthetic event depth on three held-out drone routes under daylight and deep-night lighting at 1 and 3 m/s. We measure image-space depth against AirSim DepthPlanar and map-frame localization against the recorded vehicle pose, with four additional localization baselines.

## Quick Start

| Task | Windows PowerShell | Ubuntu 22.04 Bash | Result |
|---|---|---|---|
| Replay the 12 recorded flights | `.\reproduce.cmd` | `bash reproduce.sh` | New model predictions, PF estimates, reference comparisons and figures in `outputs/paper/` |
| Launch and inspect the simulator | `.\reproduce.cmd simulator` | `bash reproduce.sh simulator` | Starts the packaged world, checks RPC, sensors and two lighting presets, then waits for Ctrl+C |
| Fly and score the 12 routes/conditions | `.\reproduce.cmd reflight` | `bash reproduce.sh reflight` | Fresh raw sensor logs, synthesized inputs, depth and localization scores in `outputs/reflight/` |

1. Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). For inference, install an NVIDIA GPU driver supporting CUDA 12.4. The PF builds a small shared library on first use. Windows needs the Visual Studio 2022 **Build Tools** C++ desktop workload and Windows SDK. Ubuntu needs `build-essential`. The simulator also needs the system runtimes in the table below.
2. Clone the source and enter the repository.

   ```sh
   git clone https://github.com/mathisworld/EE535-Robotics-Fall-2026-Final-Project.git
   cd EE535-Robotics-Fall-2026-Final-Project
   ```

3. Run the command for your task above. Windows users can also double-click `reproduce.cmd`. The launcher prepares Python 3.10.20 and a repository-local environment from `uv.lock`. It downloads the required files, verifies their size and SHA-256, and checks out pinned upstream sources. The first run needs internet access. All commands use paths relative to the checkout.

## Environment

| Item | Experiment or prerequisite |
|---|---|
| Reference machine | Windows x64 build 26100, Intel Core i5-11600KF, NVIDIA GeForce RTX 3090 with 24 GiB |
| Inference | FP32, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124. uv installs the user-space CUDA libraries. |
| Windows simulator | D3D11 graphics driver, Microsoft Visual C++ v14 x64 Redistributable, DirectX June 2010 legacy runtime |
| WSL2 simulator | Ubuntu 22.04 x86-64, WSLg, X11, Vulkan loader, `/dev/dxg` and host graphics libraries in `/usr/lib/wsl/lib`. The A07 launcher selects its bundled Mesa Dozen driver and synchronizes the skylight capture. Leave `VK_ICD_FILENAMES` and `VK_DRIVER_FILES` unset for this setup. |
| Native Linux | The packaged ELF uses the system Vulkan ICD on native systems. Native Ubuntu execution is **NOT TESTED**. |
| Storage | Allow at least 30 GB free for paper replay, plus the uv cache. Four FP32 predictions span about 6.3 GB, and the input archive expands to 2.46 GB. A complete Windows run generated 8.77 GB under `outputs/paper/` and another 23.27 GB under `outputs/reflight/`. Reserve at least 25 GB extra for one 12-flight campaign. Event volume and retries can increase this requirement. |

On Ubuntu install the compiler and game runtimes once, as applicable:

```bash
sudo apt-get update
sudo apt-get install build-essential git libvulkan1 libstdc++6 libgcc-s1 libx11-xcb1 libxcb-dri3-0 libxcb-present0 libxcb-xfixes0 libxcb-sync1 libxcb-randr0 libxcb-shm0 libxcb-keysyms1 libxshmfence1 libxkbcommon-x11-0 libdrm2 zlib1g libzstd1 iproute2
```

The packaged UE 4.27.2 game supplies the Blocks map, AirSim runtime, scene materials and settings. End users can run it without installing Unreal Editor or compiling AirSim. The Linux and Windows games are separate downloads.

## Installation and Usage

| Mode | Automatically acquired research assets | Behavior |
|---|---|---|
| `paper` (default), `subset` | A01–A05, total 1,412,486,148 bytes | Run inference for the selected and official models and evaluate the recorded observations. Full replay covers all paper tables and figures. |
| `simulator` | A06 on Windows, A07 on Linux | Validate the map and live sensors. Add `--check` to exit after the stationary daylight/deep-night test. |
| `reflight` | A02–A05 and the current OS world | Check lighting and acquire real simulator measurements. Each completed take is reusable after an interruption. Use `--route`, `--light`, and `--speed` to select flights. |
| `evaluate` | A02–A05 | Score the 12 completed fresh logs in `outputs/reflight/conditions/` and regenerate the manuscript comparisons using their stationary pilot. |
| `smoke` | Same as reflight | Check lighting and acquire a short R1 high-speed segment in daylight and deep night. |
| `train`, `full`, `train-check` | See the training section | Development tools for training or checkpoint checks. Paper replay uses the supplied weights. |

The asset totals exclude Python packages, wheels, build tools and upstream source. A reflight downloads 532,754,965 bytes of weights plus the platform package. The detailed file registry follows below.

The simulator binds TCP port 41471. The launcher provides the packaged settings on the command line and logs the process and sensor checks in the mode output directory. Ground truth comes from the AirSim API. The two cameras have a 90° horizontal field of view and 256×144 images. The left camera sits 0.46 m ahead of the vehicle origin and the stereo baseline is 0.60 m. The stationary night gate requires sky and ground medians of 5–20 DN and surface medians of 1–8 DN at both designated poses.

### Downloads and manual fallback

If an automatic transfer fails, use the link in the following table, place the original file at the exact repository-relative path, and rerun the same launcher. Keep archives compressed at their listed paths. A matching file is reused; a new download is promoted only after its byte count and SHA-256 match. Both operating systems read [the same machine-readable manifest](config/external_assets.json).

| ID | Source / file | Bytes | Manual placement | SHA-256 |
|---|---|---:|---|---|
| A01 | [EE535-evaluation-v1.zip](https://drive.google.com/file/d/18kBs5xLEtIflxyWFOQ0Mh3DaKs6qDdad/view?usp=sharing) | 879,731,183 | `downloads/EE535-evaluation-v1.zip` | `385b82a3463ac40bdc610a3d19bea4a678fc82bdfb770381244840f61f975ac6` |
| A02 | [epoch_45.pt](https://drive.google.com/file/d/1wVbi5VhWq5d85AKp8mXxu1Did1oW3DiZ/view?usp=sharing) | 172,117,466 | `weights/Monodepth2/epoch_45.pt` | `22c019910eca7117cce48a014350ffa4d3e45a4ca687ec09271fba1980209cea` |
| A03 | [epoch_60.pt](https://drive.google.com/file/d/18M_d7WC9F7Lu3VuIyeyNtNdBK_Z88a5a/view?usp=sharing) | 128,562,118 | `weights/E2DEPTH/epoch_60.pt` | `67a39a3173c639461a77f188bbc77d4ccd4b7a980fde7d41e00cdc0b6aac7e34` |
| A04 | [mono_640x192.zip](https://storage.googleapis.com/niantic-lon-static/research/monodepth2/mono_640x192.zip) | 103,531,333 | `assets/mono_640x192.zip` | `eb793b7f4c533d353e48e757f898415312dc9b0edf1e77be85cb69f02da5fb93` |
| A05 | [E2DEPTH_si_grad_loss_mixed.pth.tar](http://rpg.ifi.uzh.ch/data/E2DEPTH/models/E2DEPTH_si_grad_loss_mixed.pth.tar) | 128,544,048 | `assets/E2DEPTH_si_grad_loss_mixed.pth.tar` | `a7903ab68391d8a6d6b87e27e3981336f560260ad190c2d815dae82684c9ed9f` |
| A06 | [EE535-Blocks-Win64.zip](https://drive.google.com/file/d/16jn4ghJtDVCsbBe5-F8sbkGk1R2P1rjC/view?usp=sharing) | 188,774,544 | `downloads/EE535-Blocks-Win64.zip` | `813e5bc0c3746ed0a57ae9a07cc04241b9472aa8a4f783a285bc83b421fb3933` |
| A07 | [EE535-Blocks-Linux.tar.gz](https://drive.google.com/file/d/1hwILUiYxBWVW8Po2WvFqSZivIplBWnp6/view?usp=sharing) | 153,242,803 | `downloads/EE535-Blocks-Linux.tar.gz` | `05caa9c930315204e35fc884a0dbf8e29c3391e94cd8226b230852651d733b35` |

The official A04/A05 weights initialize both pretrained inference and the original bright-only training. A02/A03 are project fine-tunes. The fixed calibration, evaluation commands, PF seed and map are tracked in Git. From the repository root, `uv run --no-project --python 3.10.20 python scripts/download_assets.py models` prefetches all weights. Other download selections are `paper`, `world-windows`, `world-ubuntu`, and `all` (weights and the local OS world).

### Running individual experiments

For example, `bash reproduce.sh reflight --route R1 --light deep_night --speed high` flies and scores one complete condition. Use the same arguments after `.\reproduce.cmd` on Windows. Append the recorded-data arguments below to either launcher. A subset writes to outputs/subset/ in a directory named after its filters.

| Arguments | Computation |
| --- | --- |
| paper | Tables II–V, route diagnostics and figures, including both orders of the R3 sensor switch. Table I is generated from the sensor, event and command configuration. |
| subset --route R3 --light deep_night --speed high | Four depth states and six localization methods on one recording. |
| subset --model E2DEPTH --route R2 --light deep_night --speed high | Initial and tuned event inference on one flight. The mask is shared by the two selected states. |
| paper --output "second run" | Independent replay into a new folder. Resume with the same directory. |

## Data Collection and Fine-Tuning

T1–T30 and V1–V6 are disjoint bright routes. The original acquisition produced **6,576 training pairs and 1,416 validation pairs**. The collector records camera images, GT planar depth, poses, motion commands, simulation times and bipolar events, writes aligned pairs and a split manifest, and reports the actual new sample counts. Both entire networks were trained for 60 epochs with AdamW, learning rate 1e-5, weight decay 1e-4, gradient norm limit 5, seed 535, and 64×96 training crops. RGB used batches of 32 with four decoder scales. Event training used eight flight sequences, four-step truncated backpropagation, and recurrent state reset at flight boundaries. Selection evaluated epochs 0, 5, …, 60 using the unweighted mean PF position RMSE over the six bright validation routes. The original selections were RGB epoch 45 and event epoch 60. The [training protocol](config/original_training_protocol.json) preserves the run settings and the [bright validation rows](reference_results/bright_validation.csv) give the initial and selected scores for V1–V6.

Final R1 slalom, R2 asymmetric loop and R3 consecutive turns each cross daylight/deep night with 1/3 m/s. Time-weighted shutter integration in linear light uses 48 ms in daylight and 84 ms at night. The causal event window is (t−50 ms, t], with five voxel bins and ±0.20 log-intensity contrast. Both inputs originate from the same sharp camera sequence. The synthetic events omit physical low-light sensor noise. Each condition has one recorded flight.

## Models and Weights

These checkpoints were fine-tuned on **daylight** flights for this project. Both launchers use the same [weight manifest](config/external_assets.json). A matching local file is reused. Downloads go to temporary files and must match the specified byte count and SHA-256 before becoming model inputs.

| Model | Input | Selected epoch | Google Drive | Manual path from repository root |
| --- | --- | ---: | --- | --- |
| Monodepth2 | RGB | 45 | [Download epoch_45.pt](https://drive.google.com/file/d/1wVbi5VhWq5d85AKp8mXxu1Did1oW3DiZ/view?usp=sharing) | `weights/Monodepth2/epoch_45.pt` |
| E2DEPTH | Events | 60 | [Download epoch_60.pt](https://drive.google.com/file/d/18M_d7WC9F7Lu3VuIyeyNtNdBK_Z88a5a/view?usp=sharing) | `weights/E2DEPTH/epoch_60.pt` |

| Upstream software | Tested revision | Official pretrained artifact |
| --- | --- | --- |
| [Microsoft AirSim](https://github.com/microsoft/AirSim/tree/0b2db65ff1bb78d1a36fd16c71e54de9f0735197) | `0b2db65ff1bb78d1a36fd16c71e54de9f0735197` | Blocks source and Python client, acquisition only |
| [UZH RPG E2DEPTH](https://github.com/uzh-rpg/rpg_e2depth/tree/17d453c175d94a6e4e666b4dafb64b072eb2df5d) | `17d453c175d94a6e4e666b4dafb64b072eb2df5d` | [E2DEPTH_si_grad_loss_mixed.pth.tar](http://rpg.ifi.uzh.ch/data/E2DEPTH/models/E2DEPTH_si_grad_loss_mixed.pth.tar) |
| [Niantic Monodepth2](https://github.com/nianticlabs/monodepth2/tree/19e16e1c29e103a5a7c6e2f20dc9ac33210aa396) | `19e16e1c29e103a5a7c6e2f20dc9ac33210aa396` | [mono_640x192.zip](https://storage.googleapis.com/niantic-lon-static/research/monodepth2/mono_640x192.zip) |

The source checkouts and official weights retain their upstream terms. Monodepth2 uses the fixed training-set scale `29.909564971923828 / (0.01 + 9.99q)`; E2DEPTH uses `80 exp(3.70378(q−1))`. The final GT supplies the depth target and position reference.

## Results

All four depth states share the finite 2–80 m GT mask and common valid prediction pixels. Route RMSE pools pixels and time before the three route scores are averaged. Position RMSE is planar map-frame distance in metres. The six estimators share commands, seven bearings, 1,200 particles, and seed 535. The GT-depth PF uses a depth observation. Recorded vehicle pose independently supplies scoring truth. The minimal archive contains the actual integrated RGB, causal event stream, selected GT depth frames, timed pose and command records, calibration, alignment, and stereo/LiDAR/GT range observations used by the PF. It omits trained predictions, scores and training images. Paper replay starts at those archived observation and shutter outputs. Fresh flights additionally produce the raw stereo frames and LiDAR XYZ.

Depth RMSE in metres, averaged over the three route RMSEs:

| Lighting | Command speed | RGB epoch 0 | RGB epoch 45 | Event epoch 0 | Event epoch 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Daylight | 1 m/s | 13.375 | 9.791 | 14.476 | 6.973 |
| Daylight | 3 m/s | 13.223 | 8.966 | 16.860 | 6.321 |
| Deep night | 1 m/s | 16.921 | 12.682 | 21.521 | 29.087 |
| Deep night | 3 m/s | 16.434 | 12.954 | 16.746 | 22.126 |

For deep night at 3 m/s, mean planar position RMSE was 3.270 m with commands alone, 2.244 m with GT-depth PF, 2.552 m with LiDAR PF, 3.020 m with stereo PF, 3.550 m with Monodepth2 PF and 3.522 m with E2DEPTH PF.

See the [72 localization results](reference_results/location_72.csv), [48 depth results](reference_results/depth_four_state_48.csv), [route means](reference_results/pretrained_depth_rmse_matrix.csv), [collection routes](reference_results/data_collection_four_panels.png), and [representative depth comparison](reference_results/R1_deep_night_high_depth_comparison.png). Platform-specific validation results, measured differences and new-flight coverage are recorded in [VERIFICATION.md](VERIFICATION.md).

### Reading the generated output

| File under outputs/paper/ | Contents |
| --- | --- |
| location_72.csv, location_summary.csv | Map-frame planar and yaw errors, observation coverage, three-route means |
| depth_four_state_48.csv, pretrained_depth_rmse_matrix.csv | Common-pixel scores in metres and three-route mean RMSE |
| r2_distance_bins.csv, r3_switch.csv | Depth bias/RMSE by distance and localization before/after changing the observation source |
| reference_comparison.csv, paper_results_comparison.csv | Differences from the unrounded original records and printed manuscript |
| data_collection_routes.*, fig2_stationary_views.*, fig3_paired_examples.*, fig4_r2_depth.*, fig5_night_trajectories.* | Maps, fixed lighting captures, paired development inputs, R2 predictions and R1–R3 night trajectories |
| conditions/FLIGHT/ | Per-frame arrays and clocks, six trajectories and errors, depth comparisons and particle plots |

Figure 3 uses T1 pair 90 and V3 pair 106, matched to the published RGB panels. Figure 4 uses the midpoint evaluation frame of each R2 flight. The views reproduce the comparisons with a documented frame choice. The repository supplies recorded acquisition poses and split metadata.

### Fresh-flight limitations

A complete reflight also generates Tables I–V, the five figure subjects and a comparison with all 192 paper values. The stationary panels and flight velocities come from the new run. The training and validation examples in Figure 3 continue to describe the original training split. Fresh comparisons use the status `MEASURED` and report each numerical difference.

The Windows and WSL2 packages produced the same median luma in all 12 stationary view, lighting and region comparisons. During a new Windows R1 deep-night flight at 1 m/s, 32 samples of the integrated RGB input had a median frame mean of 16.18 DN, compared with 16.07 DN in the recording. Consecutive sharp frames changed more in the packaged game. On average, 33.34% of pixels crossed the 0.20 log-contrast threshold between sampled frames, compared with 1.05% in the original run. The complete fresh event stream contained 147,386,145 events versus 4,054,613 in the recording. E2DEPTH PF position RMSE changed from 1.691 m to 7.953 m. Use recorded replay for a numerical comparison with the paper. The specific source of the temporal rendering difference remains unresolved.

### Troubleshooting

* CUDA unavailable: check the NVIDIA driver and GPU visibility before launching. The lock uses CUDA 12.4 wheels. Replay runs in FP32.
* Anonymous download failures or a Drive quota page: use the manual placement table and retry. A saved HTML page cannot pass the size and SHA checks.
* Simulator startup: check port 41471 and the mode’s `world_stdout.log` and `unreal.log`. Allow up to ten minutes for a cold start on a mechanical disk. `EE535_RPC_STARTUP_SECONDS` controls this timeout. A short Windows checkout path also helps UE4 load its runtime DLLs. On WSL, use the repository launcher to apply the validated graphics flags.
* Compiler missing: install the Windows C++ workload or the distro C++ toolchain. On Windows start a new shell after installation.
* On WSL, check execute permission, symlinks, GPU and WSLg/Vulkan separately. The Linux launcher installs its own environment and builds its own native library.
* Use one writer per output directory. Supply a fresh output after changing the model or configuration.
* On a shared GPU or mechanical disk, run one reproduction command at a time. Repeating a reflight command resumes landed takes, finishes missing inference and starts the game for the remaining acquisitions. These logs can grow by several GB per flight.

See [third-party terms and citations](THIRD_PARTY.md).

## Contents

| Path | Purpose |
| --- | --- |
| `src/`, `world/`, `tools/` | Shared inference, PF, training and evaluation; C++ runtime lighting; bundle and package builders |
| `config/` | Fixed map, route geometries, relative command times, sensor settings, meter conversions, asset manifests |
| `reference_results/` | Paper tables and representative figures for comparison |
| `assets/`, `weights/`, `downloads/` | Local, Git-ignored upstream checkouts, model files and distribution archives |
| `outputs/<mode>/` | Per-condition evidence and generated tables and figures |

