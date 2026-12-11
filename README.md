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

| Goal | Windows PowerShell | Ubuntu x86-64 | Output |
| --- | --- | --- | --- |
| Recompute the paper from the recorded 12 flights | `.\reproduce.cmd` (or double-click) | `bash reproduce.sh` | `outputs/paper/` with predictions, PF trajectories, figures, 48 depth rows, 72 position rows and a row-by-row reference comparison |
| Collect new measurements in packaged Blocks | `.\reproduce.cmd reflight` | `bash reproduce.sh reflight` | `outputs/reflight/` with independent raw measurements and scores. Requires the corresponding world package; see availability below. |

1. Install Git, [uv 0.11.17](https://github.com/astral-sh/uv/releases/tag/0.11.17), an NVIDIA driver supporting CUDA 12.4, and a C++ compiler. On Windows install Visual Studio 2022 Build Tools with **Desktop development with C++** and a Windows SDK. On Ubuntu install `build-essential`. Python 3.10.20 and the locked PyTorch environment are installed by uv. Paper replay runs without Unreal, Epic Launcher, or AirSim.
2. Clone or unpack the source, then open the repository root.

   ```sh
   git clone https://github.com/mathisworld/EE535-Robotics-Fall-2026-Final-Project.git
   cd EE535-Robotics-Fall-2026-Final-Project
   ```
3. Place **EE535-evaluation-v1.zip** at `downloads/EE535-evaluation-v1.zip` until the publisher registers a public URL in [asset A01](config/external_assets.json). The four model files and the evaluation bundle total **1,412,486,148 bytes** before the Python environment and two upstream source checkouts. The initial CUDA environment download is additional and platform-specific. The two Drive files can also be placed manually using the table below. For offline replay, set EE535_WHEELHOUSE to a directory of wheels matching the lock for your OS and Python version, and pre-stage both model source checkouts at the pinned commits in assets/.
4. Run the paper command above. A run uses approximately 6.3 GB of float32 predictions for the four states, plus the extracted inputs (2.46 GB), archive, environments and figures. Native ray casting is compiled for the current platform. Model files are SHA-256 checked before use. Finished flight stages are reused on subsequent invocations. For an independent replay, pass an unused directory (for example, `bash reproduce.sh paper --output "second run"` or `.\reproduce.cmd paper --output "second run"`).

### External asset installation

The evaluation archive is ready for publisher upload (A01). Its public URL is pending. Place the unchanged ZIP in the path above or set the A01 URL once in [the asset registry](config/external_assets.json). Both OSes use the same 1.412 GB of recorded inputs and model files. Python wheels, pinned Git checkouts and build tools are additional downloads. Cooked world sizes are unknown until packages exist.

| Preparation | Windows PowerShell | Ubuntu Bash |
| --- | --- | --- |
| Install the locked runtime, compile the ray caster and verify replay assets | `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup_windows.ps1` | `bash scripts/setup_ubuntu.sh` |
| Start and verify packaged Blocks, then keep it open | `.\reproduce.cmd simulator` | `bash reproduce.sh simulator` |
| Fly two short tests | `.\reproduce.cmd smoke` | `bash reproduce.sh smoke` |

To stage files without installing PyTorch, run `uv run --no-project --python 3.10.20 python scripts/download_assets.py MODE`.

| MODE | Files and destination |
| --- | --- |
| models | A02–A05, selected and official initial weights, in weights/ and assets/ |
| paper | Models and A01. Expands the 12 recorded flights under outputs/paper/conditions/. |
| world-windows | A06, cooked Windows Blocks package under assets/worlds/. Package pending. |
| world-ubuntu | A07, cooked Linux Blocks tarball preserving modes and links. Package pending. |
| all | Models and the current OS world for end-to-end reflight. New flights supply the evaluation data. |

The registry contains byte counts, SHA-256 digests and destinations. After publication, enter a public sharing URL for the asset ID and run the download command from an empty checkout to test anonymous access. Transient network errors are retried. The two selected checkpoints already have Drive links. Official initial weights are downloaded from the authors. The fixed PF map, all 56 obstacle outlines, calibration, route geometry, commands and lighting policy ship in Git.

## Environment

| | Original experiment | Requirements for replay |
| --- | --- | --- |
| Compute | Intel Core i5-11600KF, GeForce RTX 3090 (24 GiB), Windows build 26100 | NVIDIA CUDA GPU and cu124-compatible driver, x86-64 Windows or Ubuntu. Full training retains the training arrays on the GPU; 24 GiB was used. |
| Inference | Python 3.10.20, PyTorch 2.6.0+cu124, torchvision 0.21.0+cu124, FP32, batch size 1 | Pinned Python and package versions from `uv.lock`. Disk space is needed for expanded GT, RGB, prediction arrays and plots. |
| Original acquisition | Microsoft AirSim 1.8.1, Unreal Engine 4.27.2 Blocks, FlyingExampleMap | Paper reads synchronized inputs. Reflight additionally requires an OS-specific cooked Blocks world and the pinned AirSim Python client. |

## Installation and Usage

| Argument | Action |
| --- | --- |
| `paper` (default) | Read the evaluation archive, run both networks twice, run the common PF, write figures, compare every numeric field with the reference CSVs at three decimal places. |
| `reflight` | Start the registered standalone Blocks package, verify lighting at two fixed poses, fly all 12 conditions and score the new data. |
| `smoke` | Apply the same gate and fly four seconds of R1 at high speed in each lighting condition. |
| `evaluate` | Score previously collected `outputs/reflight/conditions/` logs with the distributed selected weights. |
| `train` | Acquire the bright split, train both complete networks and select checkpoints. |
| `full` | Acquire the bright split, train, then fly and score the final conditions with the newly selected weights. |
| `train-check` | After paper replay, perform a disposable optimizer update, reload, and perform a second step on four R1 input windows for each architecture. |

Append the argument to the same launcher on either OS. The reference cameras have 256×144 pixels, a 90° horizontal field of view, a 0.46 m forward mount and a 0.60 m stereo baseline. Deep-night camera acceptance requires sky and ground medians of 5–20 DN and obstacle medians of 1–8 DN in both fixed views. See the original [day frame](reference_results/sky_obstacle_day.png) and [deep-night frame](reference_results/sky_obstacle_deep_night.png).

Numbered take folders preserve incomplete acquisition attempts. Runtime world settings use the command line and leave the user's Documents/AirSim settings intact.

**World availability.** The two packaged-world downloads are pending. Their sizes, hashes and URLs belong in [assets A06/A07](config/external_assets.json). The source includes the Blocks runtime lighting command, two-pose gate, and build recipe. The Windows packaging attempt stopped in UnrealBuildTool while writing its user configuration cache. Ubuntu packaged acquisition has not been tested. No world size or all-platform reflight claim is available. To prepare a package, install UE 4.27.2 (Windows installation through Epic Games Launcher requires an Epic account) and the [AirSim build prerequisites](https://microsoft.github.io/AirSim/build_windows/). Set `UE_ROOT` to the engine root and optionally `AIRSIM_ROOT` to the pinned AirSim checkout. From a developer shell run `uv run --frozen python tools/build_world.py`. On Ubuntu, prepare the toolchain using the pinned AirSim repository’s setup.sh and the UE 4.27.2 Linux build instructions first. The builder works on a project copy under `outputs/world_build`. A successful cook populates the digest and size; verify the smoke flight before distributing it.

### Running individual experiments

Append these arguments to either launcher. A subset writes to outputs/subset/ in a directory named after its filters.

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

See the [72 localization results](reference_results/location_72.csv), [48 depth results](reference_results/depth_four_state_48.csv), [route means](reference_results/pretrained_depth_rmse_matrix.csv), [collection routes](reference_results/data_collection_four_panels.png), and [representative depth comparison](reference_results/R1_deep_night_high_depth_comparison.png). See [verification](VERIFICATION.md) for what was run on each platform. The Windows replay used a fresh environment and offline media. The WSL2 kernel ran in the test directory, but the service denied installation and replay. Native Ubuntu remains untested.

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

### Troubleshooting

* CUDA unavailable: check the NVIDIA driver and GPU visibility before launching. The lock uses CUDA 12.4 wheels. Replay runs in FP32.
* Missing A01: place the ZIP at downloads/EE535-evaluation-v1.zip. An HTML access page fails file validation.
* Missing A06/A07: a matching cooked package must be built, smoke-tested and registered for reflight.
* Compiler missing: install the Windows C++ workload or the distro C++ toolchain. On Windows start a new shell after installation.
* On WSL, check execute permission, symlinks, GPU and WSLg/Vulkan separately. The Linux launcher installs its own environment and builds its own native library.
* Use one writer per output directory. Supply a fresh output after changing the model or configuration.

See [third-party terms and citations](THIRD_PARTY.md).

## Contents

| Path | Purpose |
| --- | --- |
| `src/`, `world/`, `tools/` | Shared inference, PF, training and evaluation; C++ runtime lighting; bundle and package builders |
| `config/` | Fixed map, route geometries, relative command times, sensor settings, meter conversions, asset manifests |
| `reference_results/` | Paper tables and representative figures for comparison |
| `assets/`, `weights/`, `downloads/` | Local, Git-ignored upstream checkouts, model files and distribution archives |
| `outputs/<mode>/` | Per-condition evidence and generated tables and figures |

