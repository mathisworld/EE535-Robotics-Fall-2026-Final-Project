# Third-party software, data and citations

| Component | Source and terms | Use in this project |
| --- | --- | --- |
| Microsoft AirSim | [Pinned source and MIT license](https://github.com/microsoft/AirSim/blob/0b2db65ff1bb78d1a36fd16c71e54de9f0735197/LICENSE) | SimpleFlight, Blocks and the AirSim Python client. Cite Shah et al., *AirSim: High-Fidelity Visual and Physical Simulation for Autonomous Vehicles* (2017). |
| UZH RPG E2DEPTH | [Pinned source and GPLv3 license](https://github.com/uzh-rpg/rpg_e2depth/blob/17d453c175d94a6e4e666b4dafb64b072eb2df5d/LICENSE) | Event depth network. Cite Hidalgo-Carrió, Gehrig and Scaramuzza, *Learning Monocular Dense Depth from Events*, 3DV 2020. Official weights are fetched from the authors. |
| Niantic Monodepth2 | [Pinned source and non-commercial research license](https://github.com/nianticlabs/monodepth2/blob/19e16e1c29e103a5a7c6e2f20dc9ac33210aa396/LICENSE) | RGB depth network. Cite Godard et al., *Digging Into Self-Supervised Monocular Depth Estimation*, ICCV 2019. Review the upstream terms before distributing derived weights or using them outside research. |
| Epic Unreal Engine | [Unreal Engine EULA, section 4](https://www.unrealengine.com/en-US/eula/unreal) | A runtime distribution requires an eligible cooked product with Engine Code in object code as an inseparable part. Engine Tools have separate distribution conditions. Review third-party and content terms for the exact build before publication. |

The recorded evaluation package contains project-generated rendered images, numerical observations and labels. The project owner controls publication of these research records. The two training/validation examples derive from the project's own flights. Upstream notices remain with their source checkouts. The project author has yet to select a license for the original contributions.



The A06/A07 archives contain the packaged game runtime and cooked content. Keep the archives' `Notices/` and `Runtime-terms.txt` with the game. A07 also includes process-local WSL graphics support built from Mesa 25.1.9 and DirectX-Headers 1.616.0, with notices in `WSL-vulkan/`. [Mesa licensing](https://docs.mesa3d.org/license.html) · [DirectX-Headers license](https://github.com/microsoft/DirectX-Headers/blob/v1.616.0/LICENSE)
