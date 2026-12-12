# Reproduction coverage

Measured in independent Windows and WSL2 Ubuntu 22.04 checkouts, using anonymous downloads, the locked environment and a shared NVIDIA RTX 3090.

| Environment | Matched source rows | Matched printed values | Paired paper figures (PNG/PDF) | New flights collected / scored |
|---|---:|---:|---:|---:|
| windows | 120/120 | 192/192 | 5/5 | 12/12, 12/12 |
| ubuntu | 120/120 | 192/192 | 5/5 | 1/12, 1/12 |

Windows evaluated 10,624 scoring times. Maximum pre-rounding differences from the reference were 0 m for planar position RMSE and 0 m for common-pixel depth RMSE.

WSL2 evaluated 10,624 scoring times. Maximum pre-rounding differences from the reference were 2.22e-15 m for planar position RMSE and 0 m for common-pixel depth RMSE.

Both packaged games passed the scene, sensor and paired stationary lighting checks. Linux RPC port ownership was checked against the running packaged ELF. The README describes the temporal image difference measured during the new Windows deep-night flight.

New flights on windows generated 192 comparisons and 5 paired manuscript figures. Comparisons retain signed or absolute differences from the paper as appropriate for each table.

The paper commands reported 42.1 minutes on Windows and 116.5 minutes under WSL2. These jobs shared a GPU and mechanical disk with other validation work. Initial dependency setup time is additional.

The Linux motion smoke test completed 2/2 four-second R1 high-speed segments (day and deep night). These segments are counted separately from complete routes.

The source rows comprise 72 localization and 48 depth rows. Printed values use the precision of Tables I–V and the accompanying text. The archived exposure-integrated RGB, event stream, GT depth, poses, commands and range observations are inputs to fresh inference and PF runs. New flights start with sensor acquisition in the packaged game.

Native Ubuntu execution: **NOT TESTED**.
