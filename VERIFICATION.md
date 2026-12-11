# Reproduction coverage

| Environment | Installation | Recorded flights | New AirSim flight |
| --- | --- | --- | --- |
| Windows 11 build 26100, RTX 3090 | Fresh Python 3.10.20 environment, lock-matching offline wheels, both pinned model source checkouts, compiled C++ ray caster. A separate cold Internet install failed to reach the package index. | All 12 flights, 10,624 evaluation times, four FP32 inference states, six localization methods. All 120 source-table rows matched at full stored precision. | BuildCookRun stopped at an access-denied error writing UnrealBuildTool's per-user XML cache. No validated A06 package. |
| WSL2, Ubuntu-22.04 | Distro UID, Linux kernel 6.6.114.1-microsoft-standard-WSL2 and working directory on the Windows drive were measured. The WSL service denied the setup command (E_ACCESSDENIED). | Not run. Linux CUDA and shared-library execution remain unverified. | No validated A07 package. Guest rendering and guest-to-host simulator RPC were not tested. |
| Native Ubuntu 22.04 | Not tested | Not tested | Not tested |

The Windows checkout received only source-controlled code, installation media and required scientific inputs. Its virtual environment and ray-casting DLL were created in the clean test tree. Inference read the archived RGB exposures and event stream, and PF replay read the timestamped commands and observations. The recorded flight archive starts after stereo matching, LiDAR projection and shutter integration. The build did not retrain a model.

The two selected local checkpoints matched the registered SHA-256 hashes and ran in inference. Anonymous Internet download tests for both Drive links ended with a connection refusal before file transfer. Public A01 access remains pending. Windows recorded replay achieved Level 2 with manually staged assets. Independent acquisition on either OS requires a validated world package.

The paper launcher writes raw reference differences to reference_comparison.csv, each comparison with a printed manuscript value to paper_results_comparison.csv and all four R3 observation-switch replays to r3_switch.csv. Figures regenerate from original sensor observations, fresh model arrays and fresh trajectories.

