# Official DRT-L / DRT-T cores

Verbatim dependency closure from https://github.com/boxuLibrary/drt-vio-init,
commit `fb0ac8d3fc4d9f683888565882838b6f1c330435`. File hashes are in
`UPSTREAM.json`. Preserve the upstream GPL-3.0 license and Sophus license.

Only the original gyro/DRT-L/DRT-T/gravity/IMU core is built; no tracker, GUI or upstream
application is run. An empty Pangolin header satisfies an unused GUI include.
CMake privately renames upstream global gravity/focal/parallax symbols and the
upstream FeaturePerFrame/SFMFeature classes to avoid collisions with VINS.
These are linkage adaptations, not numerical algorithm changes.

The adapter consumes the actual retained VINS window and converts IMU endpoint
samples to midpoints, exactly as the previous upstream audit adapter did.
Upstream gyro optimization retains its hard-coded 200-iteration, Cauchy/DOGLEG
settings. It has no configurable 0.1-second time budget. VI-BA comes from the
audited Burhan port (see ../structureless_vi_ba/PORTING.md); handoff checks belong
to VINS. Neither is claimed to be the target paper authors' official code.
