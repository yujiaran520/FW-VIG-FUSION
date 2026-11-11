# Audited Structureless VI-BA port (GPL-3.0)

Source: BurhanMuhyiddin/DRT-VIO-INIT-Structureless-VI-BA,
commit `1ef55a9310023e38d1c970d7302d16597ef4e3f0`. This is not a confirmed
official implementation by the arXiv:2502.16598 paper authors.
`upstream/` is a verbatim reference subset, with SHA-256 in UPSTREAM.json.
Preserve its GPL-3.0 LICENSE and the official DRT/Sophus licenses.

Production files: `src/initial/thirdparty_viba.cpp`, `thirdparty_viba_factors.h`.
The old `structureless_refinement.cpp` and `structureless_factors.h` have been
removed from the working source and build; snapshots remain in frozen results.

## What is ported

- `StructurelessVIBA::optimize`: adjacent IMU factors, all valid co-visible
  frame pairs, Huber(1), DOGLEG/SPARSE_SCHUR, 1000 iterations, 1e-20 tolerances.
- `EpipolarConstraintFactor::Evaluate`: raw [x,y,1] rays and unit-baseline
  triple product, including the rotating camera lever arm.
- `ImuIntegFactor::Evaluate`: SO(3) Log error, exp(J_R_bg*delta_bg), first-order
  velocity/position bias corrections, fixed vertical gravity, all per-frame biases.

## Required production changes (not claimed as native equivalence)

1. Dynamic states for the complete VINS window, no fixed upstream 10-state arrays.
2. Standard xyzw quaternion manifolds and autodiff actual ambient Jacobians.
   Upstream Plus and its declared identity Jacobian are inconsistent with the
   factors. Previous frozen finite-difference evidence is retained, not patched.
3. Reject collapsed baselines instead of returning zero with unwritten Jacobians.
   Keep the VINS geometry, physical, residual, conditioning and depth checks.
4. Fix the position/yaw gauge only. First roll/pitch remain free; a two-DOF
   fixed-yaw quaternion chart has its own autodiff derivative and singularity gate.
5. Use existing VINS IntegrationBase and its calibrated per-axis covariance,
   reorder covariance AND residuals to upstream [R,V,P,BG,BA]. Native
   get_information() drops motion/bias cross terms and off-diagonal bias terms;
   the production port deliberately retains these VINS terms. Direct native
   cost equality is checked with the same block-diagonal covariance model only,
   and full-covariance whitening is checked independently. Avoid the standalone
   preintegrator's random-walk discretization inconsistency. No noise inflation.
6. Replace hardcoded 458.654/1.5 by actual input focal_length/pixel_sigma.
   Keep all geometrically valid pairs, not the removed top-K/composite weights.
7. Configured cumulative Ceres time cap, private bias repropagation/relinearization,
   exact-preintegration final evaluation, no artificial bias/velocity priors.
8. Keep usable finite NO_CONVERGENCE candidates distinct from native convergence;
   commit only after complete VINS engineering handoff checks. No SfM fallback.
9. Official pinned DRT-L/T numerical cores share the input bridge. Third-party
   DRT-T is byte-identical and DRT-L differs only in final coordinates. Apply the
   third-party own-gravity +Z coordinate convention uniformly, with no GT.

The paper's accuracy claims and the previous adapted-unfixed third-party results
do not validate this repaired port. The repaired four-mode single-pass EuRoC MH
comparison is complete in the workspace's 20261015_euroc_mh_sfm_four_modes_full_single
results. It does not establish unconditional superiority, strict paper reproduction
or flapping-wing reliability; one run has incomplete process-exit evidence.
