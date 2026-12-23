# Inputs of the numerical studies: shifted boundary method for Reissner–Mindlin shells

This repository contains the inputs of all simulations in the paper: the driver scripts, the mesh generators, the
meshes, the project parameters and materials, and the reference solutions that the error measures compare against.
Results are not included; running a driver writes them next to its inputs (see `.gitignore`).

## 1. Kratos

All simulations use Kratos Multiphysics, branch `sbm_shell`, commit `e5d78ab3c72`
(https://github.com/KratosMultiphysics/Kratos/tree/sbm_shell).

```bash
git checkout e5d78ab3c72
git apply /path/to/this/repo/kratos/local_changes.patch   # optional, see below
kratos/reconfigure_kratos.sh                              # configure (adapt paths), then:
cmake --build build/gcc_Release --target install -j
```

Applications: StructuralMechanics, ConstitutiveLaws, LinearSolvers (with Intel MKL / PARDISO).
`kratos/local_changes.patch` adds the environment switches used only for the comparisons in the paper
(`SBM_PENALTY_MIDPOINT`, `SBM_W_SHIFT_FIRST_ORDER`, `SBM_CURV_COUPLING_OFF`, `SHELL_STENBERG_ALPHA`,
`SBM_GAP_JUMP_PART`) and the fully linear corotational transformation of the triangle; without any switch set, it does
not change the results. Toolchain and Python packages: `env/toolchain.txt`, `env/python_environment.txt`.

## 2. Setup

```bash
./setup_paths.sh /path/to/kratos/venv   # rewrites the absolute paths in the scripts to this folder and your venv
./unpack.sh                             # decompresses meshes and references (about 4 GB); or ./unpack.sh <folder>
source env/env.sh                       # adapt the MKL path inside first
```

`MKL_NUM_THREADS=1` and `OMP_NUM_THREADS=1` (set in `env/env.sh`) are required: with threaded MKL, PARDISO returns
different solutions. Large runs need up to about 40 GB of memory; do not run more than a few in parallel, and never run
two drivers in the same folder at the same time (they rewrite the same `StructuralMaterials.json`).

## 3. Formulations and switches

Drivers take the method as an argument: `bodyfitted` (Strong conforming), `nitsche` (Weak conforming), `mls`
(SBM-MLS), `taylor` (SBM-Taylor), `gap` (incomplete Gap-SBM). `SBM_GAP_JUMP=1` with `gap` adds the jump terms (full
Gap-SBM). The tags `CIRCLE_TAG`, `PATCH_TAG`, `SHOWCASE_TAG`, `NH_TAG`, `IC_TAG`, `HYP_TAG` and the folders
`RERUN61_OUT`, `H1_61_OUT` only name the output.

## 4. Rerunning the paper

Each study has one launcher, `launch_<study>.sh`, that runs all simulations behind its figures and tables, with the
settings of the paper:

| Paper | Launcher (under `simulations/`) | Driver |
|---|---|---|
| 5.1 Flat plate | `5_1_flat_plate/launch_flat_plate.sh` | `run_flat_plate.py`, `run_flat_plate_h1.py` |
| 5.2.1 Immersed circular plate | `5_2_1_circular_plate/launch_circular_plate.sh` | `run_circular_plate.py` |
| 5.2.2 Immersed cylindrical patch | `5_2_2_cylindrical_patch/launch_cylindrical_patch.sh` | `run_cylindrical_patch.py`, `run_strong_snapped_mesh.py` |
| 5.2.3 Immersed spherical cap | `5_2_3_spherical_cap/launch_spherical_cap.sh` | `run_spherical_cap.py` |
| 5.2.4 Immersed disk and annulus | `5_2_4_disk_annulus/launch_disk_annulus.sh` | `run_disk_annulus.py`, `run_disk_annulus_strong.py` |
| 5.3 Shell benchmarks (all six) | `launch_shell_benchmarks.sh` | `run_shell_benchmark.py <benchmark folder> <method>`, `5_3_1_scordelis_lo_roof/run_scordelis_n512.py`, `5_3_6_hyperboloid/n256/run_n256.py` |
| 5.4 Conditioning and penalty sensitivity | `5_4_conditioning_penalty/launch_conditioning_penalty.sh` | `run_condition_boundary_position.py`, `run_condition_mesh_size.py`, `run_penalty_circle.py`, `run_cut_element_nitsche.py`, `roof_penalty_sweep/run_roof_penalty_sweep.py` |
| 5.5 Trimmed cylindrical panel with cutouts | `5_5_trimmed_panel/launch_trimmed_panel.sh` | `run_trimmed_panel.py`, `run_cost_table.py` |
| Appendix A, Table A.7 | `A_cantilever_1d/launch_cantilever_1d.sh` | `run_table_a7.py` (no Kratos needed) |

* `DRY_RUN=1 ./launch_<study>.sh` prints the job list without running anything; one line per job,
  `<log name> | <command>`, run in the launcher's folder. Copy a line to run a single case.
* `JOBS` (default 4, 3 for 5.3) and `JOBS_HEAVY` (default 2) set the number of parallel jobs; logs go to `logs/`.
  The heavy jobs (circle level 6, thin patch levels 4-6, Scordelis N = 512, hyperboloid N = 256, hook) need 30 to 40 GB
  each. `MEMORY_MAX=40G` caps every job with `systemd-run`.
* Runs that share a method folder are chained inside one job, since they share its `StructuralMaterials.json`. Do not
  start two launchers that use the same folder at the same time (the roof penalty sweep of 5.4 uses the Scordelis-Lo
  folders of 5.3).
* The reference solutions are included; the commands that recompute them are at the end of the launchers.

## 5. Notes

* The reference solutions (`results/ref_*.npz.xz`, `lb_ref_*.npz.xz`) are included because computing them takes
  hours; they are reproduced by the reference runs named above.
* The drivers write the run settings into `StructuralMaterials.json` before each solve, so these files show as modified
  after a run.
* `run_shell_benchmark.py ... --nmax N` stops with an IndexError in the final figure step of the Scordelis–Lo driver (after all
  meshes are computed); the full run without `--nmax` is the one used in the paper.
* The roof penalty sweep runs the roof up to N = 16 (`--nmax 16`), so each of its runs ends with this IndexError after
  writing its `lb_*.jsonl`; its log shows exit=1, which is expected.
* Figures, tables and post-processing (L2 norms from captured fields, boundary errors, cost table) are in the
  replication package, not in this repository.
