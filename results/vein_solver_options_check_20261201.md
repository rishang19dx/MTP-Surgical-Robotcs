# Engineering check of the DEC-077 solver options on 4 already-swept training veins (post-hoc, 28 Nov - 1 Dec 2026)

Script `ReconstructionPipeline/evaluation/vein_stall_diag.py <vein> 4.886 <edge_radius_mm> <psd>` (commit 146663b); fat 4.886 kPa (the DEC-075 fit with the sharp probe), h = 2 mm, cavity lumen; the same 4 TRAINING veins as `vein_cavity_stall_diag_20261128`; test veins untouched. Not a pre-registered result.

| Vein | edge radius (mm) | projected-Newton fallback | sweep end: indent (mm) / force (N) / AP ratio | collapsed (≤ 0.1) | projected steps used | stall: min-J tet dist. to face edge / skin (mm) |
| :--- | ---: | :---: | :--- | :---: | ---: | :--- |
| ts2_s0000_left | 0 | yes | 10.6 / 2.06 / 0.953 | no | 96 | 0.0 / 1.8 |
| ts2_s0000_left | 3 | no | 8.2 / 0.85 / 0.982 | no | 0 | 2.0 / 0.7 |
| ts2_s0000_left | 3 | yes | 8.2 / 0.85 / 0.982 | no | 160 | 2.0 / 0.7 |
| ts2_s0004_left | 0 | yes | 16.0 / 2.49 / 0.918 | no | 270 | 1.0 / 0.7 |
| ts2_s0004_left | 3 | no | 8.5 / 0.76 / 0.980 | no | 0 | 2.0 / 0.7 |
| ts2_s0004_left | 3 | yes | 13.7 / 1.60 / 0.948 | no | 166 | 2.5 / 1.2 |
| ts2_s0028_right | 0 | yes | 16.6 / 1.74 / 0.944 | no | 101 | 3.0 / 0.8 |
| ts2_s0028_right | 3 | no | 11.6 / 0.74 / 0.978 | no | 0 | 2.0 / 1.4 |
| ts2_s0028_right | 3 | yes | 15.6 / 1.21 / 0.959 | no | 120 | 4.0 / 1.4 |
| ts2_s0095_left | 0 | yes | 11.4 / 2.69 / 0.886 | no | 132 | 1.0 / 1.1 |
| ts2_s0095_left | 3 | no | 9.6 / 1.34 / 0.936 | no | 0 | 2.5 / 1.1 |
| ts2_s0095_left | 3 | yes | 14.7 / 3.01 / 0.855 | no | 72 | 2.5 / 1.1 |

Sharp edge without the fallback (DEC-075 gate / `vein_cavity_stall_diag_20261128`): stalls at 5.1–11.4 mm, 0.27–2.69 N, AP ratio 0.89–1.00.

Reading: no setting reaches collapse. The projected-Newton fallback lets the sweeps go further (up to 16.6 mm), the rounded edge alone stalls earlier, and every stall is still in superficial fat within 4 mm of the face edge. At the deepest states (14–17 mm, 1.2–3.0 N) the veins (22–38 mm deep, 14–18 mm across) are compressed by 4–15 % only.
