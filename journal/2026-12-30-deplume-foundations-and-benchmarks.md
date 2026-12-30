# 2026-12-30 — `deplume`: Architecture, External Comparators, Inverse Recovery, IPM Synthesis & Benchmarks

## 1. Objective & Relationship to Prior Research Baseline

`deplume` is a standalone tool for **inverse procedural modelling and synthesis of ornamental penmanship from variable-width strokes**. The prior investigation pinned at `qu-reeds/dens` commit `e2a186e8caff9fc94ce3d860d729440b8b7c1192` (`research-baseline/`) was consulted strictly as empirical evidence and selective mathematical reference — no history, packaging, or logo-generator architecture was carried over.

What was selectively retained from the baseline findings:
- **Exact Hobby (1986) $G^2$ tridiagonal velocity and mock-curvature formulation** (avoiding the double-`1/3` collapse and the sign flip that induced S-wave curvature oscillations).
- **$C^2$ natural cubic splines** for smooth continuous width profiles (avoiding PCHIP "sausage" pinches at width extrema).
- **Integrated $G^1$ tangent-blended teardrop terminals** without boolean neck creases.
- **Strict same-grid evaluation discipline** (zero re-registration/warping).

What `deplume` redesigned from scratch to address ornamental flourishes and the baseline's documented limitations:
1. **Closed cyclic Hobby $G^2$ spline solver** (solving the cyclic tridiagonal mock-curvature system directly for seamless elliptical loops and nested whorls).
2. **Pointed flexible steel-nib pen model (`pointed_flex`)** alongside `broad_nib` and direct `variable_width`, plus pointed hairline `"taper"` terminals and inner-offset curvature cusp clamping ($h_{\text{inner}} \le 0.88 / |\kappa|$).
3. **First-class crossing & continuation graph with preserved uncertainty** (ranked multi-hypothesis decompositions, decomposed geometric/width costs, Boltzmann posteriors, Shannon entropy, and user-selectable hypothesis switching).
4. **Occluded-core spine & width bridging** so crossing strokes (especially a thick pressure swell crossing a fine hairline) disentangle into **independently editable trajectories** without hairline width ballooning.
5. **Inverse Procedural Modelling (IPM)** inferring editable `LoopTrainRule`, `NestedWhorlRule`, and `FeatherFanRule` structures directly from recovered strokes, enabling coherent variant synthesis (`loop_count`, `spacing`, `rotation`, `pressure`, `sweep`, `continuous_coil`).

---

## 2. Historical Flourish Corpus & Standardized Compact Storage

Seven user-supplied historical off-hand penmanship specimens (Spencerian / W.E. Dennis bird flourishes, eagle & swan flourishes, and a 17th-century Dutch calligraphy specimen signed *Velde*) were analyzed for recurring geometric grammar:
- **Sweeping pressure-modulated primary plumes** with thin hairline entries, smooth mid-stroke swells, and long needle tapers.
- **Curved elliptical loop trains** (discrete chained ovals and continuous trochoidal coils) whose radii taper smoothly along a curved wing or tail carrier.
- **Nested concentric / drifting oval whorls** forming bird breasts and monumental spiral initials.
- **Thick-over-hairline crossings** with 6:1 to 12:1 width ratios.
- **Dense cross-hatched feather lattices** (an important negative/stress-test regime for monocular 2D recovery).

### Privacy & Format Decision ("Is JPEG best?")

Because `lmmx/deplume` is a **public** repository and redistribution/scan rights for the 7 uploaded files are not formally established, all uploaded reference rasters and any contact sheets containing crops of them are kept strictly **private and gitignored** (`journal/private-references/` and `journal/private-renders/`).

We empirically benchmarked compact archival formats via `deplume ingest-refs` across all 7 references (including `IMG_7882.webp`, which was actually a `1,496 KB` RGBA PNG with a `.webp` extension):

| Reference ID | Dimensions | Source Format & Size | JPEG Q90 (4:4:4) | JPEG Q88 (4:4:4) & PSNR | WebP Q88 & PSNR | Optimized PNG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ref_01_img_7833` | 1646×1637 | JPEG 290.1 KB | 279.1 KB | 261.6 KB (**48.77 dB**) | 121.3 KB (44.54 dB) | 1062.8 KB |
| `ref_02_img_7873` | 736×499 | JPEG 113.3 KB | 96.3 KB | 91.3 KB (42.30 dB) | 74.0 KB (42.56 dB) | 328.3 KB |
| `ref_03_img_7874` | 1083×849 | JPEG 158.6 KB | 134.2 KB | 128.4 KB (**47.15 dB**) | 87.6 KB (44.63 dB) | 484.8 KB |
| `ref_04_img_7875` | 1024×743 | JPEG 127.5 KB | 115.5 KB | 107.3 KB (**48.77 dB**) | 64.3 KB (42.80 dB) | 560.7 KB |
| `ref_05_img_7876` | 2000×1379 | JPEG 409.2 KB | 439.5 KB | 408.6 KB (**46.13 dB**) | 195.9 KB (42.59 dB) | 2216.2 KB |
| `ref_06_img_7877` | 736×503 | JPEG 107.9 KB | 96.5 KB | 92.6 KB (**43.85 dB**) | 75.6 KB (40.66 dB) | 509.2 KB |
| `ref_07_img_7882` | 1024×676 | PNG 1496.0 KB | 233.2 KB | 213.0 KB (37.02 dB) | 129.7 KB (38.69 dB) | 1225.1 KB |
| **Total** | — | **2702.6 KB** | **1394.3 KB** | **1302.8 KB** | **748.4 KB** | **6387.1 KB** |

**Finding:** **Progressive RGB JPEG at Q=88–90 with 4:4:4 chroma subsampling (`subsampling=0`)** is the best standardized format here:
- **4.6× smaller than optimized PNG** (`1.39 MB` vs `6.39 MB`).
- **+2 to +6 dB higher PSNR than lossy WebP Q88** on 5 of 7 high-contrast hairline calligraphy specimens (4:4:4 chroma avoids ringing/blurring around 1–2 px dark hairlines on cream paper).
- Universal compatibility across browsers, GitHub previews, and imaging tools.

---

## 3. Architecture & Language Choice

`deplume` is implemented as a **clean standalone Python 3.12 package + CLI (`src/deplume/`)**, backed by C/C++-accelerated numerical libraries (`numpy`, `scipy`, `shapely`, `scikit-image`, `cairosvg`, `skia-pathops`) and an optional compiled **Rust `img2bez` outline front-end** adapter.

Why Python + optional native `img2bez` rather than pure Rust or C++:
- Inverse procedural modelling combines image processing (morphological illumination normalization, supersampled EDT, skeleton topology), combinatorial crossing optimization, curve fitting, ellipse/fan clustering, and rich diagnostic visualization. Python's scientific geometry stack delivers sub-second runtime per flourish while remaining immediately readable, testable, and scriptable.
- The editable document format (`.deplume.json`, `schema_version = "deplume.v1"`, validated by Pydantic v2 and documented in [`docs/format.md`](../docs/format.md)) is completely language-agnostic and ready for future Rust/WASM or interactive canvas front-ends.

---

## 4. Investigation of Existing Tools & Literature

| Tool / Paper | Role & License | Empirical Findings in This Investigation |
| --- | --- | --- |
| **`img2bez` 0.1.0** (`fontgarden/img2bez`, Rust, Apache-2.0/MIT) | Outline front-end & static outline comparator | Compiled cleanly from source (`cargo build --release`). Excellent static outlines on clean medium/bold curves (`IoU=0.932`, `20 seg` on `thick_crosses_hairline`), and works via `deplume recover --frontend img2bez` (`IoU=0.906`, `100%` pairing on `thick_crosses_hairline`). **Limitation on flourishes:** font-oriented contour cleanup breaks or collapses sub-1.5 px hairlines and tiny inner loop counters on dense flourishes (`ornamental_bird_flourish --frontend img2bez` drops loop survival from `100%` to `0%` and pairing from `93%` to `47%`; on `eagle_breast_whorl` crop `IoU` drops to `0.242` vs `deplume`'s `0.598`). `--profile photo` destroys hairlines completely (`IoU=0.075` on bird flourish; crashes/empty on `elliptical_loop_train`). |
| **`StrokeStyles`** (Berio et al., *ACM TOG* 2022, `autograff-devel/strokestyles`, GPLv3) | Filled-stroke decomposition comparator | Inspected full source (`stroke_decomposition.py`, `cocircularity.py`, `junctions.py`, `INSTALL.md`). Strong geometric principles: Curvilinear Shape Features (CSFs), concavity links, salience-ratio spur pruning, and Ernst (2012) / Yen & Finkel (1998) co-circularity association fields. **Deployment & domain barriers:** hard-depends on 4 legacy repos (`cautograff`, `autograff`, `csfs`, `strokestyles`), CMake 2.8.3 / C++11 / Armadillo / Boost / OpenCV / SWIG / MPFR, and `scikit-geometry` (CGAL conda-only, unavailable on PyPI / Python 3.12). Algorithmically tailored to equal-width typographic font stems (`shape_size=150`), without width-ratio crossing discrimination, uncertainty preservation, or procedural loop/fan rules. We explicitly adopted its co-circularity and salience-pruning insights and tested tangent/co-circularity without width continuity as **Rejected Model B**. |
| **`LineDrawer` & `SketchKit`** (Huang, Guan & Wang, *Computers & Graphics* 2025, HKUST-GZ CISLab) | Neural stroke process & ordering literature | `SketchKit` wraps `LineDrawer` and `DeepVecSIG24` (Chuan et al., SIGGRAPH 2024). Key conceptual alignment: `LineDrawer` explicitly rejects single-ground-truth topology at ambiguous crossings and models multiple plausible stroke decompositions. **Domain mismatch:** trained on 512×512 GPU patches of anime line art (RTX 4090), where 1–2 px Spencerian hairlines and 10:1 pointed-pen pressure contrasts disappear under downsampling and no explicit editable width/procedural rule representation is recovered. |
| **`centerline-fonts` 0.0.1** (`ChristianHartmann/centerline`) | Voronoi medial-axis `(x,y,r)` comparator | Tested live on `thick_crosses_hairline` (via temporary OTF from `img2bez`): emits **4 fragmented Voronoi branches (`frag=2.00×`, 70 spans, 94 control points)** instead of 2 intact strokes — no H-junction collapsing, no crossing pairing, no occluded width bridging, and no independent stroke editability. |
| **`potrace` 1.16** & **`vtracer` 1.1.0** | Static outline baselines | `potrace -O 0.2` achieves high silhouette overlap (`IoU=0.959` on `thick_crosses_hairline`, `0.934` on `ornamental_bird_flourish`), and `vtracer 1.1.0` achieves `0.851`/`0.831`, yet both yield **0% crossing separation, 0% independent stroke editability, and 0% procedural parameter control**. |
| **Inverse Procedural Modelling (IPM)** (Šťava et al. 2010/2014; Guo et al. 2020; Riso et al. pOp/pEt) | Repeated curve / grammar inference | Inspired `deplume.ipm`'s transformation-space neighbor clustering for `LoopTrainRule`, concentric scale-ratio grouping for `NestedWhorlRule`, and graded root-anchor chaining for `FeatherFanRule`. |

---

## 5. Quantitative Benchmarks (Beyond Silhouette Overlap)

Full raw results are recorded in [`benchmark_results.json`](benchmark_results.json) (reproducible via `python scripts/run_benchmarks.py`).

### 5.1 Synthetic Known-Trajectory Suite (`deplume` Full vs `img2bez` Front-End)

| Specimen | Method | IoU@0.5 | BD mean (px) | Strokes (rec/gt) | Spine Chamfer (px) | Width MAE (px) | Occluded Width MAE (px) | Crossing Pair Top-1 | Mean Entropy $H$ (Amb) | Loop Survival | Inferred IPM Rules |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `thick_crosses_hairline` | **`deplume` (raster)** | **0.943** | **0.33** | **2/2** | **1.12** | **0.27** | **0.28** | **100%** (2/2) | 0.038 (0) | — | 0 |
| `thick_crosses_hairline` | `deplume` (`img2bez` FE) | 0.906 | 0.65 | 2/2 | 1.40 | 0.36 | 0.22 | 100% (2/2) | 0.038 (0) | — | 0 |
| `symmetric_ambiguous_crossing` | **`deplume` (uncertainty)** | 0.851 | 0.34 | 3/2 | 1.21 | 0.27 | 0.88 | 0%* | **0.500 (2/2 amb)** | — | 0 |
| `elliptical_loop_train` | **`deplume` (raster)** | 0.692 | 0.57 | **8/8** | **0.59** | **0.27** | — | — | 0.000 (0) | **100%** (8/8, cMAE 0.18 px) | **1 `LoopTrainRule`** (8/8 claimed) |
| `elliptical_loop_train` | `deplume` (`img2bez` FE) | 0.695 | 0.56 | 8/8 | 0.61 | 0.39 | — | — | 0.000 (0) | 100% (8/8) | 0 |
| `feather_plume_fan` | **`deplume` (raster)** | **0.926** | **0.31** | **7/7** | **0.83** | **0.25** | **0.23** | **100%** (4/4) | 0.034 (0) | — | **2 `FeatherFanRule`** |
| `ornamental_bird_flourish` | **`deplume` (raster)** | **0.912** | **0.34** | **32/32** | **0.68** | **0.32** | **0.32** | **93%** (14/15) | 0.123 (2) | **100%** | **1 LoopTrain + 1 Whorl + 2 Fans** |
| `ornamental_bird_flourish` | `deplume` (`img2bez` FE) | 0.879 | 0.64 | 32/32 | 0.86 | 0.72 | 1.04 | 47% | 0.168 (3) | 0% | 0 |
| `dense_crosshatch_negative` | **`deplume` (negative case)** | 0.869 | 0.27 | 24/24 | 0.46 | 0.14 | 0.15 | 83% (45/54) | 0.118 (**9 amb**) | — | 2 fans |

*\*On `symmetric_ambiguous_crossing`, two equal-width kissing curves share a long grazing tangent contact; `deplume` appropriately flags **100% (2/2)** of the junction sites as `ambiguous=True` with normalized Shannon entropy `H = 0.500` (`p = [0.61, 0.38]`) rather than fabricating certainty.*

### 5.2 Independent Editability Verification (`thick_crosses_hairline`)

After recovering `thick_crosses_hairline` from its raster alone (`2/2` strokes, `100%` pairing), translating and thickening **only** the recovered thick sweep (`dx=+22, dy=-28, pressure=1.45×`) produced:
- **Thick sweep mean displacement:** `26.077 px`
- **Fine hairline spine drift:** **`0.000000 px`**
- **Fine hairline width drift:** **`0.000000 px`**

### 5.3 Rejected Models & External Comparators (`thick_crosses_hairline`)

| Model / Tool | Status | IoU@0.5 | Strokes (rec/gt) | Frag Ratio | Intact Recall | Occ Width MAE (px) | Pair Top-1 | Mean $H$ | Independent Edit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`deplume` Full** | **Accepted** | **0.943** | **2/2** | **1.00×** | **100%** | **0.28** | **100%** | **0.038** | **Yes (0.000 px drift)** |
| Rejected A: No Junction Clustering | Rejected | 0.912 | 4/2 | 2.00× | 50% | **3.44** | 50% | 0.156 | No (hairline shattered) |
| Rejected B: No Width Continuity Cost | Rejected | 0.943 | 2/2 | 1.00× | 100% | 0.28 | 100% | 0.128 (3.4× higher) | Fragile on shallow grazing |
| Rejected C: No Occluded Width Bridge | Rejected | 0.897 | 2/2 | 1.00× | 100% | **3.62** | 100% | 0.038 | Bulges inside crossing |
| `centerline-fonts` 0.0.1 (Voronoi) | Comparator | — | 4/2 | 2.00× | — | — | 0% | — | No (70 raw spans) |
| `img2bez` 0.1.0 (`clean`, acc=0.5) | Comparator | 0.932 | outline only (2c/20seg) | — | — | — | 0% | — | No |
| `img2bez` 0.1.0 (`photo`) | Rejected/Neg | 0.526 | outline only (1c/17seg) | — | — | — | 0% | — | No (dissolves hairline!) |
| `potrace` 1.16 (`-O 0.2`) | Comparator | 0.959 | outline only | — | — | — | 0% | — | No |
| `vtracer` 1.1.0 (bw spline) | Comparator | 0.851 | outline only | — | — | — | 0% | — | No |

### 5.4 Real Historical Flourish Crops (Private References — Numeric Summary)

Six diagnostic crops from the private standardized historical references were evaluated head-to-head against `img2bez --profile clean` (contact sheets retained locally in gitignored `journal/private-renders/`):

| Crop ID | Motif | Crop Size | `deplume` Strokes | Crossings (Amb) | `deplume` IoU | `deplume` BD mean | `img2bez` Clean IoU | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dennis1896_wing_loops` | Wing loop train + bold sweeps | 640×463 | 54 | 61 (6) | **0.819** | **0.43 px** | 0.799 | Adaptive illumination strips sepia paper & bleed-through; bold sweeps separate cleanly from intersecting ovals |
| `dennis_plume_fan` | Graded bold plume fan + curls | 563×221 | 56 | 11 (3) | **0.813** | **0.51 px** | 0.776 | All primary curved plumes recovered as distinct colored strokes |
| `eagle_breast_whorl` | Concentric breast whorl + coils | 279×160 | 97 | 57 (14) | **0.598** | **0.52 px** | 0.242 | `img2bez` loses thin loops at 279px crop resolution; `deplume` preserves core ovals and flags 14 dense intersections |
| `swan_scroll_sweep` | Bold S-scroll + hairline tendrils | 390×253 | 58 | 21 (2) | **0.687** | **0.87 px** | 0.516 | Rejected Global Otsu shatters fine tendrils; adaptive alpha preserves them |
| `velde_spiral_initial` | 1605 intersecting spiral initial | 379×284 | 25 | 49 (2) | **0.755** | **0.40 px** | 0.733 | Monumental outer spiral & inner figure-8 disentangled across 49 crossings |
| `crosshatch_swan_negative` | **Negative case**: dense cross-hatch | 294×211 | 172 | 144 (**33**) | 0.597 | 0.63 px | 0.483 | Stress test: 144 junctions (33 flagged ambiguous) — honest limit of pure 2D monocular thinning |

---

## 6. Visual Evidence (Public Synthetic Contact Sheets)

### 6.1 Inverse Recovery on Synthetic Known-Trajectory Specimens
![Synthetic Recovery Contact Sheet](assets/01_synthetic_recovery_sheet.jpg)

### 6.2 Thick Sweep Crossing Fine Hairline: Disentanglement, Independent Editing & Rejected Models
![Thick Sweep Crossing Hairline Sheet](assets/02_thick_hairline_editability_and_ablations.jpg)

### 6.3 Substantial Ornamental Bird Flourish Reconstruction & Dense Cross-Hatch Negative Case
![Bird Reconstruction and Negative Case](assets/03_bird_reconstruction_and_negative_case.jpg)

### 6.4 Forward Synthesis: Controlled Procedural Variant Family
![Controlled Bird Variants](assets/04_bird_controlled_variants.jpg)

### 6.5 Round-Trip IPM: Raster -> Inferred `LoopTrainRule` -> Controlled Variants
![IPM Roundtrip Variants](assets/05_ipm_roundtrip_variants.jpg)

---

## 7. Honest Limitations & Next Priorities

1. **Long tangential grazing overlaps**: When two equal-width strokes merge tangentially over a distance longer than `max_cluster_bridge_px` (as in `symmetric_ambiguous_crossing`), the skeleton collapses them into a single shared trunk bounded by two T-junctions. `deplume` detects and flags both junctions as ambiguous (`H = 0.500`), but resolving long tangential contacts automatically requires explicit parallel-ribbon splitting or outline-level dual-contour tracking.
2. **Dense cross-hatched lattices & low-resolution scans**: In `crosshatch_swan_negative` (294×211 px, 144 crossings), stroke widths approach 1 px and gaps between hatches are 2–3 px, leading to fragmentation and 33 ambiguous junctions. Higher-resolution source scans (≥1000 px on the flourish) and global stroke-order optimization (e.g., global min-cost flow across adjacent crossings rather than local per-crossing matchings) are the natural next step.
3. **Continuous coils vs discrete loops in IPM**: On historical flourishes (`dennis1896_wing_loops`), overlapping continuous helical coils self-cross into open chains rather than closed cycles, so `ipm.py`'s closed-loop ellipse detector currently captures only isolated closed loops (1–2 per historical crop) while missing self-crossing continuous coils. Adding cycle-basis / self-intersection sub-loop extraction will unlock full IPM rule inference on real historical wing coils.
4. **Crossing hypothesis re-threading persistence**: `deplume resolve-crossing` updates `selected_hypothesis` in `.deplume.json`, while full geometry re-threading currently runs inside `recover.py` (when raw fragments are in memory). Persisting optional raw fragment stubs inside `metadata` when ambiguous crossings exist will allow offline re-threading purely from a saved `.deplume.json`.
