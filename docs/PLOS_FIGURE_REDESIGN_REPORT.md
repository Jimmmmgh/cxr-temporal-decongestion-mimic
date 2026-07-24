# PLOS figure redesign report

Date: 2026-07-23

## Verdict

All six main figures were rejected as a visual set and rebuilt from frozen aggregate outputs. No patient-level records, radiograph pixels, embeddings, predictions, or model weights were used in the redraw.

## Figure-level changes

### Fig 1

- Previous weakness: branch populations and model workflow were compressed into a box chain, making independent analytical roles look partly serial.
- Redesign: explicit one-to-three branching into development, expert benchmark, and clinical validation, followed by a separate paired-image clinical-interval panel.
- Claim boundary shown in the figure: downstream subject separation does not make encoder pretraining MIMIC-independent.

### Fig 2

- Previous weakness: coverage and conditional accuracy were displayed as adjacent bars despite using different denominators; uncertainty was not visually prominent.
- Redesign: separate panels, Wilson 95% confidence intervals, explicit numerators and denominators, and Cohen kappa.
- Interpretation: high conditional accuracy is not misrepresented as high rule coverage.

### Fig 3

- Previous weakness: the principal paired-versus-current comparison was visible, but the matched improvement and its uncertainty were not the visual focus.
- Redesign: absolute macro-AUROC and matched paired-minus-current differences are separated into two aligned panels with patient-clustered bootstrap intervals and sample sizes.

### Fig 4

- Previous weakness: confusion and pooled calibration content was dense, with insufficient distinction between class-specific behavior.
- Redesign: two row-normalized confusion matrices plus class-specific paired-model reliability curves using redundant colors and marker shapes. Multiclass Brier score and top-label ECE are shown without implying that one scalar captures all class behavior.

### Fig 5

- Previous weakness: net-fluid-balance differences and mortality odds ratios were mixed in one forest despite different estimands and evidentiary roles.
- Redesign: a single coherent net-fluid-balance estimand across discovery, later-era testing, incremental adjustment, current-only comparison, subsets, device-focused analyses, and alternate training.
- Scientific emphasis: stable-device restrictions are highlighted because their confidence intervals include zero.

### Fig 6

- Previous weakness: the quartile lines lacked mortality uncertainty and could overstate continuity across four descriptive groups.
- Redesign: net-balance medians with interquartile ranges and mortality percentages with Wilson 95% confidence intervals, explicit pair counts, and unadjusted/descriptive labeling.

## Technical checks

- Six figures at the PLOS double-column target width of 17.3 cm.
- RGB LZW TIFF masters at 600 dpi.
- Vector PDF companions with TrueType fonts.
- Arial/Helvetica typography and minimum designed text size of 6.8 pt.
- Okabe-Ito colorblind-safe palette with redundant marker shapes.
- Color and grayscale contact sheets visually reviewed.
- All figures embedded into Microsoft Word and reviewed on pages 6, 11, 13, 14, 17, and 18.
- OpenXML validation: passed.
- Automated tests: 18 of 18 passed.

## Source data

The folder `figure_source_data_plos_v2` contains aggregate CSV source files for every figure. The redraw script is `scripts/make_plos_figures_v2.py`.
