# When do voice and face share information? Lag-resolved information theory on RAVDESS

Shared information between the face and the voice in emotional speech peaks with the **face about 100 ms ahead of the voice**, in every one of 24 actors. About 78% of that coupling is specific to the individual take, not to the shared sentence. The estimate is nonparametric (KSG mutual information computed with [JIDT](https://github.com/jlizier/jidt)), calibrated against surrogates, and tested with the actor as the unit of replication.

![Surrogate-corrected audio-face mutual information against lag, matched vs mismatched recordings, and the per-actor peak values](results/real/fig_real_lag_profile.png)

*A: surrogate-corrected MI against lag, mean over 24 actors with 95% CI. Blue: audio and face from the same take. Orange: a control that pairs each voice with a different take of the same sentence by the same actor at the same intensity. Green: the difference, which is the take-specific coupling. B: the corrected MI at the peak (τ = −3 frames) for each actor.*

## The question

When someone speaks, the face and the voice move together. This project asks **at what time offset the acoustic signal and the facial-muscle signal share the most information**, whether that offset changes with expressive intensity, and whether information flows more in one direction than the other.

The size and even the existence of a visual lead is contested. Chandrasekaran et al. (2009) report that mouth movements precede the voice by 100–300 ms. Schwartz & Savariaux (2014) argue that this lead holds for isolated syllables and shrinks toward zero in connected speech. Prior estimates use onset timing of single gestures or linear statistics at zero lag (Pearson r, CCA), and do not model the lag; Pedersen et al. (2022) name this as a limitation of their CCA analysis. This study differs in four ways:

1. **Nonparametric, lag-resolved estimate.** The KSG estimator of I(A_t ; V_{t+τ}) is computed at every lag from −12 to +12 frames (±400 ms), so it picks up nonlinear dependence and does not assume a lag.
2. **Calibrated inference.** Every value is corrected against within-recording circular-shift surrogates. The **actor** (n = 24) is the replication unit, not the frame, and the tests are random-effects sign-flip tests over actors.
3. **A controlled intensity manipulation.** RAVDESS records each emotion at *normal* and *strong* intensity, which lets us test whether intensity changes the coupling.
4. **A validation study with known ground truth.** Simulations show when pooled-frame MI inference is and is not calibrated. Autocorrelation alone does not break a naive frame-shuffle test (3.3% false positives at a nominal 6.7%). A recording-level state shared by both signals, with no temporal coupling, does: naive shuffling gives 80/80 false positives, the within-recording circular shift 5/80 (6.2%).

## Data and random variable

- **RAVDESS** audio-visual speech (Livingstone & Russo 2018): 24 actors, 1440 clips. 1434 clips (87,174 frames at 29.97 fps) are analysed; 6 clips are excluded for having fewer than 40 speech frames (`data/exclusions.csv`).
- **A_t** is a 2-D PCA state of {RMS dB, log spectral centroid, log bandwidth, MFCC1} (91.0% of variance). **V_t** is a 3-D PCA state of five OpenFace 2.2 action-unit intensities (AU01, 04, 06, 12, 25; 78.6% of variance). Both are z-scored within actor.
- **Lag convention.** Pairs are (A_t, V_{t+τ}). **τ < 0 means the face sample comes first.** One frame is 33.4 ms.
- Every preprocessing and inference rule was fixed before the analyses it governs and is listed in [`PREREG.md`](PREREG.md), with a changelog of every later change and every post-hoc label. The plan was frozen in the project log, not deposited with an external registry.

## Headline results

Primary run: dynamic-AU model, 99 surrogates per actor and lag.

| Question | Result | How robust |
|---|---|---|
| **H2**: does the information depend on lag? | Yes. Peak at **τ = −3 frames (about 100 ms, face first)**, 95% CI [−3, −2]. Corrected MI at the peak is 0.158 nats, positive in 24 of 24 actors. Holm p = 3e-5. | The peak is −3 across KSG k = 3/4/8, a doubled Theiler window and added noise. The Gaussian estimator puts it at −2. It replicates with static AU models (peak −2, profile correlation 0.93). The cast-half split gives −3 and −2. All 25 lags stay significant after subtracting the worst-case null bias (0.0063 nats). |
| **H1**: do aligned audio and AU features share information? | 18 of 25 audio × AU pairs after BH-FDR. Holm p = 5e-4. Strongest: spectral centroid × AU25 (lips part), 0.037 nats. | Static AU models: 14 of 25. |
| **H3**: is the coupling weaker at strong intensity? | Strong < normal, p = 2.4e-3 (length-matched: p = 5.5e-4). The timing of the peak does not change (p = 0.86). | **Fragile.** Under static AU models it falls to p = 0.18, and that test is underpowered (power about 0.20), so it is inconclusive, not null. |
| Is the coupling shared script or take-specific? | About 22% of the peak coupling survives in the mismatched-take control, so about 78% is specific to the actual take. The control has no peak at −3. | Replicated with static AU models (15% shared). |
| **Transfer entropy** (exploratory) | Short-delay information flows in both directions. There is no resolvable net direction (net V→A − A→V = −0.0015 nats, p = 0.31 with matched embeddings). With per-direction automatic embedding the net difference looked significant (p = 6e-5); that was an embedding artefact. | Gate failed: effective sample size is below 500 per actor (face median 334) and the A→V estimate moves by up to 41% across k. We make **no directional or causal claim**. |

Read the table with these limits in mind:
- Precedence is not causation. A simulated common drive with no causal arrow reproduces the same lag pattern (E3), so "the face leads" is a statement about predictive timing.
- The audio/video sync of the source clips cannot be verified beyond about one frame (33 ms). A one-frame offset matters, because the peak is only 2–3 frames from zero: the sign of the result is safe, its exact value is not.
- R7 (emotion-resolved analysis) was dropped because the per-emotion cells are too small.

## Repository layout

```
code/             all analysis code (every IT quantity goes through jidt_wrap.py → JIDT)
data/             exclusion lists (the derived feature tables are not published; see Licences)
results/          group-level JSON outputs and figures from the real-data runs, the null calibration (R0)
                  and the validation study (E1–E3)
figures/          validation-study figures (E1–E3)
PREREG.md         analysis plan with versioned changelog
```

Key code files:

| File | Purpose |
|---|---|
| `code/jidt_wrap.py` | The only place JIDT is called: KSG and Gaussian MI, univariate TE, lag profiles, circular-shift surrogates, Theiler window selection. |
| `code/features.py`, `preprocess.py`, `extract_features_local.py`, `run_openface.py`, `audio_qc.py` | Audio and AU feature extraction, validity rules, z-scoring, PCA. |
| `code/analysis_main.py`, `analysis_group.py` | Per-actor lag profiles with surrogates, then H1–H3 and the robustness checks R1–R3. |
| `code/analysis_h3_matched.py`, `extra_checks_real.py`, `power_R5.py`, `calib_null_real.py`, `diag_bias.py`, `diag_design.py` | Length-matched H3 (R8), extra checks, power (R5), null calibration on real data (R0) and its bias diagnostics. |
| `code/analysis_te.py`, `analysis_te_group.py` | Delay-resolved transfer entropy and its gate (including the matched-embedding run R9). |
| `code/validation_E*.py`, `synth.py` | Estimator validation on simulations with known truth. |
| `code/fig_*.py` | Figures. |

## Setup

Results were produced with Python 3.13.2 on Windows 11, Java 26.0.2.1, ffmpeg 8.1.2 and the JIDT 1.6.1 jar.

- `pip install -r requirements.txt` (exact versions pinned).
- A Java runtime on PATH (JPype starts a JVM to load JIDT).
- `ffmpeg` on PATH (for the audio).
- **JIDT jar.** Download the 1.6.1 distribution from the [JIDT releases](https://github.com/jlizier/jidt/releases) and place `infodynamics.jar` at `lib/infodynamics.jar`, or set `JIDT_JAR` to its path. It is not committed here.
- **OpenFace 2.2** ([download](https://github.com/TadasBaltrusaitis/OpenFace)), only if you re-extract AUs from the videos.
- **RAVDESS** speech video (`Video_Speech_Actor_01..24`) from [Zenodo](https://doi.org/10.5281/zenodo.1188976) (CC BY-NC-SA 4.0). It is not redistributed here.

Check the environment first: `python code/setup_check.py`

## Reproduce

Run from the repository root. Paths are written for PowerShell; swap `\` for `/` elsewhere.

```powershell
# 0. Audio-only QC that froze the minimum-speech-length rule (no face data involved)
python code\audio_qc.py --ravdess dataset\Video_Speech_Dataset --out results\audio_qc.csv --procs 4

# 1. OpenFace AUs (slow, resumable). Run --smoke first on one clip. The static pass is the R4 sensitivity check.
python code\run_openface.py --ravdess dataset\Video_Speech_Dataset --of-dir OpenFace_2.2.0_win_x64 --out of_csv --procs 6
python code\run_openface.py --ravdess dataset\Video_Speech_Dataset --of-dir OpenFace_2.2.0_win_x64 --out of_csv_static --au-static --procs 6

# 2. Features (dynamic = primary, static = R4)
python code\extract_features_local.py features --ravdess dataset\Video_Speech_Dataset --of-out of_csv --out data\ravdess_features.csv.gz --procs 4
python code\extract_features_local.py features --ravdess dataset\Video_Speech_Dataset --of-out of_csv_static --out data\ravdess_features_static.csv.gz --procs 4

# 3. Primary analysis (about 2 h on 4 cores; resumable), group statistics, and the static-AU replication (R4)
python code\analysis_main.py --features data\ravdess_features.csv.gz --out results\real --S 99 --S_sub 40 --procs 4
python code\analysis_group.py results\real
python code\analysis_main.py --features data\ravdess_features_static.csv.gz --out results\real_static --S 99 --S_sub 40 --procs 4
python code\analysis_group.py results\real_static

# 4. Robustness: length-matched H3 (R8), extra checks, power (R5)
python code\analysis_h3_matched.py --features data\ravdess_features.csv.gz --main results\real --B 3 --S 40 --procs 4
python code\extra_checks_real.py results\real
python code\power_R5.py results\real results\R5_power.json

# 5. Exploratory transfer entropy, then the matched-embedding run (R9)
python code\analysis_te.py --features data\ravdess_features.csv.gz --out results\te --S 30 --procs 4
python code\analysis_te_group.py results\te results\real\calibration.json
python code\analysis_te.py --features data\ravdess_features.csv.gz --out results\te_matched --S 30 --procs 4 --fixed 3 1
python code\analysis_te_group.py results\te_matched results\real\calibration.json

# 6. Null calibration on real marginals (R0): 2 batches x 20 replicates, 8 actors each, S = 15
python code\calib_null_real.py data\ravdess_features.csv.gz <seed> 20 15 8 results\R0\part1.json

# 7. Validation on simulations (E1-E3); E2 ran as 2 x 60 replicates (S = 29), E2b as 2 x 40 (S = 39)
python code\validation_E1_E3.py
python code\validation_E3_diagnostics.py
python code\validation_E2.py <seed> 60 29 results\E2\part1.json
python code\validation_E2b.py <seed> 40 39 results\E2b\part1.json <offset_sd>

# 8. Figures
python code\fig_real_main.py results\real results\real\fig_real_lag_profile.png
python code\fig_static_compare.py results\real results\real_static results\real_static\fig_static_compare.png
python code\fig_te.py results\te results\te_matched results\te_matched\fig_te_final.png
python code\fig_validation.py
```

The seeds of the R0, E2 and E2b batches and the E2b offset SD were not recorded, so those runs reproduce in distribution, not bit for bit; their raw outputs are committed in `results/R0`, `results/E2` and `results/E2b`. To test the pipeline without the dataset, `code/make_fake_ravdess.py` writes a synthetic feature table with planted ground truth. It is a pipeline test only and must never be reported as a finding.

## Limitations

- **One corpus, acted speech.** Two sentences, 24 actors, no independent replication. A second corpus, ideally spontaneous speech with verified A/V sync, is the next step.
- **Pooled frames are not independent samples.** The Theiler window, within-recording circular-shift surrogates and actor-level inference address this, but the effective sample size is much smaller than the frame count.
- **The Theiler window is capped.** The rule picks W = 2 × the integrated autocorrelation time, capped at 15 frames, and the cap binds (the uncapped value would be up to 28). Short clips also get a reduced surrogate-shift margin. Both are documented in `PREREG.md`.
- **Null calibration on real data is imperfect.** On real recordings with no true coupling (R0) the pipeline gave 4/40 false positives (10%, 95% CI 2.8–23.7%). Follow-up tests found no demonstrable bias, but up to 0.006 nats cannot be excluded, so every headline result is re-tested with that bias subtracted.
- **Corrected MI stays positive at every lag, including ±400 ms.** H2 is evidence that the coupling has a peaked profile, not that coupling is absent away from the peak.
- **Results depend on the AU model.** H2 survives the switch from dynamic to static AU models; H3 does not.
- **PCA chooses what is measured.** Face PC1 is smile/cheeks, not the mouth-opening component that carries the strongest raw-feature coupling (H1).
- **Post-hoc statistics are labelled.** The TE net-direction test and the E-1 face-first asymmetry are post hoc or exploratory.
- **No systematic literature review** was done; the framing rests on the papers cited below.

## Licence and acknowledgements

- Code in this repository: [GPL-3.0](LICENSE).
- JIDT is GPL-3.0, OpenFace is licensed for non-commercial academic use, and RAVDESS is CC BY-NC-SA 4.0. Feature tables derived from RAVDESS are not published here; respect these terms if you redistribute any of them or derived data.
- The project began as coursework in CSYS5030 (Information Theory and Self-Organisation) at the University of Sydney. All information-theoretic estimation uses JIDT (Lizier 2014).
- Anthropic's Claude assisted with code, analysis and drafting. The author reviewed all design choices, results and interpretation.

If you use this work, please cite it via [`CITATION.cff`](CITATION.cff).

## References

- Baltrušaitis, T., Mahmoud, M., & Robinson, P. (2015). Cross-dataset learning and person-specific normalisation for automatic action unit detection. *11th IEEE International Conference on Automatic Face and Gesture Recognition (FG)*.
- Baltrušaitis, T., Zadeh, A., Lim, Y. C., & Morency, L.-P. (2018). OpenFace 2.0: Facial behavior analysis toolkit. *13th IEEE International Conference on Automatic Face and Gesture Recognition (FG)*, 59–66. https://doi.org/10.1109/FG.2018.00019
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289–300.
- Chandrasekaran, C., Trubanova, A., Stillittano, S., Caplier, A., & Ghazanfar, A. A. (2009). The natural statistics of audiovisual speech. *PLoS Computational Biology*, 5(7), e1000436. https://doi.org/10.1371/journal.pcbi.1000436
- Hershey, J., & Movellan, J. (1999). Audio vision: Using audio-visual synchrony to locate sounds. *Advances in Neural Information Processing Systems*, 12, 813–819.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Kozachenko, L. F., & Leonenko, N. N. (1987). Sample estimate of the entropy of a random vector. *Problems of Information Transmission*, 23(2), 95–101.
- Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). Estimating mutual information. *Physical Review E*, 69(6), 066138. https://doi.org/10.1103/PhysRevE.69.066138
- Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). *PLOS ONE*, 13(5), e0196391. https://doi.org/10.1371/journal.pone.0196391
- Lizier, J. T. (2014). JIDT: An information-theoretic toolkit for studying the dynamics of complex systems. *Frontiers in Robotics and AI*, 1, 11. https://doi.org/10.3389/frobt.2014.00011
- Pedersen, N. F., Dau, T., Hansen, L. K., & Hjortkjær, J. (2022). Modulation transfer functions for audiovisual speech. *PLoS Computational Biology*, 18(7), e1010273. https://doi.org/10.1371/journal.pcbi.1010273
- Ragwitz, M., & Kantz, H. (2002). Markov models from data by simple nonlinear time series predictors in delay embedding spaces. *Physical Review E*, 65(5), 056201. https://doi.org/10.1103/PhysRevE.65.056201
- Schreiber, T. (2000). Measuring information transfer. *Physical Review Letters*, 85(2), 461–464. https://doi.org/10.1103/PhysRevLett.85.461
- Schwartz, J.-L., & Savariaux, C. (2014). No, there is no 150 ms lead of visual speech on auditory speech, but a range of audiovisual asynchronies varying from small audio lead to large audio lag. *PLoS Computational Biology*, 10(7), e1003743. https://doi.org/10.1371/journal.pcbi.1003743
- Theiler, J. (1986). Spurious dimension from correlation algorithms applied to limited time-series data. *Physical Review A*, 34(3), 2427–2432. https://doi.org/10.1103/PhysRevA.34.2427
