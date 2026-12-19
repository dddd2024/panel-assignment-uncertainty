# Assignment uncertainty in majority-panel evaluation

This repository provides the computation code, archived model outputs and derived results for paired comparisons of human and classifier-assisted majority panels. The comparison holds ratings and classifier predictions fixed. Variance is over assignments of people to items. All changes are relative to the stated reference assignment within a panel size.

## Inspect the results without running a model

1. Download the repository or clone it with Git. Run `python -B check_files.py` at its root to verify the SHA-256 manifest using the Python standard library.
2. Read [the table entries](tables/article-cells.csv), [the figure values](tables/plot-data.csv) and [their descriptions](tables/description.md). Counts use items and variances use squared items. Figure coordinates for variance changes use a factor of 1,000.
3. Look up the values in the JSON records described below. The model outputs use ordinal positions. They contain no claim text or human responses.
4. To reconstruct vote-level calculations, obtain the four public inputs separately under their respective terms. See [data access](#data-access) for exact paths. Archived classifier outputs suffice.

## File map

* [records](records/) contains 17 computational results and two model output files. Each model file records 120 items under two response orders.
* [original](original/) contains the study programs. [plot_article.py](plot_article.py) draws the final figures from stored values.
* [Public input manifest](provenance/public-inputs.json) gives the exact source revision, file names and checksums. Preserve line endings when acquiring inputs.
* The programs use zero-based row and class indices. Endpoint names `all`, `low` and `high` denote the total, lower-reference and upper-reference subsets.

## Locating the quantitative comparisons

* For the preselected three-seat comparison, use `MEASURED.json → 3 → Qwen3-1.7B → all`. Each of `paired`, `human` and `mixed` contains `uniform`, `preselected` and `minimum_overlap`. Recover the covariance as (mixed variance + human variance − paired variance) / 2, using unrounded values. This comparison uses the preselected pure class. The later lottery A has different weights.
* In `BALANCED.json → 3`, index `multiplicities` by `minimum_overlap`. Classes 0, 1 and 8 have 30, 240 and 240 matrices. Combine their points in `FACES.json → all → support` with these normalized counts for the minimum-overlap comparator. The third coordinate of each support record instead gives the matching lottery's weight. Both rules use the same human minimizers.
* The fixed-load example uses `original/boundary.py` and `records/BOUNDARY.json`. The common-roster example uses `original/sharp.py` and `records/SHARP.json`. Their guarantees on the original committees differ.
* The six matched lower bounds are at `MINIMAX.json → seat count → endpoint → same endpoint → lower_witness`. The class weights are recorded in ISOLATE.json. These bounds concern paired variance. The different positive laws for mixed variance and the adjusted contrast J appear in `ISOLATE.json`.
* In the five-seat transfer study, `FIVE_EQUALIZER.json → high` concentrates all mass on wave 1, the upper endpoint and zero error bits. It rules out strict improvement in every coordinate. The `joint` record, with positive fair mass in all 12 wave–endpoint cells, also rules out weak improvement everywhere with a strict gain somewhere. The independent checker in `original/audit_certificate.py` checks the joint certificates at both sizes. The single-endpoint records in `CHECK_TRANSFER.json` and `FIVE_EQUALIZER.json` come from the corresponding search programs' internal checks.

## Scope of the input checks

The development reader checks 20 complete blocks, 200 workers and 60 upper references overall. The secondary reader checks the votes, references and statement order. The numerical results use the actual item masks. They do not require an equal number of upper and lower items in every block.

The transfer reader checks the source and claim keys, scale mapping, unique ratings and worker grouping in the four selected primary sets. The earlier comparison of claim identifiers and exact processed statement strings across the two releases was done before the transfer analysis. It is not performed by `transfer.py`. It can be inspected in the original release tables using the source and fact-check identifier together, and the processed statement field separately. It does not exclude paraphrases, common subject matter or shared workers across releases.

## Data access

The [release snapshot](https://github.com/KevinRoitero/crowdsourcingTruthfulness/tree/4c82057ae8565322eec1d4649175dad440ca4c68) is fixed at `4c82057ae8565322eec1d4649175dad440ca4c68`. Preserve the original bytes, including line endings and encoding. See [SIGIR2020 rights](https://github.com/KevinRoitero/crowdsourcingTruthfulness/blob/4c82057ae8565322eec1d4649175dad440ca4c68/SIGIR2020/RIGHTS.md) and [PAUC2021 rights](https://github.com/KevinRoitero/crowdsourcingTruthfulness/blob/4c82057ae8565322eec1d4649175dad440ca4c68/PAUC2021/RIGHTS.md). The original studies are [Roitero et al. 2020](https://doi.org/10.1145/3397271.3401112) and [Roitero et al. 2023](https://doi.org/10.1007/s00779-021-01604-6).

| Path relative to snapshot | Local name inside the input directory |
|---|---|
| SIGIR2020/DataFrame/workers_answers.csv | answers.csv |
| SIGIR2020/PolitiFact-Ground_Truth.csv | reference.csv |
| PAUC2021/DataFrame/workers_answers.csv | worker-pauc.csv |
| PAUC2021/PolitiFact-Ground_Truth.csv | reference-pauc.csv |

This repository does not redistribute source statements, worker identifiers, ratings, personal attributes, written reasons or search activity. Do not attach downloaded source tables to the archive. The binary split is between Mostly False and Half True.

## Reproducing the presentation

Run `python plot_article.py rendered` from this directory with Matplotlib installed. The renderer reads only MINIMAX, TRADEOFF and TRANSFER. It produces two 119 mm vector figures in PDF and EPS, and a CSV. The article used Matplotlib 3.11.2 with Arial. The fallback font is DejaVu Sans. Font availability, metadata and local software can change file bytes. Compare the CSV values. The original study plotting programs `plot_joint.py` and `plot_transfer.py` describe the earlier SVG layout and read JSON beside those scripts. They are retained for provenance. The present figures use the standalone renderer.

### Figure software and provenance

The plots were drawn locally from the same archived fractions as the preceding layout. Figure preparation used the [K-Dense scientific-visualization skill](https://github.com/K-Dense-AI/scientific-agent-skills/tree/157fc7be3a4b6784821be0b58fa19d69b26990e0/skills/scientific-visualization) for guidance, palette screening and metadata checks. The library is described by Kassis T, Agarwal V, He Y, Patel D and Brueckner AM (2026), [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065). [AgentFigureGallery](https://github.com/Dsadd4/AgentFigureGallery/tree/0b55f26fd575a00b5ebacb619d953b0a008e0126) supplied visual references for line styles and aligned panels. No third-party gallery images or plotting scripts are embedded. Reproducing the two figures requires only Matplotlib and the supplied records.

## Reproducing the analysis from the fixed records

The following guide documents the procedure for independent readers. Work on copies. Never redirect output into the archived input directory. The archived CPU comparison used Python 3.12.12 with NumPy 2.5.3 or 2.5.5, SciPy 1.18.1, pandas 3.0.6 and SymPy 1.14.0. Use a single BLAS thread for comparability. The model-generation program and the two legacy plotting programs are outside the CPU procedure below. The other programs accept one positional input directory and write JSON to standard output.

1. Create distinct input and result directories. Place the four byte-preserved CSVs and copies of the 19 JSON files from `records/` directly in the input directory. Input hashes are in `provenance/public-inputs.json`. This arrangement lets a reader check a step against its archived dependencies, including the pinned policy inputs for the transfer test, independently of solver tie-breaking in a new environment.
2. For example, with a populated directory called `input` and an empty directory called `results`, the independent cross-wave certificate check uses `python -B original/audit_certificate.py input > results/CERTIFICATE.json` in a UTF-8 shell. The command needs NumPy and the standard library, the two PAUC files and the archived BALANCED, CHECK_TRANSFER and FIVE_EQUALIZER records. It reads all 64 block columns through the stored probability weights.
3. For other calculations use the mapping below. When testing a whole chain, compare each newly generated result with the archived scientific fields before allowing it to feed another step. Preserve the two model records unchanged. The original bytes of BALANCED, ISOLATE and TRADEOFF must be present as the transfer policy inputs, since `transfer.py` checks all three digests. If a timing-only variant of BALANCED is used in the development chain, keep the frozen BALANCED in `input/archive/` as required by `measured.get`. Use the frozen version for `data_check.py`.
4. Compare all integer counts, rational weights, class orders, scientific outputs and probability support. Timing fields may differ. Hashes of dependencies that include timings must be traced to the actual files used. Different solver supports require fresh verification of feasibility and exact bounds. A numerical status code is insufficient.

| Program in original/ | Expected JSON stem | Purpose |
|---|---|---|
| balanced.py | BALANCED | Template family, multiplicities, preselected class and bounds |
| measured.py | MEASURED | Model columns, controls and original draw diagnostics |
| mixtures.py | MIXTURES | Candidate supports, spread search and unmatched controls |
| isolate.py | ISOLATE | Matched role statistics, decomposition and equalizers |
| verify.py | VERIFIED | Independent orbit and hypergeometric checks |
| identities.py | IDENTITIES | Fair-column identity and overlap coefficients |
| order_effects.py | ORDER_EFFECTS | Completion ranges using archived contrasts |
| minimax.py | MINIMAX | Rational lower witnesses for each endpoint |
| tradeoff.py | TRADEOFF | Three-seat joint optimum and five-seat feasible rule |
| faces.py | FACES | Three-seat geometry and nonzero coefficients |
| boundary.py | BOUNDARY | Fixed named loads at four odd sizes |
| sharp.py | SHARP | Five-seat templates, nonexchangeable rows and finite width checks |
| data_check.py | DATA_CHECK | Alternative development reader and integrity checks |
| transfer.py | TRANSFER | Fixed rules and controls on the selected worker sets |
| check_transfer.py | CHECK_TRANSFER | Separate policy checks and fair-column certificates |
| five_equalizer.py | FIVE_EQUALIZER | Positive weight construction for five seats |
| audit_certificate.py | CERTIFICATE | Rational verification of both joint certificates |

`cohort.py` is an imported reader. The model records are `QWEN17.json` and `QWEN06.json`. Their `model` fields specify the input receipts for `judge.py`, including revisions and per-file digests. The original program reads an offline checkpoint directory named after the model, with that field serialized as `JEV_MODEL_RECEIPT.json`. The historical environment used PyTorch 2.8.0+cu126, Transformers 5.3.0, BF16 and eager attention. Regenerating model scores would be a separate measurement. The existing reproduction reused the archived scores.
