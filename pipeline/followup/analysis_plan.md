# Follow-up decision rule

The published two-person pilot stays unchanged. This is a prospectively specified within-cohort follow-up after seeing that pilot. It is not an external cohort or a registered study. The follow-up never uses reference annotations to fit, tune or choose a model. Only previously unscored people contribute to the formal test. The public checkpoint may have seen these data during pretraining.

## Splits and endpoints

The new fit uses a single person, P4, the first training donor in the original permutation. Use the first 10,000 eligible cells for fitting and the next 1,000 for label-free diagnostics, in the same stable hash order. The other former training and validation donors P5, P3, P8, P7 and P2 provide five evaluation units. Exclude all 16,000 original pilot cells, then take the next 2,000 eligible cells from each person. Previous fits used different cells from some of these donors. Start fresh from the public scGPT model and do not reuse adapted weights, aggregate preprocessing or fitted targets across the split. All visits stay together.

Run a second descriptive replication with the original 10,000 training cells and 4,000 original test cells. This is strictly descriptive given earlier access to test scores. Freeze the new candidate and its analysis before either evaluation. Score all donors and seeds. Do not pool the two experiments or pick the better one.

Use the unchanged clean normalized-embedding AvgBIO implementation, per donor with missing annotations excluded identically. Fixed exact 15-NN graph, union, Leiden resolution 1 seed 42, annotated class silhouette. Average seeds 17, 42 and 73 within each donor before any test. Re-evaluate the original scGPT, native and shared PCA and native and shared frozen scFoundation on the fresh held-out cells. Fit both PCAs from scratch on the same training cells. Compare against a matched non-JEPA fit with identical new readout, reconstruction loss, optimizer, inputs and updates. Also retrain the original reconstruction-only last-block baseline for the new split. Report original pilot JEPA scores on the original split only. No borrowed test scores.

## Formal question

Test the directional hypothesis that the new JEPA method wins more often than chance across independent donors, conditional on these trained models. Use a one-sided exact paired sign test for each reference on five donor differences. Ties count as non-wins. Require positive mean differences and p < 0.05. Five wins gives p = 1/32, four gives 6/32. The claim of beating every comparator requires every component test to pass, an intersection-union test with global p equal to the largest component p. Report matched B separately as the primary test, then gate any all-reference claim on that success. No subset claims selected from the other comparisons. Also report a paired mean contrast and exact sign-flip sensitivity under symmetry. No treating cells, visits or seeds as biological replicates. This does not test clinical utility, sequencing depth or cross-cohort transportability.

No evaluation annotations will be opened for these five donors before all model files and settings are fixed. Failure at either gate remains a negative result. Any subsequent changes after scoring require independent confirmation.
