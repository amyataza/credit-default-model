# Rules for anyone (human or coding agent) working in this repository

These keep the evaluation honest. They matter more than speed.

1. **Never fit, tune or choose anything on the test set.** The split is frozen in `src/creditrisk/split.py` (fixed seed,
   stratified). The test labels are read only by `scripts/final_test.py`, once, after every choice is made. A test fails
   if any other module reads them.
2. **Results files are written by code, never by hand.** Do not edit anything in `results/` or `reports/` to improve a
   number. If a number looks wrong, fix the code and rerun.
3. **Give every model the same tuning budget** (same number of trials, same validation set). A tie is reported as a tie.
4. **Fit preprocessing on the training rows only** and reuse the saved pipeline unchanged at inference.
5. **SEX and MARRIAGE are not model inputs.** They stay in the data for the fairness audit. Do not add them as features
   without also reporting the ablation.
6. **Label hypothetical numbers as hypothetical** (cost ratios, volumes, hours). Only measured numbers are stated as results.
7. **Do not commit raw data** (`data/raw/` is ignored). The download script verifies the file's SHA-256.
8. **No secrets in the repository.** Publishing the repository, deploying it or adding it to the website needs the owner's explicit yes.
