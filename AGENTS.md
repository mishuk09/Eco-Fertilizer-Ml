# Project safeguards

- Treat `sources/` as read-only input material.
- Never overwrite an existing run directory; create a new output directory for every run.
- Determine the cleaned sample size by strict exact-row deduplication in code. Do not hard-code 175 as the expected result.
-Keep the 18-row locked real test set group-disjoint from the development data and excluded from augmentation and model selection.
- Generate synthetic observations from the active real training partition only.
- Evaluate model selection on real validation observations and final performance on real locked-test observations only.
- Keep the real-only, midpoint-interpolation, and constrained-random-interpolation analyses separate.
