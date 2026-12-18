# Implementation-derived augmentation complexity

The expressions below are derived from the active code paths. They describe augmentation generation only, not downstream model fitting. Empirical generation time is reported separately because Big-O complexity and elapsed time answer different questions.

| Method | Main operation | Time complexity | Space complexity |
| --- | --- | --- | --- |
| Midpoint interpolation | Sorted grouping by fixed feed/pressure strata and adjacent-temperature midpoint construction | O(n log n + k d) | O(n d + k d) |
| Constrained random interpolation | Same sorted adjacent-temperature traversal as midpoint, with one bounded random convex weight per interval | O(n log n + k d) | O(n d + k d) |
| Empirically calibrated noise | Grouped within-condition variance estimation followed by k sampled target perturbations | O(n d + k d) | O(n d + k d) |
| SMOGN-style sensitivity | Rare-tail selection, repeated distance calculation, full candidate sorting and neighbour interpolation | O(n d + k(r d + r log r)) | O(n d + r d + k d) |
| GAN 1:1 | Dense generator/discriminator optimisation over E epochs, followed by k generator samples and bounded projection | O(E ceil(n/b) b(P_G+P_D) + k P_G + k d l) | O(n d + P_G + P_D + b d + k d) |
| CTGAN 1:1 | CTGAN data transformation, conditional generator/discriminator training, sampling and bounded projection | O(T_transform(n,d) + E ceil(n/b) b(P_G+P_D) + k P_G + k d l) | O(S_transform(n,d) + P_G + P_D + b d_t + k d) |

The CTGAN expression preserves the fitted transformation term explicitly because its transformed width depends on the mixtures and categories learned by ctgan 0.12.1. Cache status must be considered when interpreting measured generation time.
