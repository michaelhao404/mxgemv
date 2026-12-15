# split-K / persistent tolerance check (rule (1), u_acc = u16 = 2^-11)

Command (inside the container, GPU idle check passed, 12/04): `MXB_ONLY=splitk_,persistent_ MXB_BOUND_CSV=results/correctness/splitk_check/bound_ratio.csv ./build-cmake/run_tests`
(`MXB_ONLY` = only golden + shape tolerance checks of the matching implementations; no performance experiment). Output: `run_tests_stdout.txt`, `bound_ratio.csv`.
`max_bound_ratio` = max |y - ref| / (rel_out*|ref| + e_acc) over elements with finite y and |ref| < 65520 (<= 1 passes); elements with fp16-overflow reference are counted in `nonfinite_or_overflow_elements` and checked by the rule's own inf branch.
The single "NEW failure" line of this run is the A-kernel-count check (0 registered A kernels because of the filter), not a kernel check.
