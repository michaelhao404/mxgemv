// Known failures of member A's kernels (owner: A). They are reported on every run but do NOT make run_tests fail;
// any failure that matches no entry does. K-2 entries match exactly ONE failing output: case, B, "1/128 outside", b=6 n=2, y=inf. A failure message must START WITH `prefix`. When an entry stops failing it is
// reported as FIXED -- delete it from this list then. Do not add entries for B's own code.
// (The 4 V0/V1 MX dec_exh NaN-vs-inf entries were removed: A defines NaN as expected there, tests/d2_expect.json, finding C-1.)
#pragma once
struct KnownFailure { const char* prefix; const char* reason; const char* owner; };
static const KnownFailure kKnownFailures[] = {
    {"gemv_int4g32_v2_magic golden gemv_int4g32_b8 B=8: 1/128 outside tolerance (first b=6 n=2 y=inf ", "V2 FP16 accumulation overflow -> inf at B=8 (A's K-2; acc32 variant passes)", "A"},
    {"gemv_int4g32_v2_magicx4 golden gemv_int4g32_b8 B=8: 1/128 outside tolerance (first b=6 n=2 y=inf ", "V2 x4 FP16 accumulation overflow -> inf at B=8 (A's K-2; acc32 variant passes)", "A"},
    {"gemv_int4g32_v3_magicx4 golden gemv_int4g32_b8 B=8: 1/128 outside tolerance (first b=6 n=2 y=inf ", "V3 FP16 accumulation overflow -> inf at B=8 (A's K-2, accepted by rule D-2; acc32 entry passes)", "A"},
    {"gemv_int4g32_v3_magicx4xl1 golden gemv_int4g32_b8 B=8: 1/128 outside tolerance (first b=6 n=2 y=inf ", "V3 xl1 FP16 accumulation overflow -> inf at B=8 (A's K-2; acc32 twin passes)", "A"},
};
