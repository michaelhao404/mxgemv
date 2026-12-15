// list_kernels.cu -- prints the registry (PLAN_1 T1 acceptance; R4: 44 entries; V4 integration: 48 = 44 + 4 V4/MMA16).
#include <cstdio>
#include "gemv_api.h"

int main() {
    const GemvKernelInfo* k = nullptr;
    int n = gemv_list_kernels(&k);
    std::printf("gemv_list_kernels -> %d entries\n", n);
    std::printf("name,fmt,layout,version,variant,fp32_accum,find_ok\n");
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        bool ok = gemv_find_kernel(k[i].name) == &k[i];
        bad += !ok;
        std::printf("%s,%d,%d,%d,%s,%d,%d\n", k[i].name, (int)k[i].fmt, (int)k[i].layout, k[i].version, k[i].variant,
                    k[i].fp32_accum, ok);
    }
    std::printf("gemv_find_kernel(\"nonexistent\") = %p\n", (const void*)gemv_find_kernel("nonexistent"));
    return (n == 48 && bad == 0) ? 0 : 1;
}
