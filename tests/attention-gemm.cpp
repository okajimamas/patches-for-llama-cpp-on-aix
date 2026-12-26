// simd_gemm (attention) against a plain triple loop, all small sizes and some larger ones
#include "ggml-cpu-impl.h"
#include "simd-gemm.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
static double check(int M, int K, int N) {
    std::vector<float> a(M*K), b(K*N), c(M*N + 8), r(M*N + 8);
    for (auto & v : a) v = rand()/(float) RAND_MAX - 0.5f;
    for (auto & v : b) v = rand()/(float) RAND_MAX - 0.5f;
    for (size_t i = 0; i < c.size(); i++) r[i] = c[i] = rand()/(float) RAND_MAX;
    simd_gemm(c.data(), a.data(), b.data(), M, K, N);
    for (int m = 0; m < M; m++) for (int n = 0; n < N; n++) {
        double s = 0; for (int k = 0; k < K; k++) s += (double) a[m*K + k]*b[k*N + n];
        r[m*N + n] += (float) s;
    }
    double e = 0; for (size_t i = 0; i < c.size(); i++) e = fmax(e, fabs(c[i] - r[i]));
    return e;
}
int main() {
#ifdef SIMD_GEMM_MMA
    printf("MMA path\n");
#endif
    double e = 0; int n = 0;
    for (int M = 1; M <= 18; M++) for (int K = 1; K <= 9; K++) for (int N = 1; N <= 35; N++) { e = fmax(e, check(M, K, N)); n++; }
    e = fmax(e, check(64, 128, 64)); e = fmax(e, check(61, 127, 77)); n += 2;
    printf("%d sizes, max abs err %g: %s\n", n, e, e < 1e-5 ? "PASS" : "FAIL");
    return !(e < 1e-5);
}
