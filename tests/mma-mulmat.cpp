// MUL_MAT with Q8_0, Q4_0, BF16, F16 weights: check against a scalar reference, or measure (args: type k m n threads seconds)
#include "ggml.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct op {
    ggml_context * ctx; ggml_tensor * a, * b, * c; ggml_cgraph * gf; ggml_cplan plan; std::vector<uint8_t> work;
    op(ggml_type t, int64_t k, int64_t m, int64_t n, int nth) {
        const size_t size = ggml_row_size(t, k)*m + (k + m)*n*sizeof(float) + (1 << 20);
        ctx = ggml_init({ size, nullptr, false });
        a = ggml_new_tensor_2d(ctx, t, k, m);
        b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        std::vector<float> f(k*m);
        for (auto & v : f) { v = rand()/(float) RAND_MAX - 0.5f; }
        for (int64_t i = 0; i < k*n; i++) { ((float *) b->data)[i] = rand()/(float) RAND_MAX - 0.5f; }
        ggml_quantize_chunk(t, f.data(), a->data, 0, m, k, nullptr);
        c = ggml_mul_mat(ctx, a, b);
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        plan = ggml_graph_plan(gf, nth, nullptr);
        work.resize(plan.work_size + 64);
        plan.work_data = work.data();
    }
    ~op() { ggml_free(ctx); }
    void run() { ggml_graph_compute(gf, &plan); }
};

static double check(ggml_type t, int64_t k, int64_t m, int64_t n, int nth) {
    op o(t, k, m, n, nth);
    memset(o.c->data, 0x7f, ggml_nbytes(o.c));
    o.run();
    const auto to_float = ggml_get_type_traits(t)->to_float;
    std::vector<float> fa(k*m), fb(k*n);
    const ggml_type tb = t == GGML_TYPE_BF16 || t == GGML_TYPE_F16 ? t : GGML_TYPE_Q8_0; // what src1 is converted to
    std::vector<uint8_t> qb(ggml_row_size(tb, k)*n);
    to_float(o.a->data, fa.data(), k*m);
    ggml_quantize_chunk(tb, (const float *) o.b->data, qb.data(), 0, n, k, nullptr);
    ggml_get_type_traits(tb)->to_float(qb.data(), fb.data(), k*n);
    double e = 0;
    for (int64_t j = 0; j < n; j++) for (int64_t i = 0; i < m; i++) {
        double s = 0;
        for (int64_t l = 0; l < k; l++) { s += (double) fa[i*k + l]*fb[j*k + l]; }
        const double d = fabs(s - ((const float *) o.c->data)[j*m + i]);
        if (!(d <= e)) { e = d; }
    }
    return e/sqrt((double) k);
}

int main(int argc, char ** argv) {
    if (argc == 7) {
        const ggml_type t = (ggml_type) atoi(argv[1]);
        const int64_t k = atoll(argv[2]), m = atoll(argv[3]), n = atoll(argv[4]);
        op o(t, k, m, n, atoi(argv[5]));
        o.run();
        const auto t0 = std::chrono::steady_clock::now();
        double s; int r = 0;
        do { o.run(); r++; s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); } while (s < atof(argv[6]));
        printf("%s k=%lld m=%lld n=%lld threads=%s: %.1f GMAC/s\n", ggml_type_name(t), (long long) k, (long long) m, (long long) n, argv[5], 1e-9*k*m*n*r/s);
        return 0;
    }
    int bad = 0;
    for (ggml_type t : std::vector<ggml_type> { GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_BF16, GGML_TYPE_F16 }) {
        double e = 0; int cnt = 0;
        for (int64_t k : std::vector<int64_t> { 32, 64, 544, 1120 }) for (int64_t m : std::vector<int64_t> { 5, 16, 60, 64, 260, 272 }) for (int64_t n : std::vector<int64_t> { 1, 4, 8, 13, 64, 77 }) {
            const int nth = 1 + 6*(cnt % 3);
            const double d = check(t, k, m, n, nth);
            if (!(d < 2e-4)) { printf("%s k=%d m=%d n=%d threads=%d err=%g\n", ggml_type_name(t), (int) k, (int) m, (int) n, nth, d); bad++; }
            if (!(d <= e)) { e = d; }
            cnt++;
        }
        printf("%s: %d sizes, max err/sqrt(k) %g\n", ggml_type_name(t), cnt, e);
    }
    printf("%s\n", bad ? "FAIL" : "PASS");
    return bad != 0;
}
