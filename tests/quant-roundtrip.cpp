// quant-roundtrip.cpp : quantizes known values, converts them back and compares with the values, for every quantized type.
// The size of the values changes every 32 elements, so a mix-up of the scales inside a block shows. test-backend-ops runs
// the same conversion on both sides and cannot see it. Found with it: clang 22 breaks Q4_K and Q5_K on big-endian POWER9+.
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// the errors on x86-64 (gcc, -O2)
static const struct { const char * name; double err; } expected[] = {
    {"q4_0", 0.0583},
    {"q4_1", 0.0528},
    {"q5_0", 0.0293},
    {"q5_1", 0.0256},
    {"q8_0", 0.0040},
    {"q2_K", 0.2165},
    {"q3_K", 0.1133},
    {"q4_K", 0.0534},
    {"q5_K", 0.0267},
    {"q6_K", 0.0136},
    {"iq2_xxs", 0.3321},
    {"iq2_xs", 0.2914},
    {"iq3_xxs", 0.1719},
    {"iq1_s", 0.4213},
    {"iq4_nl", 0.0628},
    {"iq3_s", 0.1293},
    {"iq2_s", 0.2328},
    {"iq4_xs", 0.0636},
    {"iq1_m", 0.4045},
    {"tq1_0", 0.7221},
    {"tq2_0", 0.7221},
    {"mxfp4", 0.1096},
    {"nvfp4", 0.1025},
    {"q1_0", 0.6189},
    {"q2_0", 0.6047},
    {"ptq1_0", 0.6917},
};

// These read their tables byte by byte and are wrong on big-endian machines in upstream too, with every compiler.
// Models with them cannot be converted to big endian (gguf_convert_endian.py), so they are shown but not counted.
static bool known(const char * name) {
    const int one = 1;
    return *(const char *) &one == 0 && (strncmp(name, "iq1", 3) == 0 || strncmp(name, "iq2", 3) == 0 || strncmp(name, "iq3", 3) == 0);
}

int main() {
    const int64_t n = 4096;
    std::vector<float> x(n), y(n), ones(n, 1.0f);
    unsigned seed = 1;
    for (int64_t i = 0; i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        x[i] = (((seed >> 16) & 0x7fff) / 32767.0f - 0.45f) * (1 + (i / 32) % 5);
    }
    int bad = 0;
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        const ggml_type type = (ggml_type) t;
        const ggml_type_traits * traits = ggml_get_type_traits(type);
        if (!traits->is_quantized || !traits->to_float || traits->blck_size == 0) {
            continue;
        }
        std::vector<char> q(ggml_row_size(type, n));
        ggml_quantize_init(type);
        ggml_quantize_chunk(type, x.data(), q.data(), 0, 1, n, ones.data());
        traits->to_float(q.data(), y.data(), n);
        double err = 0, sum = 0;
        for (int64_t i = 0; i < n; i++) {
            err += (x[i] - y[i]) * (double) (x[i] - y[i]);
            sum += x[i] * (double) x[i];
        }
        const double rel  = std::sqrt(err / sum);
        const char * name = ggml_type_name(type);
        double want = -1;
        for (const auto & e : expected) {
            if (strcmp(e.name, name) == 0) {
                want = e.err;
            }
        }
        const bool ok   = std::fabs(rel - want) < 0.001; // false for NaN and for a type that is not in the list
        const bool skip = !ok && known(name);
        printf("%-8s error %7.4f  expected %7.4f  %s\n", name, rel, want, ok ? "ok" : skip ? "known" : "FAIL");
        bad += !ok && !skip;
    }
    ggml_quantize_free();
    printf("%s\n", bad ? "FAIL" : "ALL PASS");
    return bad != 0;
}
