// Probe the state times key term only. Each head is a 32-row, 64-column
// matrix. Packed mode computes both key blocks and keeps the diagonal.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static bool probe(ggml_backend_t dsp, int heads, int steps) {
    auto ctx = ggml_init({2 << 20, nullptr, true});
    const int rows = 32*heads;
    auto s = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, rows);
    auto k = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, rows);
    auto y = ggml_mul_mat(ctx, s, k);
    auto graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, dsp);
    if (buf) ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    bool ok = buf && ggml_backend_supports_op(dsp, y);
    std::mt19937 rng(349);
    std::uniform_real_distribution<float> dist(-0.125f, 0.125f);
    std::vector<ggml_fp16_t> state(rows*64);
    std::vector<float> keys(rows*64), result(rows*rows);
    double peak = 0;
    for (int step = 0; ok && step < steps; ++step) {
        for (int i = 0; i < rows*64; ++i) {
            state[i] = ggml_fp32_to_fp16(dist(rng));
            keys[i] = dist(rng);
        }
        ggml_backend_tensor_set(s, state.data(), 0, ggml_nbytes(s));
        ggml_backend_tensor_set(k, keys.data(), 0, ggml_nbytes(k));
        ok = ggml_backend_graph_compute(dsp, graph) == GGML_STATUS_SUCCESS;
        if (!ok) break;
        ggml_backend_tensor_get(y, result.data(), 0, ggml_nbytes(y));
        for (int i = 0; i < rows; ++i) {
            for (int j = i/32*32; j < i/32*32 + 32; ++j) {
                double ref = 0;
                for (int t = 0; t < 64; ++t)
                    ref += double(ggml_fp16_to_fp32(state[i*64+t])) * keys[j*64+t];
                double error = std::abs(ref - result[j*rows+i]);
                if (!std::isfinite(error)) ok = false;
                peak = std::max(peak, error);
            }
        }
    }
    printf("heads %d max_abs_error %.9g\n", heads, peak);
    if (buf) ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok && peak < 0.001;
}

int main() {
    ggml_backend_load_all();
    auto dsp = ggml_backend_init_by_name("HTP0", nullptr);
    if (!dsp) return 2;
    bool ok = true; // Same 32 independent heads and random draws for each layout.
    for (int width : {1, 2, 4}) ok &= probe(dsp, width, 32/width);
    ggml_backend_free(dsp);
    return ok ? 0 : 1;
}
