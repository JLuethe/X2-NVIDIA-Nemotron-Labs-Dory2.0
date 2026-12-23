// Compare a fused gate and per-group RMS against independent scalar math.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static bool test(ggml_backend_t dsp, int n, float eps, bool half) {
    auto ctx = ggml_init({2 << 20, nullptr, true});
    auto gate = ggml_new_tensor_3d(ctx, half ? GGML_TYPE_F16 : GGML_TYPE_F32, 384, 8, n);
    auto value = ggml_dup_tensor(ctx, gate);
    auto result = ggml_rms_norm(ctx, ggml_swiglu_split(ctx, gate, value), eps);
    auto graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, result);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, dsp);
    if (!buf) { ggml_free(ctx); return false; }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    std::vector<float> z(384*8*n), x(z.size()), y(z.size());
    std::mt19937 rng(87);
    std::uniform_real_distribution<float> dist(-3,3);
    for (size_t i=0; i<x.size(); ++i) {
        z[i] = dist(rng);
        x[i] = i<384 ? 0 : dist(rng)*(i<768 ? 0.001f : 1);
    }
    std::vector<ggml_fp16_t> tmp(z.size());
    auto upload = [&](ggml_tensor * t, std::vector<float> & values) {
        if (half) {
            for (size_t i=0; i<values.size(); ++i) {
                tmp[i] = ggml_fp32_to_fp16(values[i]);
                values[i] = ggml_fp16_to_fp32(tmp[i]);
            }
            ggml_backend_tensor_set(t, tmp.data(), 0, ggml_nbytes(t));
        } else {
            ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
        }
    };
    upload(gate, z);
    upload(value, x);
    if (ggml_backend_graph_compute(dsp, graph) != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }
    if (half) {
        ggml_backend_tensor_get(result, tmp.data(), 0, ggml_nbytes(result));
        for (size_t i=0; i<y.size(); ++i) y[i] = ggml_fp16_to_fp32(tmp[i]);
    } else {
        ggml_backend_tensor_get(result, y.data(), 0, ggml_nbytes(result));
    }
    double peak = 0;
    for (size_t i=0; i<x.size(); i+=384) {
        double sum = 0, row[384];
        for (int j=0; j<384; ++j) {
            double a = z[i+j];
            row[j] = a*x[i+j]/(1+std::exp(-a));
            sum += row[j]*row[j];
        }
        for (int j=0; j<384; ++j) {
            double e = std::abs(y[i+j] - row[j]/std::sqrt(eps+sum/384));
            if (!std::isfinite(e)) peak = INFINITY;
            peak = std::max(e, peak);
        }
    }
    printf("%d tokens, epsilon %g, max abs error %g\n", n, eps, peak);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return peak < (half ? 0.01 : 1e-4);
}

int main() {
    ggml_backend_load_all();
    auto dsp = ggml_backend_init_by_name("HTP0", nullptr);
    if (!dsp) return 2;
    bool ok = true;
    for (bool half : {false, true})
        ok &= test(dsp, 1, 1e-5f, half) && test(dsp, 16, 1e-6f, half);
    ggml_backend_free(dsp);
    return ok ? 0 : 1;
}
