// Compare the raw HTP operation (no graph scheduler fallback) to a double reference.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

static void test(ggml_backend_t htp, int heads, int tokens, bool zero_state, int width = 64,
                 bool staged = false) {
    auto ctx = ggml_init({2 << 20, nullptr, true});
    check(ctx, "ggml init");
    const auto type = GGML_TYPE_F32;
    auto tensor = [&](int n, ggml_type t) { return ggml_new_tensor_4d(ctx, t, n, heads, tokens, 1); };
    auto q = tensor(width, type), k = tensor(width, type), v = tensor(32, type);
    auto g = tensor(1, GGML_TYPE_F32), b = tensor(1, GGML_TYPE_F32);
    auto s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, 32, heads, 1);
    // The public GGML API requires F32. Insert identity ops for the HTP
    // lowering pass to produce F16 intermediates as in Dory's real graph.
    auto input = [&](ggml_tensor *t) { return staged ? ggml_repeat_4d(ctx, t, t->ne[0], heads, tokens, 1) : t; };
    auto y = ggml_gated_delta_net_ext(ctx, input(q), input(k), input(v), g, b, s, nullptr, nullptr, nullptr,
                                      nullptr, false);
    ggml_set_output(y);
    const bool supported = ggml_backend_supports_op(htp, y);
    if (width != 64 || heads > 96) {
        check(!supported, "unsupported shape accepted");
        ggml_free(ctx);
        return;
    }
    check(supported, "64x32 is not supported by loaded backend");
    auto graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, y);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, htp);
    check(buf, "buffer allocation failed");

    std::mt19937 rng(12345 + tokens);
    auto fill = [&](ggml_tensor *t, float scale) {
        std::vector<float> x(ggml_nelements(t));
        for (auto &f : x)
            f = scale * (float(rng()) / rng.max() * 2 - 1);
        if (t == g || t == b) {
            for (int i = 0; i < tokens * heads; ++i)
                x[i] = t == g ? ((i / heads) % 3 ? 0.f : -std::abs(x[i])) : std::abs(x[i]);
        }
        if (staged && (t == q || t == k || t == v)) {
            // Exactly representable values isolate arithmetic from input rounding.
            for (float &value : x)
                value = std::round(value * 1024) / 1024;
        }
        ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t));
        return x;
    };
    auto Q = fill(q, .2f), K = fill(k, .2f), V = fill(v, 1), G = fill(g, .4f), B = fill(b, 1),
         S = fill(s, zero_state ? 0.f : .3f);
    std::vector<float> got(ggml_nelements(y));
    check(ggml_backend_graph_compute(htp, graph) == GGML_STATUS_SUCCESS, "HTP graph failed");
    ggml_backend_tensor_get(y, got.data(), 0, ggml_nbytes(y));
    std::vector<double> state(S.begin(), S.end());
    const int count = heads * tokens * 32;
    check(got.size() == count + state.size(), "output layout");
    double output_error = 0, state_error = 0;
    for (float value : got)
        check(std::isfinite(value), "nonfinite output");
    for (int t = 0; t < tokens; ++t)
        for (int h = 0; h < heads; ++h) {
            const int r = t * heads + h;
            const double decay = std::exp(double(G[r]));
            for (int j = 0; j < 32; ++j) {
                double *row = state.data() + (32 * h + j) * 64;
                double pred = 0, attn = 0;
                for (int i = 0; i < 64; ++i) {
                    row[i] *= decay;
                    pred += row[i] * K[r * 64 + i];
                }
                const double delta = (V[r * 32 + j] - pred) * B[r];
                for (int i = 0; i < 64; ++i) {
                    row[i] += K[r * 64 + i] * delta;
                    attn += row[i] * Q[r * 64 + i];
                }
                output_error = std::max(output_error, std::abs(got[r * 32 + j] - attn / 8));
            }
        }
    for (size_t i = 0; i < state.size(); ++i)
        state_error = std::max(state_error, std::abs(state[i] - got[count + i]));
    printf("%d,%d,%s,%s,%.9g,%.9g\n", heads, tokens, staged ? "staged" : "direct",
           zero_state ? "zero" : "random", output_error, state_error);
    fflush(stdout);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    check(output_error < 1e-4 && state_error < 1e-4, "accuracy threshold exceeded");
}

int main() {
    ggml_backend_load_all();
    auto htp = ggml_backend_init_by_name("HTP0", nullptr);
    if (!htp)
        return 2;
    int rc = 0;
    try {
        puts("heads,tokens,inputs,initial_state,max_output_error,max_state_error");
        test(htp, 1, 1, false, 128);
        test(htp, 97, 1, false);
        for (bool zero_state : {false, true}) {
            test(htp, 1, 1, zero_state);
            for (int n : {1, 3, 15, 16, 17, 48, 99, 384}) {
                test(htp, 96, n, zero_state);
                test(htp, 96, n, zero_state, 64, true);
            }
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        rc = 1;
    }
    ggml_backend_free(htp);
    return rc;
}
