// Compare the raw HTP operation (no graph scheduler fallback) to a double reference.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

struct Carry {
    std::vector<float> dsp;
    std::vector<double> reference;
};

static void test(ggml_backend_t htp, int heads, int tokens, bool zero_state, int width = 64,
                 bool staged = false, unsigned seed = 0, float amplitude = 1, Carry *carry = nullptr,
                 const char *group = nullptr, int seqs = 1, bool copy = false, int slots = 1, bool last_only = false, double tolerance = 1e-4) {
    auto ctx = ggml_init({2 << 20, nullptr, true});
    check(ctx, "ggml init");
    const auto type = GGML_TYPE_F32;
    auto tensor = [&](int n, ggml_type t) { return ggml_new_tensor_4d(ctx, t, n, heads, tokens, seqs); };
    auto q = tensor(width, type), k = tensor(width, type), v = tensor(32, type);
    auto g = tensor(1, GGML_TYPE_F32), b = tensor(1, GGML_TYPE_F32);
    auto s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, width, 32, heads, seqs);
    // The public GGML API requires F32. Insert identity ops for the HTP
    // lowering pass to produce F16 intermediates as in Dory's real graph.
    auto input = [&](ggml_tensor *t) {
        return staged ? ggml_repeat_4d(ctx, t, t->ne[0], heads, tokens, seqs) : t;
    };
    check(slots == 1 || (seqs == 1 && !copy && slots <= tokens), "snapshot shape");
    // The pinned extended API always requests one slot. Only the older
    // entry point accepts an explicit snapshot count.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    auto y = slots == 1 ? ggml_gated_delta_net_ext(ctx, input(q), input(k), input(v), g, b, s,
                                                   nullptr, nullptr, nullptr, nullptr, false)
                        : ggml_gated_delta_net(ctx, input(q), input(k), input(v), g, b, s, slots);
#pragma GCC diagnostic pop
    if (last_only) {
        check(copy && tokens == 3 && seqs == 1 && slots == 1, "invalid last output request");
        y->op_params[7] = 0x44525933;
    }
    ggml_tensor *copied = nullptr;
    if (copy) {
        auto tail = ggml_view_1d(ctx, y, ggml_nelements(s), ggml_nbytes(v));
        auto cache = ggml_new_tensor_2d(ctx, type, width * 32 * heads, seqs);
        copied = ggml_cpy(ctx, tail, cache);
    } else {
        ggml_set_output(y);
    }
    const bool supported = ggml_backend_supports_op(htp, y);
    const bool fallback = width != 64 || heads > 96;
    const bool rounding = staged && group && !std::strcmp(group, "rounding");
    if (fallback && !group) {
        check(!supported, "unsupported shape accepted");
        ggml_free(ctx);
        return;
    }
    check(supported != fallback, "unexpected backend support");
    auto graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(graph, copied ? copied : y);
    ggml_backend_t cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    if (fallback) {
        cpu = ggml_backend_init_by_name("CPU", nullptr);
        check(cpu, "CPU init");
        ggml_backend_t backends[] = {htp, cpu};
        sched = ggml_backend_sched_new(backends, nullptr, 2, 64, false, true);
        check(sched && ggml_backend_sched_alloc_graph(sched, graph), "scheduler allocation");
        check(ggml_backend_sched_get_tensor_backend(sched, y) == cpu, "expected CPU fallback");
    } else {
        buf = ggml_backend_alloc_ctx_tensors(ctx, htp);
        check(buf, "buffer allocation failed");
    }

    std::mt19937 rng(seed ? seed : 12345 + tokens);
    auto fill = [&](ggml_tensor *t, float scale) {
        std::vector<float> x(ggml_nelements(t));
        for (auto &f : x)
            f = scale * (float(rng()) / rng.max() * 2 - 1);
        if (t == g || t == b) {
            for (int i = 0; i < tokens * heads * seqs; ++i)
                x[i] = t == g ? ((i / heads) % 3 ? 0.f : -std::abs(x[i])) : std::abs(x[i]);
        }
        if (staged && !rounding && (t == q || t == k || t == v)) {
            // Exactly representable values isolate arithmetic from input rounding.
            for (float &value : x)
                value = std::round(value * 1024) / 1024;
        }
        if (t == s && carry && !carry->dsp.empty()) {
            check(x.size() == carry->dsp.size(), "carry dimensions");
            x = carry->dsp;
        }
        ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t));
        if (rounding && (t == q || t == k || t == v))
            for (float &value : x)
                value = ggml_fp16_to_fp32(ggml_fp32_to_fp16(value));
        return x;
    };
    auto Q = fill(q, .2f), K = fill(k, .2f), V = fill(v, amplitude), G = fill(g, .4f), B = fill(b, 1),
         S = fill(s, zero_state ? 0.f : .3f);
    std::vector<float> got(ggml_nelements(y));
    ggml_status status;
    if (group && !std::strcmp(group, "sync")) {
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        ggml_backend_synchronize(htp);
        auto idle = Clock::now();
        status = ggml_backend_graph_compute_async(htp, graph);
        auto submitted = Clock::now();
        ggml_backend_synchronize(htp);
        auto end = Clock::now();
        using Us = std::chrono::duration<double, std::micro>;
        fprintf(stderr, "SYNC,%u,%d,%.3f,%.3f,%.3f\n", seed, tokens, Us(idle-start).count(),
                Us(submitted-idle).count(), Us(end-submitted).count());
    } else {
        status = fallback ? ggml_backend_sched_graph_compute(sched, graph) : ggml_backend_graph_compute(htp, graph);
    }
    check(status == GGML_STATUS_SUCCESS, "graph failed");
    const size_t offset = last_only ? 2 * ggml_nbytes(v) / 3 : 0;
    ggml_backend_tensor_get(y, got.data() + offset / sizeof(float), offset,
                            (copy ? ggml_nbytes(v) : ggml_nbytes(y)) - offset);
    if (copy)
        ggml_backend_tensor_get(copied, got.data() + ggml_nelements(v), 0, ggml_nbytes(s));
    std::vector<double> state(S.begin(), S.end());
    const bool continued = carry && !carry->reference.empty();
    if (continued)
        state = carry->reference;
    const int count = heads * tokens * 32 * seqs;
    check(got.size() == count + slots * state.size(), "output layout");
    double output_error = 0, state_error = 0;
    for (float value : got)
        check(std::isfinite(value), "nonfinite output");
    for (int t = 0; t < tokens * seqs; ++t) {
        for (int h = 0; h < heads; ++h) {
            const int r = t * heads + h;
            const double decay = std::exp(double(G[r]));
            for (int j = 0; j < 32; ++j) {
                double *row = state.data() + (32 * (h + (t / tokens) * heads) + j) * width;
                double pred = 0, attn = 0;
                for (int i = 0; i < width; ++i) {
                    row[i] *= decay;
                    pred += row[i] * K[r * width + i];
                }
                const double delta = (V[r * 32 + j] - pred) * B[r];
                for (int i = 0; i < width; ++i) {
                    row[i] += K[r * width + i] * delta;
                    attn += row[i] * Q[r * width + i];
                }
                if (!last_only || t == 2)
                    output_error = std::max(output_error, std::abs(got[r * 32 + j] - attn / std::sqrt(double(width))));
            }
        }
        const int slot = tokens * seqs - 1 - t;
        if (slot >= slots)
            continue;
        const auto saved = got.begin() + count + slot * state.size();
        for (size_t i = 0; i < state.size(); ++i)
            state_error = std::max(state_error, std::abs(state[i] - saved[i]));
        if (carry && slot == slots - 1) {
            carry->reference = state;
            carry->dsp.assign(saved, saved + state.size());
        }
    }
    if (group)
        printf("%s,%u,%.9g,", group, seed, amplitude);
    printf("%d,%d,%s,%s,%.9g,%.9g\n", heads, tokens, staged ? "staged" : "direct",
           continued    ? "carried"
           : zero_state ? "zero"
                        : "random",
           output_error, state_error);
    fflush(stdout);
    if (sched) {
        ggml_backend_sched_free(sched);
        ggml_backend_free(cpu);
    } else {
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    check(output_error < tolerance && state_error < tolerance, "accuracy threshold exceeded");
}

static void stress(ggml_backend_t htp) {
    puts("group,seed,value_scale,heads,tokens,inputs,initial_state,max_output_error,max_state_error");
    std::mt19937 settings(22564);
    for (unsigned i = 0; i < 1000; ++i) {
        int heads = 1 + settings() % 96;
        int steps = 1 + settings() % 65;
        bool zero = settings() % 2;
        test(htp, heads, steps, zero, 64, i % 2, 100000 + i, 1, nullptr, "random");
    }
    for (int boundary = 16; boundary <= 4096; boundary += 16)
        for (int n = boundary - 1; n <= std::min(4096, boundary + 1); ++n)
            test(htp, 1, n, false, 64, false, 200000 + n, 1, nullptr, "boundary");
    Carry carry;
    for (int i = 0; i < 128; ++i)
        test(htp, 96, 3, i == 0, 64, false, 300000 + i, 1, &carry, "sequence");
    for (float scale : {1e-7f, 128.f})
        for (int i = 0; i < 10; ++i)
            test(htp, 96, 33, true, 64, false, 400000 + i, scale, nullptr, "range");
}

int main(int argc, char **argv) {
    ggml_backend_load_all();
    auto htp = ggml_backend_init_by_name("HTP0", nullptr);
    if (!htp)
        return 2;
    int rc = 0;
    try {
        if (argc == 2 && !std::strcmp(argv[1], "--stress")) {
            stress(htp);
        } else if (argc == 2 && !std::strcmp(argv[1], "--hmx")) {
            puts("group,seed,value_scale,heads,tokens,inputs,initial_state,max_output_error,max_state_error");
            // HMX rounds intermediate tile products to FP16. Track drift separately.
            for (int heads : {1, 2, 4, 8, 96}) {
                Carry carry;
                for (int n : {3, 8, 15, 16, 33, 63, 64, 65, 96, 128, 192})
                    test(htp, heads, n, true, 64, true, 960000+n, 1, &carry, "rounding", 1, true, 1, false, 0.01);
            }
            for (int n : {8, 64, 65, 128})
                test(htp, 4, n, false, 64, false, 970000+n, 1, nullptr, "direct", 1, false, 1, false, 0.01);
        } else if (argc == 2 && !std::strcmp(argv[1], "--last")) {
            puts("group,seed,value_scale,heads,tokens,inputs,initial_state,max_output_error,max_state_error");
            for (bool marked : {false, true}) {
                Carry carry;
                for (int i = 0; i < 6; ++i)
                    test(htp, 96, 3, i == 0, 64, true, 908000 + i, 1, &carry, "rounding", 1, true, 1, marked);
            }
        } else if (argc == 2 && !std::strcmp(argv[1], "--prefill")) {
            puts("group,seed,value_scale,heads,tokens,inputs,initial_state,max_output_error,max_state_error");
            Carry carry;
            for (int n : {6, 15, 18, 30, 33, 48, 51, 96, 192, 3})
                test(htp, 96, n, true, 64, true, 906000 + n, 1, &carry, "rounding", 1, true);
            for (int n : {16, 17, 32})
                test(htp, 96, n, true, 64, true, 907000 + n, 1, nullptr, "rounding", 1, true);
        } else if (argc == 2 && !std::strcmp(argv[1], "--decode")) {
            puts("group,seed,value_scale,heads,tokens,inputs,initial_state,max_output_error,max_state_error");
            for (bool staged : {false, true}) {
                for (bool copy : {false, true}) {
                    Carry carry;
                    for (int i = 0; i < 6; ++i) {
                        test(htp, 96, 3, i == 0 && !copy, 64, staged,
                             900000 + 100 * staged + 10 * copy + i, 1, &carry,
                             staged ? "rounding" : "decode", 1, copy);
                    }
                }
            }
            for (int n : {1, 2, 4, 6})
                test(htp, 96, n, false, 64, true, 901000 + n, 1, nullptr, "rounding");
            test(htp, 95, 3, false, 64, false, 902000, 1, nullptr, "other_heads");
            test(htp, 96, 3, false, 64, false, 903000, 1, nullptr, "batch", 2);
            test(htp, 96, 3, false, 64, false, 904000, 1, nullptr, "snapshot", 1, false, 3);
            Carry transition;
            unsigned seed = 905000;
            for (int n : {6, 3, 3, 6})
                test(htp, 96, n, true, 64, true, seed++, 1, &transition, "rounding", 1, true);
        } else if (argc == 2 && !std::strcmp(argv[1], "--sync")) {
            puts("group,seed,value_scale,heads,tokens,inputs,initial_state,max_output_error,max_state_error");
            for (int i = 0; i < 21; ++i)
                for (int n : {3, 48})
                    test(htp, 96, n, false, 64, false, 810000 + 100*i+n, 1, nullptr, "sync");
        } else if (argc == 2 && !std::strcmp(argv[1], "--snapshots")) {
            puts("group,seed,value_scale,heads,tokens,inputs,initial_state,max_output_error,max_state_error");
            for (int n : {4, 15, 16, 17, 33, 48, 99}) {
                Carry restored;
                test(htp, 96, n, false, 64, false, 800000+n, 1, &restored, "slots4", 1, false, 4);
                test(htp, 96, 3, false, 64, false, 801000+n, 1, &restored, "restore");
            }
        } else if (argc == 2 && !std::strcmp(argv[1], "--compact")) {
            puts("group,seed,value_scale,heads,tokens,inputs,initial_state,max_output_error,max_state_error");
            for (int n : {1, 3, 16, 17, 48, 99}) {
                for (int seqs : {2, 3, 4})
                    test(htp, 96, n, false, 64, false, 600000 + seqs * 100 + n, 1, nullptr,
                         seqs == 2 ? "seq2" : seqs == 3 ? "seq3" : "seq4", seqs);
                test(htp, 96, n, false, 64, false, 700000 + n, 1, nullptr, "copy", 1, true);
            }
        } else if (argc == 2 && !std::strcmp(argv[1], "--extended")) {
            puts("group,seed,value_scale,heads,tokens,inputs,initial_state,max_output_error,max_state_error");
            test(htp, 1, 1, false, 128, false, 500001, 1, nullptr, "cpu128");
            test(htp, 97, 1, false, 64, false, 500002, 1, nullptr, "cpu64");
            for (int n : {1, 3, 15, 16, 17, 33, 48, 99})
                test(htp, 96, n, false, 64, true, 500100 + n, 1, nullptr, "rounding");
        } else {
            check(argc == 1, "usage: check [--hmx|--last|--prefill|--decode|--stress|--extended|--compact|--sync|--snapshots]");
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
        }
    } catch (const std::exception &e) {
        fprintf(stderr, "%s\n", e.what());
        rc = 1;
    }
    ggml_backend_free(htp);
    return rc;
}
