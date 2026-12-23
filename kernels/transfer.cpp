// Measure synchronized transfers between ordinary host memory and mapped HTP buffers.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using Clock = std::chrono::steady_clock;

static double us(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

static void measure(ggml_backend_t htp, const char *kind, int k, size_t bytes) {
    ggml_context *ctx = ggml_init({1 << 20, nullptr, true});
    if (!ctx) throw std::runtime_error("ggml init");
    auto *t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, bytes / sizeof(float));
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, htp);
    if (!buffer) throw std::runtime_error("allocation");
    std::vector<float> src(bytes/4), result(bytes/4);
    for (size_t j = 0; j < src.size(); ++j) src[j] = (j % 997) / 997.f;
    for (int i = 0; i < 6; ++i) {
        src[i] = float(100 + i);
        auto start = Clock::now();
        ggml_backend_tensor_set(t, src.data(), 0, bytes);
        ggml_backend_synchronize(htp);
        double write = us(start);
        start = Clock::now();
        ggml_backend_tensor_get(t, result.data(), 0, bytes);
        ggml_backend_synchronize(htp);
        double read = us(start);
        if (std::memcmp(src.data(), result.data(), bytes)) throw std::runtime_error("round trip");
        if (i) printf("%s,%d,%zu,%d,%.3f,%.3f\n", kind, k, bytes, i, write, read);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

int main() {
    ggml_backend_load_all();
    auto htp = ggml_backend_init_by_name("HTP0", nullptr);
    if (!htp) return 2;
    puts("kind,loops,bytes,trial,write_us,read_us");
    for (int k = 1; k <= 4; ++k) {
        const size_t layers = 23 + (k - 1)*11;
        measure(htp, "GDP", k, layers*96*64*32*4);
        // FP16 K+V at 128 occupied token positions, using per-loop caching.
        measure(htp, "KV128", k, size_t(96+48*(k-1))*1024*1024/32);
    }
    ggml_backend_free(htp);
}
