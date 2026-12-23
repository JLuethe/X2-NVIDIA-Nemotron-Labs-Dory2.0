// CPU-only smoke test. Inspect completed graphs without changing the runtime source.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "ggml-cpu.h"

enum ggml_status ggml_graph_compute(struct ggml_cgraph *g, struct ggml_cplan *plan) {
    typedef enum ggml_status (*compute_fn)(struct ggml_cgraph *, struct ggml_cplan *);
    compute_fn compute = (compute_fn)dlsym(RTLD_NEXT, "ggml_graph_compute");
    if (!compute) return GGML_STATUS_FAILED;
    enum ggml_status status = compute(g, plan);
    if (status != GGML_STATUS_SUCCESS) return status;
    int visits = 0;
    for (int i = 0; i < ggml_graph_n_nodes(g); i++) {
        struct ggml_tensor *t = ggml_graph_node(g, i);
        int index;
        if (sscanf(t->name, "l_out-%d", &index) == 1 && index == visits) visits++;
        if (strcmp(t->name, "result_output") != 0) continue;
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return GGML_STATUS_FAILED;
        const float *logits = t->data;
        long count = ggml_nelements(t);
        long bad = 0;
        for (long j = 0; j < count; j++) bad += !isfinite(logits[j]);
        fprintf(stderr, "DORY_TRACE layers=%d logits=%ld nonfinite=%ld\n", visits, count, bad);
    }
    return status;
}
