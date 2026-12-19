// Measures the cost of one dependent GPU kernel on a ggml backend: a chain of N
// element-wise adds on a 1024-float vector (the decoder's hidden size), each
// depending on the previous one, so every node pays a dispatch + barrier.
//
// usage: dispatch_cost [backend-name-substring]   (default: Vulkan)
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

static double time_chain(ggml_backend_t backend, int n_nodes, int iters) {
    ggml_init_params ip = { ggml_tensor_overhead() * (n_nodes + 8) + ggml_graph_overhead_custom(n_nodes + 8, false),
                            nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor *  x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
    ggml_tensor *  b   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
    ggml_tensor *  cur = x;
    for (int i = 0; i < n_nodes; ++i) {
        cur = ggml_add(ctx, cur, b);
    }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_nodes + 8, false);
    ggml_build_forward_expand(gf, cur);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<float>    ones(1024, 1.0f);
    ggml_backend_tensor_set(x, ones.data(), 0, sizeof(float) * 1024);
    ggml_backend_tensor_set(b, ones.data(), 0, sizeof(float) * 1024);

    for (int w = 0; w < 3; ++w) {
        ggml_backend_graph_compute(backend, gf);
    }
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(backend, gf);
        float out = 0;
        ggml_backend_tensor_get(cur, &out, 0, sizeof(float));  // forces a sync, like a decode step
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(t.begin(), t.end());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return t[t.size() / 2];
}

int main(int argc, char ** argv) {
    const char * want = argc > 1 ? argv[1] : "Vulkan";
    ggml_backend_load_all();
    ggml_backend_t backend = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (std::strstr(ggml_backend_dev_name(dev), want) != nullptr) {
            backend = ggml_backend_dev_init(dev, nullptr);
            std::printf("device: %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
            break;
        }
    }
    if (backend == nullptr) {
        std::fprintf(stderr, "no backend matching '%s'\n", want);
        return 1;
    }
    const int sizes[] = { 1, 8, 32, 88, 128, 256 };
    double    base    = 0;
    for (int n : sizes) {
        const double us = time_chain(backend, n, 200);
        if (n == 1) {
            base = us;
        }
        std::printf("%4d dependent kernels: %8.1f us per graph (%5.2f us per extra kernel)\n", n, us,
                    n > 1 ? (us - base) / (n - 1) : 0.0);
    }
    ggml_backend_free(backend);
    return 0;
}
