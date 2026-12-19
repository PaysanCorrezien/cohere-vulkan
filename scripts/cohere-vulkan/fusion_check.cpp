// Checks the op sequences that ggml-vulkan fuses for the cohere_v2 decoder
// against the CPU backend: each case builds a small graph with random inputs,
// computes it on both backends and prints the normalized mean squared error of
// the output (the test-backend-ops metric).
//
// usage: fusion_check [--bench] [backend-name-substring]   (default: Vulkan)
//   --bench   also time each case's graph on the device (median of 200 runs,
//             synchronized like a decode step) to compare fused and unfused.
//
// Run it once as is and once with the fusion's GGML_VK_DISABLE_<NAME> set: the
// fused and unfused errors should be of the same order. GGML_VK_PERF_LOGGER=1
// shows which fusions fired.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

struct Case {
    std::string name;
    // Builds the graph; inputs are filled by fill (random by default).
    std::function<ggml_tensor *(ggml_context *, std::vector<ggml_tensor *> &)> build;
    std::function<void(ggml_tensor *, std::vector<float> &)>                    fill;
};

void fill_random(ggml_tensor * t, std::vector<float> & v, std::mt19937 & rng) {
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    v.resize(static_cast<size_t>(ggml_nelements(t)));
    for (auto & x : v) {
        x = d(rng);
    }
}

void set_tensor(ggml_tensor * t, const std::vector<float> & v) {
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h(v.size());
        ggml_fp32_to_fp16_row(v.data(), h.data(), static_cast<int64_t>(v.size()));
        ggml_backend_tensor_set(t, h.data(), 0, h.size() * sizeof(ggml_fp16_t));
    } else {
        const auto * tr = ggml_get_type_traits(t->type);
        std::vector<uint8_t> q(ggml_nbytes(t));
        ggml_quantize_chunk(t->type, v.data(), q.data(), 0, ggml_nrows(t), t->ne[0], nullptr);
        (void) tr;
        ggml_backend_tensor_set(t, q.data(), 0, q.size());
    }
}

std::vector<float> run(ggml_backend_t backend, const Case & c, uint32_t seed, double * bench_us = nullptr) {
    ggml_init_params ip = { ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(ip);
    std::vector<ggml_tensor *> inputs;
    ggml_tensor *              out = c.build(ctx, inputs);
    ggml_cgraph *              gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::mt19937          rng(seed);
    for (ggml_tensor * t : inputs) {
        std::vector<float> v;
        fill_random(t, v, rng);
        if (c.fill) {
            c.fill(t, v);
        }
        set_tensor(t, v);
    }
    ggml_backend_graph_compute(backend, gf);
    std::vector<float> res(static_cast<size_t>(ggml_nelements(out)));
    if (bench_us != nullptr) {
        std::vector<double> t;
        for (int i = 0; i < 200; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(backend, gf);
            ggml_backend_tensor_get(out, res.data(), 0, sizeof(float));
            t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(t.begin(), t.end());
        *bench_us = t[t.size() / 2];
    }
    GGML_ASSERT(out->type == GGML_TYPE_F32 && ggml_is_contiguous(out));
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
        den += static_cast<double>(b[i]) * b[i];
    }
    return den > 0 ? num / den : num;
}

ggml_tensor * input(ggml_context * ctx, std::vector<ggml_tensor *> & in, ggml_type t, int64_t a, int64_t b = 1,
                    int64_t c = 1, const char * name = "in") {
    ggml_tensor * x = ggml_new_tensor_3d(ctx, t, a, b, c);
    ggml_set_name(x, name);
    in.push_back(x);
    return x;
}

// Decode-step attention as the cohere_v2 static graph builds it: K / V are
// views of the first n_kv rows of a larger cache, Q a permuted view of one
// token's heads, then MUL_MAT -> SOFT_MAX -> MUL_MAT.
Case attn_case(ggml_type kv, int D, int H, int Hkv, int n_ctx, int n_kv, bool mask) {
    Case c;
    c.name = std::string("attn_vec ") + ggml_type_name(kv) + " D=" + std::to_string(D) + " H=" + std::to_string(H) +
             " Hkv=" + std::to_string(Hkv) + " n_kv=" + std::to_string(n_kv) + (mask ? " mask" : "");
    c.build = [=](ggml_context * ctx, std::vector<ggml_tensor *> & in) {
        ggml_tensor * kc = input(ctx, in, kv, D, n_ctx, Hkv, "k");
        ggml_tensor * vc = input(ctx, in, kv, n_ctx, D, Hkv, "v");
        ggml_tensor * q  = input(ctx, in, GGML_TYPE_F32, D, H, 1, "q");
        ggml_tensor * m  = mask ? input(ctx, in, GGML_TYPE_F32, n_kv, 1, 1, "mask") : nullptr;
        ggml_tensor * K  = ggml_view_3d(ctx, kc, D, n_kv, Hkv, kc->nb[1], kc->nb[2], 0);
        ggml_tensor * V  = ggml_view_3d(ctx, vc, n_kv, D, Hkv, vc->nb[1], vc->nb[2], 0);
        ggml_tensor * Q  = ggml_permute(ctx, ggml_reshape_3d(ctx, q, D, H, 1), 0, 2, 1, 3);
        ggml_tensor * kq = ggml_mul_mat(ctx, K, Q);
        kq               = ggml_soft_max_ext(ctx, kq, m, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f);
        return ggml_mul_mat(ctx, V, kq);
    };
    c.fill = [=](ggml_tensor * t, std::vector<float> & v) {
        if (std::strcmp(t->name, "mask") == 0) {
            const int p = n_kv * 2 / 3;  // rows past the current position are masked
            for (int i = 0; i < n_kv; ++i) {
                v[static_cast<size_t>(i)] = i <= p ? 0.0f : -INFINITY;
            }
        } else if (std::strcmp(t->name, "q") == 0) {
            for (auto & x : v) {
                x *= 4.0f;  // sharper softmax than uniform noise
            }
        }
    };
    return c;
}

}  // namespace

int main(int argc, char ** argv) {
    bool         bench = false;
    const char * want  = "Vulkan";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            bench = true;
        } else {
            want = argv[i];
        }
    }
    ggml_backend_load_all();
    ggml_backend_t backend = nullptr;
    ggml_backend_t cpu     = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (backend == nullptr && std::strstr(ggml_backend_dev_name(dev), want) != nullptr) {
            backend = ggml_backend_dev_init(dev, nullptr);
            std::printf("device: %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        }
        if (cpu == nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            cpu = ggml_backend_dev_init(dev, nullptr);
        }
    }
    if (backend == nullptr || cpu == nullptr) {
        std::fprintf(stderr, "no backend matching '%s' (or no CPU backend)\n", want);
        return 1;
    }

    std::vector<Case> cases;
    for (ggml_type kv : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
        cases.push_back(attn_case(kv, 128, 8, 4, 512, 64, true));    // decoder self-attention
        cases.push_back(attn_case(kv, 128, 8, 4, 512, 512, true));
        cases.push_back(attn_case(kv, 128, 8, 8, 71, 71, false));    // decoder cross-attention
        cases.push_back(attn_case(kv, 128, 8, 8, 375, 375, false));  // 30 s of encoder frames
        cases.push_back(attn_case(kv, 64, 16, 2, 2048, 1500, true));
        cases.push_back(attn_case(kv, 80, 4, 4, 33, 33, false));     // odd sizes
    }

    int failed = 0;
    for (const Case & c : cases) {
        double       us  = 0;
        const auto   a   = run(backend, c, 1234, bench ? &us : nullptr);
        const auto   b   = run(cpu, c, 1234);
        const double err = nmse(a, b);
        const bool   ok  = err < 1e-6;  // test-backend-ops' default bound
        failed += ok ? 0 : 1;
        std::printf("%-6s %-56s nmse %.3e", ok ? "OK" : "FAIL", c.name.c_str(), err);
        if (bench) {
            std::printf("  %8.1f us", us);
        }
        std::printf("\n");
    }
    ggml_backend_free(backend);
    ggml_backend_free(cpu);
    std::printf("%d of %zu cases failed\n", failed, cases.size());
    return failed == 0 ? 0 : 1;
}
