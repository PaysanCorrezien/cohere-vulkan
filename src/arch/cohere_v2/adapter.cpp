// arch/cohere_v2/adapter.cpp - merge a DoRA adapter into the encoder at load.
//
// Format "nano-dora-v1": a safetensors file with one F32 tensor `dora` and
// string metadata {format, scope = "full" | "upper", baseModel, revision}.
// For each adapted projection, in the order below, `dora` holds
//   a_t   [in  x r]  = A^T                (r = rank)
//   b_t   [r x out]  = (2 B)^T
//   scale [out]      = magnitude / ||W + 2 B A||_row
// and the adapted layer is y = (W x + 2 B A x) * scale (+ bias, unscaled, as
// PEFT applies it). That is a plain linear layer with
//   W' = diag(scale) (W + 2 B A),
// so the merge dequantizes W, applies it in F32 and re-quantizes to W's own
// type. Runtime cost after load is zero; the packs (qkv, gate||up) alias the
// merged tensors.

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "transcribe-log.h"
#include "transcribe-path.h"
#include "weights.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace transcribe::cohere_v2 {
namespace {

constexpr const char * kTag  = "cohere_v2/adapter";
constexpr int64_t      kRank = 16;

// Value of `"key":"..."` or the raw text after `"key":` up to `]`/`}`/`,`.
// The header is small, machine-written JSON; this reads only what we need.
std::string json_field(const std::string & json, size_t from, const char * key) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t            p      = json.find(needle, from);
    if (p == std::string::npos) {
        return {};
    }
    p = json.find(':', p + needle.size());
    if (p == std::string::npos) {
        return {};
    }
    ++p;
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\n' || json[p] == '\r')) {
        ++p;
    }
    if (p < json.size() && json[p] == '"') {
        const size_t e = json.find('"', p + 1);
        return e == std::string::npos ? std::string() : json.substr(p + 1, e - p - 1);
    }
    if (p < json.size() && json[p] == '[') {
        const size_t e = json.find(']', p);
        return e == std::string::npos ? std::string() : json.substr(p + 1, e - p - 1);
    }
    return {};
}

bool read_adapter(const char * path, std::vector<float> & data, bool & upper) {
    std::ifstream f(path_from_utf8(path), std::ios::binary);
    if (!f) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: cannot open %s", kTag, path);
        return false;
    }
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char *>(&hlen), sizeof(hlen));
    if (!f || hlen == 0 || hlen > (16u << 20)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s is not a safetensors file", kTag, path);
        return false;
    }
    std::string header(hlen, '\0');
    f.read(header.data(), static_cast<std::streamsize>(hlen));
    if (!f) {
        return false;
    }
    const size_t meta = header.find("\"__metadata__\"");
    if (meta == std::string::npos || json_field(header, meta, "format") != "nano-dora-v1") {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s: expected format nano-dora-v1", kTag, path);
        return false;
    }
    const std::string scope = json_field(header, meta, "scope");
    if (scope != "full" && scope != "upper") {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s: unknown scope '%s'", kTag, path, scope.c_str());
        return false;
    }
    upper            = scope == "upper";
    const size_t key = header.find("\"dora\"");
    if (key == std::string::npos || json_field(header, key, "dtype") != "F32") {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s: missing F32 tensor 'dora'", kTag, path);
        return false;
    }
    unsigned long long begin = 0, end = 0;
    if (std::sscanf(json_field(header, key, "data_offsets").c_str(), "%llu , %llu", &begin, &end) != 2 || end < begin ||
        (end - begin) % sizeof(float) != 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s: bad data_offsets", kTag, path);
        return false;
    }
    data.resize((end - begin) / sizeof(float));
    f.seekg(static_cast<std::streamoff>(sizeof(hlen) + hlen + begin));
    f.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(end - begin));
    if (!f) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s: truncated", kTag, path);
        return false;
    }
    for (const float v : data) {
        if (!std::isfinite(v)) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s: non-finite values", kTag, path);
            return false;
        }
    }
    return true;
}

// Projection order of the training pipeline (tools/personal-model/nano_adapter.py).
std::vector<ggml_tensor *> projections(Weights & w, bool upper) {
    std::vector<ggml_tensor *> out;
    const int                  n = static_cast<int>(w.blocks.size());
    for (int i = upper ? n / 2 : 0; i < n; ++i) {
        EncBlock & b = w.blocks[static_cast<size_t>(i)];
        for (ggml_tensor * t : { b.ff1_gate_w, b.ff1_up_w, b.ff1_down_w, b.attn_q_w, b.attn_k_w, b.attn_v_w,
                                 b.attn_out_w, b.ff2_gate_w, b.ff2_up_w, b.ff2_down_w }) {
            out.push_back(t);
        }
    }
    return out;
}

template <typename F> void parallel_rows(int64_t rows, F && fn) {
    const int64_t            n_threads = std::clamp<int64_t>(std::thread::hardware_concurrency(), 1, 16);
    const int64_t            chunk     = (rows + n_threads - 1) / n_threads;
    std::vector<std::thread> pool;
    for (int64_t r0 = 0; r0 < rows; r0 += chunk) {
        pool.emplace_back([&, r0] { fn(r0, std::min(rows, r0 + chunk)); });
    }
    for (auto & t : pool) {
        t.join();
    }
}

bool merge_one(ggml_tensor * t, const float * a_t, const float * b_t, const float * scale) {
    const int64_t in = t->ne[0], out = t->ne[1];
    const auto *  traits = ggml_get_type_traits(t->type);
    if (t->type != GGML_TYPE_F32 && traits->to_float == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s: type %s cannot be dequantized", kTag, t->name,
                ggml_type_name(t->type));
        return false;
    }
    const size_t         nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
    const size_t       row_bytes = ggml_row_size(t->type, in);
    std::vector<float> w(static_cast<size_t>(in * out));
    parallel_rows(out, [&](int64_t r0, int64_t r1) {
        std::vector<float> low(kRank);
        for (int64_t o = r0; o < r1; ++o) {
            float *         row = w.data() + o * in;
            const uint8_t * src = raw.data() + o * row_bytes;
            if (t->type == GGML_TYPE_F32) {
                std::memcpy(row, src, static_cast<size_t>(in) * sizeof(float));
            } else {
                traits->to_float(src, row, in);
            }
            for (int64_t r = 0; r < kRank; ++r) {
                low[r] = b_t[r * out + o];  // 2 B[o][r]
            }
            const float s = scale[o];
            for (int64_t i = 0; i < in; ++i) {
                const float * a = a_t + i * kRank;  // A[.][i]
                float         d = 0.0f;
                for (int64_t r = 0; r < kRank; ++r) {
                    d += low[r] * a[r];
                }
                row[i] = (row[i] + d) * s;
            }
        }
    });
    std::vector<uint8_t> merged(nbytes);
    parallel_rows(out, [&](int64_t r0, int64_t r1) {
        ggml_quantize_chunk(t->type, w.data() + r0 * in, merged.data() + r0 * row_bytes, 0, r1 - r0, in, nullptr);
    });
    ggml_backend_tensor_set(t, merged.data(), 0, nbytes);
    return true;
}

// Copy of the base GGUF with the merged projections written over their data,
// so a merged model can be cached and memory-mapped (same size and layout).
bool save_merged(const std::string & base, const char * out, const std::vector<ggml_tensor *> & targets) {
    gguf_init_params gp{};
    gp.no_alloc       = true;
    gguf_context * gg = gguf_init_from_file(base.c_str(), gp);
    if (gg == nullptr) {
        return false;
    }
    bool ok = true;
    {
        std::ifstream src(path_from_utf8(base), std::ios::binary);
        std::ofstream dst(out, std::ios::binary | std::ios::trunc);
        dst << src.rdbuf();
        dst.close();
        std::fstream f(out, std::ios::binary | std::ios::in | std::ios::out);
        for (ggml_tensor * t : targets) {
            const int64_t id = gguf_find_tensor(gg, t->name);
            if (id < 0 || gguf_get_tensor_size(gg, id) != ggml_nbytes(t)) {
                ok = false;
                break;
            }
            std::vector<uint8_t> bytes(ggml_nbytes(t));
            ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
            f.seekp(static_cast<std::streamoff>(gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, id)));
            f.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        }
        ok = ok && static_cast<bool>(f);
    }
    gguf_free(gg);
    log_msg(ok ? TRANSCRIBE_LOG_LEVEL_INFO : TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s merged model to %s", kTag,
            ok ? "saved" : "failed to save", out);
    return ok;
}

}  // namespace

transcribe_status merge_dora_adapter(Weights & w, const char * path, const std::string & base_path, const char * save) {
    std::vector<float> data;
    bool               upper = false;
    if (!read_adapter(path, data, upper)) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const std::vector<ggml_tensor *> targets = projections(w, upper);
    size_t                           need    = 0;
    for (const ggml_tensor * t : targets) {
        if (t == nullptr || ggml_n_dims(t) != 2) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: encoder projection missing", kTag);
            return TRANSCRIBE_ERR_GGUF;
        }
        need += static_cast<size_t>(t->ne[0] * kRank + kRank * t->ne[1] + t->ne[1]);
    }
    if (need != data.size()) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s holds %zu values, this model needs %zu (wrong base model?)", kTag,
                path, data.size(), need);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const float * p = data.data();
    for (ggml_tensor * t : targets) {
        const float * a_t   = p;
        const float * b_t   = a_t + t->ne[0] * kRank;
        const float * scale = b_t + kRank * t->ne[1];
        p                   = scale + t->ne[1];
        if (!merge_one(t, a_t, b_t, scale)) {
            return TRANSCRIBE_ERR_GGUF;
        }
    }
    if (save == nullptr) {
        save = std::getenv("TRANSCRIBE_COHERE_V2_ADAPTER_SAVE");
    }
    if (save != nullptr && save[0] != '\0') {
        if (!save_merged(base_path, save, targets)) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
    }
    log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: merged %zu %s-scope DoRA projections from %s", kTag, targets.size(),
            upper ? "upper" : "full", path);
    return TRANSCRIBE_OK;
}

}  // namespace transcribe::cohere_v2
