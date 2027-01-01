#include "meeting_adapter.h"

#include "transcribe-api-guard.h"
#include "transcribe-arch.h"
#include "transcribe-path.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

struct Entry {
    size_t begin;
    size_t end;
};

bool object(const std::string & json, const std::string & key, std::string & result) {
    const std::string pattern = "\"" + key + "\"";
    const size_t      p       = json.find(pattern);
    if (p == std::string::npos || json.find(pattern, p + pattern.size()) != std::string::npos) {
        return false;
    }
    size_t i = json.find(':', p + pattern.size());
    if (i == std::string::npos) {
        return false;
    }
    i = json.find_first_not_of(" \t\r\n", i + 1);
    if (i == std::string::npos || json[i] != '{') {
        return false;
    }
    bool in_string = false;
    bool escape    = false;
    int  depth     = 0;
    for (size_t j = i; j < json.size(); ++j) {
        char c = json[j];
        if (in_string) {
            if (escape) {
                escape = false;
            } else if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
        } else if (c == '"') {
            in_string = true;
        } else if (c == '{') {
            ++depth;
        } else if (c == '}' && --depth == 0) {
            result = json.substr(i, j - i + 1);
            return true;
        }
    }
    return false;
}

bool field(const std::string & json, const char * key, std::string & result) {
    const std::string pattern = std::string("\"") + key + "\"";
    size_t            p       = json.find(pattern);
    if (p == std::string::npos || json.find(pattern, p + pattern.size()) != std::string::npos) {
        return false;
    }
    p = json.find(':', p + pattern.size());
    if (p == std::string::npos) {
        return false;
    }
    p = json.find_first_not_of(" \t\r\n", p + 1);
    if (p == std::string::npos) {
        return false;
    }
    const char closing = json[p] == '"' ? '"' : json[p] == '[' ? ']' : 0;
    if (!closing) {
        return false;
    }
    const size_t q = json.find(closing, p + 1);
    if (q == std::string::npos) {
        return false;
    }
    result = json.substr(p + 1, q - p - 1);
    return true;
}

bool sizes(const std::string & value, std::vector<size_t> & out) {
    size_t p = 0;
    while (p < value.size()) {
        p = value.find_first_not_of(" \t\r\n", p);
        if (p == std::string::npos || value[p] < '0' || value[p] > '9') {
            return false;
        }
        size_t n = 0;
        while (p < value.size() && value[p] >= '0' && value[p] <= '9') {
            const size_t d = static_cast<size_t>(value[p++] - '0');
            if (n > (std::numeric_limits<size_t>::max() - d) / 10) {
                return false;
            }
            n = n * 10 + d;
        }
        out.push_back(n);
        p = value.find_first_not_of(" \t\r\n", p);
        if (p == std::string::npos) {
            return true;
        }
        if (value[p++] != ',') {
            return false;
        }
    }
    return false;
}

bool tensor_entry(const std::string & header,
                  const std::string & name,
                  size_t              in,
                  size_t              out,
                  size_t              payload,
                  Entry &             e) {
    std::string         obj, dtype, shape, offsets;
    std::vector<size_t> dims, bounds;
    if (!object(header, name, obj) || !field(obj, "dtype", dtype) || dtype != "F16" || !field(obj, "shape", shape) ||
        !sizes(shape, dims) || !field(obj, "data_offsets", offsets) || !sizes(offsets, bounds) || bounds.size() != 2 ||
        bounds[0] > bounds[1] || bounds[1] > payload) {
        return false;
    }
    if ((out == 0 && (dims.size() != 1 || dims[0] != in)) ||
        (out != 0 && (dims.size() != 2 || dims[0] != out || dims[1] != in))) {
        return false;
    }
    if (bounds[1] - bounds[0] != in * (out == 0 ? 1 : out) * 2) {
        return false;
    }
    e = { bounds[0], bounds[1] };
    return true;
}

struct Target {
    ggml_tensor ** slot;
    std::string    name;
    size_t         in;
    size_t         out;
    Entry          entry;
};

transcribe_status load(const transcribe_model * model, const char * path, transcribe_cohere_v2_meeting_adapter ** out) {
    if (!out) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    *out = nullptr;
    if (!model || !path || !model->arch || std::strcmp(model->arch->name, "cohere_v2") != 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto * m = static_cast<const transcribe::cohere_v2::CohereV2Model *>(model);
    if (!m->plan.primary) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    std::ifstream f(transcribe::path_from_utf8(path), std::ios::binary | std::ios::ate);
    if (!f) {
        return TRANSCRIBE_ERR_FILE_NOT_FOUND;
    }
    const auto file_size = f.tellg();
    if (file_size < 8 || file_size > 64 * 1024 * 1024) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    f.seekg(0);
    uint8_t bytes[8];
    if (!f.read(reinterpret_cast<char *>(bytes), 8)) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    uint64_t header_size = 0;
    for (int i = 0; i < 8; ++i) {
        header_size |= uint64_t(bytes[i]) << (8 * i);
    }
    if (header_size == 0 || header_size > 4 * 1024 * 1024 || header_size > static_cast<uint64_t>(file_size) - 8) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    std::string header(static_cast<size_t>(header_size), '\0');
    if (!f.read(header.data(), static_cast<std::streamsize>(header.size()))) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    std::string meta, format, rank, scale;
    if (!object(header, "__metadata__", meta) || !field(meta, "format", format) ||
        (format != "cohere-v2-ssa-v1" && format != "brassens-meetings-ssa-v1") || !field(meta, "rank", rank) ||
        rank.empty() || rank.size() > 3 || !field(meta, "scale", scale) || scale != "1") {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    size_t rank_size = 0;
    for (char c : rank) {
        if (c < '0' || c > '9') {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        rank_size = rank_size * 10 + static_cast<size_t>(c - '0');
    }
    if (!rank_size || rank_size > 128) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    const auto & hp = m->hparams;
    auto         a  = std::make_unique<transcribe_cohere_v2_meeting_adapter>();
    a->model        = m;
    a->encoder.resize(hp.enc_n_layers);
    a->decoder.resize(hp.dec_n_layers);
    std::vector<Target> targets;
    auto                add = [&](ggml_tensor ** slot, const std::string & name, size_t in, size_t outdim) {
        targets.push_back({
            slot, name, in, outdim, { 0, 0 }
        });
    };
    add(&a->w1, "speaker_kernel.0.weight", hp.enc_d_model, 768);
    add(&a->b1, "speaker_kernel.0.bias", 768, 0);
    add(&a->w2, "speaker_kernel.2.weight", 768, hp.enc_d_model);
    add(&a->b2, "speaker_kernel.2.bias", hp.enc_d_model, 0);
    auto pair = [&](MeetingPair & p, const std::string & prefix, size_t dim, size_t qdim, size_t vdim) {
        auto add_rank = [&](MeetingRank & rank, const char * name, size_t width) {
            const std::string root = prefix + name;
            add(&rank.down, root + ".lora_down.weight", dim, rank_size);
            add(&rank.up, root + ".lora_up.weight", rank_size, width);
        };
        add_rank(p.q, "q_proj", qdim);
        add_rank(p.v, "v_proj", vdim);
    };
    for (int i = 1; i < hp.enc_n_layers; i += 2) {
        pair(a->encoder[i], "model.encoder.layers." + std::to_string(i) + ".self_attn.", hp.enc_d_model, hp.enc_d_model,
             hp.enc_d_model);
    }
    for (int i = 0; i < hp.dec_n_layers; ++i) {
        pair(a->decoder[i], "model.decoder.layers." + std::to_string(i) + ".encoder_attn.", hp.dec_d_model,
             m->weights.dec_blocks[i].cross_q_w->ne[1], m->weights.dec_blocks[i].cross_v_w->ne[1]);
    }
    const size_t payload = static_cast<size_t>(file_size) - 8 - header.size();
    for (auto & t : targets) {
        if (!tensor_entry(header, t.name, t.in, t.out, payload, t.entry)) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
    }
    std::sort(targets.begin(), targets.end(),
              [](const Target & lhs, const Target & rhs) { return lhs.entry.begin < rhs.entry.begin; });
    size_t offset = 0;
    for (const auto & t : targets) {
        if (t.entry.begin != offset) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        offset = t.entry.end;
    }
    if (offset != payload) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * (targets.size() + 1);
    ip.no_alloc = true;
    a->ctx      = ggml_init(ip);
    if (!a->ctx) {
        return TRANSCRIBE_ERR_OOM;
    }
    for (auto & t : targets) {
        *t.slot = t.out ? ggml_new_tensor_2d(a->ctx, GGML_TYPE_F32, t.in, t.out) :
                          ggml_new_tensor_1d(a->ctx, GGML_TYPE_F32, t.in);
    }
    a->buffer = ggml_backend_alloc_ctx_tensors(a->ctx, m->plan.primary);
    if (!a->buffer) {
        return TRANSCRIBE_ERR_OOM;
    }
    for (auto & t : targets) {
        const size_t             n = (t.entry.end - t.entry.begin) / 2;
        std::vector<ggml_fp16_t> half(n);
        std::vector<float>       full(n);
        f.seekg(static_cast<std::streamoff>(8 + header.size() + t.entry.begin));
        if (!f.read(reinterpret_cast<char *>(half.data()), static_cast<std::streamsize>(n * 2))) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        for (size_t i = 0; i < n; ++i) {
            full[i] = ggml_fp16_to_fp32(half[i]);
            if (!std::isfinite(full[i])) {
                return TRANSCRIBE_ERR_INVALID_ARG;
            }
        }
        ggml_backend_tensor_set(*t.slot, full.data(), 0, n * sizeof(float));
    }
    *out = a.release();
    return TRANSCRIBE_OK;
}
}  // namespace

transcribe_cohere_v2_meeting_adapter::~transcribe_cohere_v2_meeting_adapter() {
    transcribe::safe_buffer_free(buffer);
    if (ctx) {
        ggml_free(ctx);
    }
}

extern "C" void transcribe_cohere_v2_meeting_run_ext_init(transcribe_cohere_v2_meeting_run_ext * ext) {
    if (!ext) {
        return;
    }
    *ext          = {};
    ext->ext.size = sizeof(*ext);
    ext->ext.kind = TRANSCRIBE_EXT_KIND_COHERE_V2_MEETING_RUN;
}

extern "C" transcribe_status transcribe_cohere_v2_meeting_adapter_load(const transcribe_model *                model,
                                                                       const char *                            path,
                                                                       transcribe_cohere_v2_meeting_adapter ** out) {
    if (out) {
        *out = nullptr;
    }
    return transcribe::api_guard_status(__func__, [&] { return load(model, path, out); });
}

extern "C" void transcribe_cohere_v2_meeting_adapter_free(transcribe_cohere_v2_meeting_adapter * adapter) {
    transcribe::api_guard_void(__func__, [&] { delete adapter; });
}
