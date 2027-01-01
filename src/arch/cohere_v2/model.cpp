// arch/cohere_v2/model.cpp - Cohere Transcribe 2 family handler: load,
// session, single-utterance run (with the reference's long-form chunking),
// and the offline batch (encoder per utterance, decoder batched).
//
// Reference: Transformers (cohere_asr_v2 modeling /
// processing, cohere_asr feature extraction). See cohere_v2.h for the
// precision regime and docs/porting/families/cohere_v2.md for the family.

#include "align.h"
#include "cohere_v2.h"
#include "decoder.h"
#include "encoder.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "longform.h"
#include "meeting_adapter.h"
#include "paging.h"
#include "text.h"
#include "transcribe-arch.h"
#include "transcribe-backend.h"
#include "transcribe-batch-util.h"
#include "transcribe-debug.h"
#include "transcribe-env.h"
#include "transcribe-flash-policy.h"
#include "transcribe-load-common.h"
#include "transcribe-loader.h"
#include "transcribe-log.h"
#include "transcribe-mel.h"
#include "transcribe-meta.h"
#include "transcribe-path.h"
#include "transcribe/cohere_v2.h"
#include "weights.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace transcribe::cohere_v2 {

extern const Arch arch;

static_assert(std::is_base_of_v<transcribe_model, CohereV2Model>);
static_assert(std::is_base_of_v<transcribe_session, CohereV2Session>);

CohereV2Model::CohereV2Model() = default;

CohereV2Model::~CohereV2Model() {
    if (draft_buffer) {
        safe_buffer_free(draft_buffer);
    }
    if (draft_ctx) {
        ggml_free(draft_ctx);
    }
    pages.reset();
    if (f32_ctx != nullptr) {
        ggml_free(f32_ctx);
        f32_ctx = nullptr;
    }
    if (f32_buffer != nullptr) {
        safe_buffer_free(f32_buffer);
        f32_buffer = nullptr;
    }
    if (bn_ctx != nullptr) {
        ggml_free(bn_ctx);
        bn_ctx = nullptr;
    }
    if (pack_ctx != nullptr) {
        ggml_free(pack_ctx);
        pack_ctx = nullptr;
    }
    if (bn_buffer != nullptr) {
        safe_buffer_free(bn_buffer);
        bn_buffer = nullptr;
    }
    if (ctx_meta != nullptr) {
        ggml_free(ctx_meta);
        ctx_meta = nullptr;
    }
    heads.reset();
    weight_storage.reset();
    for (auto it = plan.scheduler_list.rbegin(); it != plan.scheduler_list.rend(); ++it) {
        safe_backend_free(*it);
    }
    plan.scheduler_list.clear();
    plan.primary      = nullptr;
    plan.primary_kind = transcribe::BackendKind::Unknown;
}

CohereV2Session::~CohereV2Session() {
    caches.clear();  // frees the KV buffers before the base frees sched / compute_ctx
}

namespace {

constexpr const char * kTag = "cohere_v2";

// ggml-cpu's llamafile sgemm (F32 x F32, contiguous src1) needs >= 4 src1
// rows on these targets and handles any row count elsewhere; with fewer rows
// it falls back to the per-element vec_dot kernel, which accumulates in a
// different order (see DecodeOptions::force_vec_dot).
#if defined(__aarch64__) || defined(__ARM_NEON) || defined(__VXE__) || defined(__VXE2__)
constexpr int kSgemmMinRows = 4;
#else
constexpr int kSgemmMinRows = 1;
#endif

// Whether the CPU backend was built with llamafile sgemm (ggml-cpu.c drops it
// on ARM with SVE or i8mm, e.g. Apple M4, where every F32 mul_mat takes
// vec_dot). Asked through the registry (GGML_BACKEND_DL safe).
bool cpu_has_llamafile() {
    static const bool has = []() {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
        if (reg == nullptr) {
            return false;
        }
        auto get = reinterpret_cast<ggml_backend_get_features_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features"));
        if (get == nullptr) {
            return true;  // unknown: assume it may be used
        }
        for (const ggml_backend_feature * f = get(reg); f != nullptr && f->name != nullptr; ++f) {
            if (std::strcmp(f->name, "LLAMAFILE") == 0) {
                return true;
            }
        }
        return false;
    }();
    return has;
}

// ---------------------------------------------------------------------------
// Load-time weight transforms (new tensors in their own buffers; the GGUF
// tensors may be a read-only memory map and are never written).
// ---------------------------------------------------------------------------

// Promote every BF16 / F16 weight to F32 (exact upcast) and repoint its slot,
// on host backends only (CPU, and BLAS whose small matmuls fall back to the
// CPU backend). That is the reference-dtype parity regime: ggml-cpu's BF16 /
// F16 mul_mat rounds the activations to the weight type (vec_dot_type), F32 x
// F32 is its only exact-upcast path. GPU backends (Metal, Vulkan, ...) run
// the BF16 / F16 weights natively (half the weight memory; their kernels round
// the activations to bf16 / f16 inside the matmul, an accepted trade-off);
// quantized types are kept as stored everywhere.
// True when the file is a quantized preset (Q8_0, Q6_K, Q5_K_M, Q4_K_M or any
// other block quant): some encoder projection is block-quantized. It selects
// the CPU form of the pre-encode depthwise convs (EncoderConfig::dw_direct).
// Their own kernels are F32 in every file, so the choice keys on the main
// linear weights' type instead; BF16 / F16 / F32 files are the reference-dtype
// parity regime and keep the exact im2col form.
bool weights_are_quantized(const Weights & w) {
    for (const auto & b : w.blocks) {
        for (const ggml_tensor * t :
             { b.ff1_gate_w, b.ff1_up_w, b.ff1_down_w, b.attn_q_w, b.attn_k_w, b.attn_v_w, b.attn_out_w, b.conv_pw1_w,
               b.conv_pw2_w, b.ff2_gate_w, b.ff2_up_w, b.ff2_down_w }) {
            if (t != nullptr && ggml_is_quantized(t->type)) {
                return true;
            }
        }
    }
    return false;
}

bool promotes_weights(const CohereV2Model & m) {
    using transcribe::BackendKind;
    const BackendKind k = m.plan.primary_kind;
    return k == BackendKind::Cpu || k == BackendKind::Accel || k == BackendKind::Unknown;
}

transcribe_status promote_weights_to_f32(CohereV2Model & m) {
    if (!promotes_weights(m)) {
        return TRANSCRIBE_OK;
    }
    std::vector<ggml_tensor **> slots;
    for (ggml_tensor ** s : m.weights.all_slots()) {
        if ((*s)->type == GGML_TYPE_BF16 || (*s)->type == GGML_TYPE_F16) {
            slots.push_back(s);
        }
    }
    if (slots.empty()) {
        return TRANSCRIBE_OK;
    }
    ggml_init_params ip{};
    ip.mem_size   = (slots.size() + 1) * ggml_tensor_overhead() + 256;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    m.f32_ctx     = ggml_init(ip);
    if (m.f32_ctx == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    std::vector<ggml_tensor *> dst(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        const ggml_tensor * src = *slots[i];
        dst[i]                  = ggml_new_tensor(m.f32_ctx, GGML_TYPE_F32, ggml_n_dims(src), src->ne);
        ggml_set_name(dst[i], ggml_get_name(src));
    }
    m.f32_buffer = ggml_backend_alloc_ctx_tensors(m.f32_ctx, m.plan.primary);
    if (m.f32_buffer == nullptr) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: F32 weight buffer allocation failed", kTag);
        return TRANSCRIBE_ERR_OOM;
    }
    ggml_backend_buffer_set_usage(m.f32_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<uint8_t> raw;
    std::vector<float>   f32;
    size_t               n_params = 0;
    for (size_t i = 0; i < slots.size(); ++i) {
        ggml_tensor * src = *slots[i];
        const int64_t n   = ggml_nelements(src);
        raw.resize(ggml_nbytes(src));
        f32.resize(static_cast<size_t>(n));
        ggml_backend_tensor_get(src, raw.data(), 0, raw.size());
        if (src->type == GGML_TYPE_BF16) {
            ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(raw.data()), f32.data(), n);
        } else {
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), f32.data(), n);
        }
        ggml_backend_tensor_set(dst[i], f32.data(), 0, f32.size() * sizeof(float));
        *slots[i] = dst[i];
        n_params += static_cast<size_t>(n);
    }
    log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: promoted %zu BF16/F16 weights (%.1f M params) to F32", kTag, slots.size(),
            static_cast<double>(n_params) / 1e6);
    return TRANSCRIBE_OK;
}

// BatchNorm1d eval as y = x * alpha + beta, with torch's CPU formula
// (batch_norm_cpu_collect_linear_and_constant_terms): invstd = 1 /
// sqrt(var + eps), alpha = invstd * weight, beta = bias - mean * alpha (f32).
transcribe_status prepare_batch_norm(CohereV2Model & m) {
    const size_t     n_blocks = m.weights.blocks.size();
    const int        d        = m.hparams.enc_d_model;
    ggml_init_params ip{};
    ip.mem_size   = (2 * n_blocks + 1) * ggml_tensor_overhead() + 256;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    m.bn_ctx      = ggml_init(ip);
    if (m.bn_ctx == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    for (auto & b : m.weights.blocks) {
        b.conv_bn_alpha = ggml_new_tensor_1d(m.bn_ctx, GGML_TYPE_F32, d);
        b.conv_bn_beta  = ggml_new_tensor_1d(m.bn_ctx, GGML_TYPE_F32, d);
    }
    m.bn_buffer = ggml_backend_alloc_ctx_tensors(m.bn_ctx, m.plan.primary);
    if (m.bn_buffer == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    ggml_backend_buffer_set_usage(m.bn_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t       nb = static_cast<size_t>(d) * sizeof(float);
    std::vector<float> w(d), bias(d), rm(d), rv(d), alpha(d), beta(d);
    const float        eps = m.hparams.enc_bn_eps;
    for (auto & b : m.weights.blocks) {
        ggml_backend_tensor_get(b.conv_bn_w, w.data(), 0, nb);
        ggml_backend_tensor_get(b.conv_bn_b, bias.data(), 0, nb);
        ggml_backend_tensor_get(b.conv_bn_rm, rm.data(), 0, nb);
        ggml_backend_tensor_get(b.conv_bn_rv, rv.data(), 0, nb);
        for (int c = 0; c < d; ++c) {
            const float invstd = 1.0f / std::sqrt(rv[c] + eps);
            alpha[c]           = invstd * w[c];
            beta[c]            = bias[c] - rm[c] * alpha[c];
        }
        // Adapter export has completed. Only mutate writable device tensors, including
        // the depthwise kernels kept resident by the paged loader.
        if (m.plan.primary_kind == transcribe::BackendKind::Vulkan && b.conv_dw_w->type == GGML_TYPE_F32 &&
            !m.weight_storage.is_mapped(b.conv_dw_w)) {
            const int          taps = m.hparams.enc_conv_kernel;
            std::vector<float> kernel(size_t(d) * taps);
            ggml_backend_tensor_get(b.conv_dw_w, kernel.data(), 0, kernel.size() * sizeof(float));
            if (b.conv_dw_b) {
                ggml_backend_tensor_get(b.conv_dw_b, bias.data(), 0, nb);
            }
            for (int c = 0; c < d; ++c) {
                for (int j = 0; j < taps; ++j) {
                    kernel[c * taps + j] *= alpha[c];
                }
                if (b.conv_dw_b) {
                    beta[c] += bias[c] * alpha[c];
                }
            }
            ggml_backend_tensor_set(b.conv_dw_w, kernel.data(), 0, kernel.size() * sizeof(float));
            b.conv_dw_b     = b.conv_bn_beta;
            b.conv_bn_alpha = nullptr;
        } else {
            ggml_backend_tensor_set(b.conv_bn_alpha, alpha.data(), 0, nb);
        }
        ggml_backend_tensor_set(b.conv_bn_beta, beta.data(), 0, nb);
    }
    return TRANSCRIBE_OK;
}

// A [k, sum of rows] (or [sum of n] for vectors) view over parts that sit
// back to back in one backend buffer (same type and row size), aliasing their
// bytes: nothing is copied. Null when the parts are not laid out that way.
ggml_tensor * alias_concat(ggml_context * ctx, std::initializer_list<ggml_tensor *> parts) {
    ggml_tensor * first = *parts.begin();
    if (first == nullptr || first->buffer == nullptr) {
        return nullptr;
    }
    const bool vec  = ggml_n_dims(first) == 1;
    int64_t    n    = 0;
    char *     want = static_cast<char *>(first->data);
    for (ggml_tensor * t : parts) {
        if (t == nullptr || t->type != first->type || t->buffer != first->buffer || !ggml_is_contiguous(t) ||
            t->ne[2] != 1 || t->ne[3] != 1 || static_cast<char *>(t->data) != want ||
            (vec ? ggml_n_dims(t) != 1 : t->ne[0] != first->ne[0])) {
            return nullptr;
        }
        want += ggml_nbytes(t);
        n += vec ? t->ne[0] : t->ne[1];
    }
    ggml_tensor * p =
        vec ? ggml_new_tensor_1d(ctx, first->type, n) : ggml_new_tensor_2d(ctx, first->type, first->ne[0], n);
    if (p == nullptr || ggml_nbytes(p) != static_cast<size_t>(want - static_cast<char *>(first->data)) ||
        ggml_backend_tensor_alloc(first->buffer, p, first->data) != GGML_STATUS_SUCCESS) {
        return nullptr;
    }
    return p;
}

// Load-time packing, as causal_lm's pack_gate_up: q || k || v and gate || up
// (+ the encoder's gate || up biases) become one matmul each where the GGUF
// stores the parts back to back (the converter's order; both the mmap and the
// copying load paths keep it). A group laid out otherwise stays unpacked.
// Bit-identical: a matmul's rows do not depend on the other rows.
transcribe_status pack_weights(CohereV2Model & m) {
    ggml_init_params ip{};
    ip.mem_size   = (5 * m.weights.blocks.size() + 2 * m.weights.dec_blocks.size() + 1) * ggml_tensor_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    m.pack_ctx    = ggml_init(ip);
    if (m.pack_ctx == nullptr) {
        return TRANSCRIBE_ERR_OOM;
    }
    ggml_context * ctx   = m.pack_ctx;
    int            n_qkv = 0, n_gu = 0, n_dqkv = 0, n_dgu = 0;
    for (auto & b : m.weights.blocks) {
        b.attn_qkv_w = alias_concat(ctx, { b.attn_q_w, b.attn_k_w, b.attn_v_w });
        n_qkv += b.attn_qkv_w != nullptr;
        ggml_tensor * w1 = alias_concat(ctx, { b.ff1_gate_w, b.ff1_up_w });
        ggml_tensor * b1 = alias_concat(ctx, { b.ff1_gate_b, b.ff1_up_b });
        ggml_tensor * w2 = alias_concat(ctx, { b.ff2_gate_w, b.ff2_up_w });
        ggml_tensor * b2 = alias_concat(ctx, { b.ff2_gate_b, b.ff2_up_b });
        if (w1 != nullptr && b1 != nullptr) {
            b.ff1_gu_w = w1;
            b.ff1_gu_b = b1;
            ++n_gu;
        }
        if (w2 != nullptr && b2 != nullptr) {
            b.ff2_gu_w = w2;
            b.ff2_gu_b = b2;
            ++n_gu;
        }
    }
    for (auto & b : m.weights.dec_blocks) {
        b.self_qkv_w = alias_concat(ctx, { b.self_q_w, b.self_k_w, b.self_v_w });
        n_dqkv += b.self_qkv_w != nullptr;
        b.ff_gu_w = alias_concat(ctx, { b.ff_gate_w, b.ff_up_w });
        n_dgu += b.ff_gu_w != nullptr;
    }
    const size_t ne = m.weights.blocks.size(), nd = m.weights.dec_blocks.size();
    log_msg(TRANSCRIBE_LOG_LEVEL_DEBUG,
            "%s: packed (aliased, no copy): encoder qkv %d/%zu, gate+up %d/%zu; decoder qkv %d/%zu, gate+up %d/%zu",
            kTag, n_qkv, ne, n_gu, 2 * ne, n_dqkv, nd, n_dgu, nd);
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Load / session
// ---------------------------------------------------------------------------

extern transcribe_status load_header(Loader &, const transcribe_model_load_params *, transcribe_model **);
extern transcribe_status load_weights(Loader &, const transcribe_model_load_params *, transcribe_model *);
extern transcribe_status init_context(transcribe_model *, const transcribe_session_params *, transcribe_session **);
extern transcribe_status run(transcribe_session *, const float *, int, const transcribe_run_params *);
extern transcribe_status run_batch(transcribe_session *,
                                   const float * const *,
                                   const int *,
                                   int,
                                   const transcribe_run_params *);

transcribe_status load_header(Loader &                             loader,
                              const transcribe_model_load_params * params,
                              transcribe_model **                  out_model) {
    (void) params;
    auto m     = std::make_unique<CohereV2Model>();
    m->arch    = &arch;
    m->variant = loader.variant().empty() ? std::string("cohere-transcribe-2.0") : loader.variant();
    m->backend.clear();

    apply_family_invariants(*m);
    m->caps.n_languages = 0;
    m->caps.languages   = nullptr;
    if (const auto st = read_capability_kv(loader.gguf(), m->caps); st != TRANSCRIBE_OK) {
        return st;
    }
    bool word_timestamps = true;
    if (const auto st =
            read_optional_bool_kv(loader.gguf(), "stt.capability.word_timestamps", kTag, true, word_timestamps);
        st != TRANSCRIBE_OK) {
        return st;
    }
    m->token_as_word = word_timestamps;
    if (!word_timestamps) {
        m->caps.max_timestamp_kind = TRANSCRIBE_TIMESTAMPS_SEGMENT;
    }
    if (const auto st = read_languages_kv(loader.gguf(), *m); st != TRANSCRIBE_OK) {
        return st;
    }
    if (const auto st = read_hparams(loader.gguf(), m->hparams); st != TRANSCRIBE_OK) {
        return st;
    }
    if (const auto st = m->text.load(loader.gguf()); st != TRANSCRIBE_OK) {
        return st;
    }
    if (m->text.n_tokens() != m->hparams.vocab_size) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: tokenizer has %d tokens, decoder vocab_size %d", kTag,
                m->text.n_tokens(), m->hparams.vocab_size);
        return TRANSCRIBE_ERR_GGUF;
    }
    // Input contract (docs/input-limits.md, bucket 1 "chunked"): long audio is
    // cut by the reference energy chunker, so there is no input bound
    // (caps.max_audio_ms = 0) and the LimitsBasis stays zero (no context cap
    // on the audio). The decoder context (generation max_length, prompt
    // included; lowered, never raised, by the session n_ctx) bounds each
    // piece's transcript; reaching it is reported as OUTPUT_TRUNCATED.

    *out_model = m.release();
    return TRANSCRIBE_OK;
}

// ggml allocates every tensor in a context. Partition the metadata before
// allocation so ordinary transcription never reserves space for the heads.
static ggml_context * select_weights(ggml_context * all, bool heads) {
    size_t count = 0;
    for (auto * t = ggml_get_first_tensor(all); t; t = ggml_get_next_tensor(all, t)) {
        if ((std::strncmp(t->name, "ts.", 3) == 0) == heads) {
            ++count;
        }
    }
    if (count == 0) {
        return nullptr;
    }
    ggml_context * ctx = ggml_init({ count * ggml_tensor_overhead(), nullptr, true });
    if (ctx) {
        for (auto * t = ggml_get_first_tensor(all); t; t = ggml_get_next_tensor(all, t)) {
            if ((std::strncmp(t->name, "ts.", 3) == 0) == heads) {
                ggml_set_name(ggml_dup_tensor(ctx, t), t->name);
            }
        }
    }
    return ctx;
}

static transcribe_status ensure_timestamp_heads(CohereV2Model & m) {
    if (m.heads) {
        return TRANSCRIBE_OK;
    }
    if (!path_is_present(m.model_path.c_str())) {
        return TRANSCRIBE_ERR_FILE_NOT_FOUND;
    }
    ggml_context *                                      meta = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_from_file(m.model_path.c_str(), { true, &meta }),
                                                             gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> all(meta, ggml_free);
    if (!file || !all) {
        return TRANSCRIBE_ERR_GGUF;
    }
    auto heads = std::make_unique<TimestampStorage>();
    heads->ctx.reset(select_weights(all.get(), true));
    TimestampWeights weights;
    if (!heads->ctx || build_timestamp_weights(heads->ctx.get(), m.hparams, weights) != TRANSCRIBE_OK) {
        return TRANSCRIBE_ERR_GGUF;
    }
    transcribe_model_load_params params{};
    transcribe_model_load_params_init(&params);
    params.no_mmap = m.no_mmap;
    if (const auto st = load_common::load_weights(m.model_path, file.get(), heads->ctx.get(), m.plan, &params, kTag,
                                                  heads->storage);
        st != TRANSCRIBE_OK) {
        return st;
    }
    m.weights.heads = std::move(weights);
    m.heads         = std::move(heads);
    return TRANSCRIBE_OK;
}

transcribe_status load_weights(Loader & loader, const transcribe_model_load_params * params, transcribe_model * model) {
    auto * m = static_cast<CohereV2Model *>(model);

    // Mel frontend (the reference CohereAsrFeatureExtractor, dither off).
    {
        const HParams &       hp = m->hparams;
        transcribe::MelConfig cfg{};
        cfg.sample_rate       = hp.fe_sample_rate;
        cfg.num_mels          = hp.n_mels;
        cfg.n_fft             = hp.fe_n_fft;
        cfg.win_length        = hp.fe_win_length;
        cfg.hop_length        = hp.fe_hop_length;
        cfg.pre_emphasis      = hp.fe_pre_emphasis;
        cfg.f_min             = hp.fe_f_min;
        cfg.f_max             = hp.fe_f_max;
        cfg.pad_mode          = hp.fe_pad_mode;
        cfg.window_type       = "hann_symmetric";
        cfg.normalize         = "per_feature";
        using R               = load_common::ReadF32Result;
        const size_t fb_elems = static_cast<size_t>(cfg.num_mels) * static_cast<size_t>(cfg.n_fft / 2 + 1);
        if (load_common::read_f32_tensor_checked(loader.gguf(), loader.path(), "frontend.mel_filterbank", fb_elems,
                                                 kTag, cfg.filterbank) != R::Ok ||
            load_common::read_f32_tensor_checked(loader.gguf(), loader.path(), "frontend.window",
                                                 static_cast<size_t>(cfg.win_length), kTag, cfg.window) != R::Ok) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: frontend.mel_filterbank / frontend.window missing or malformed",
                    kTag);
            return TRANSCRIBE_ERR_GGUF;
        }
        m->mel.emplace(cfg);
    }

    m->model_path = std::filesystem::absolute(path_from_utf8(loader.path())).u8string();
    m->no_mmap    = params && params->no_mmap;
    ggml_context *                                      meta = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf_data(
        gguf_init_from_file(loader.path().c_str(), { true, &meta }), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> all(meta, ggml_free);
    if (!gguf_data || !all) {
        return TRANSCRIBE_ERR_GGUF;
    }
    if (m->caps.max_timestamp_kind == TRANSCRIBE_TIMESTAMPS_WORD) {
        TimestampWeights check;
        if (const auto st = build_timestamp_weights(meta, m->hparams, check); st != TRANSCRIBE_OK) {
            return st;
        }
    }
    m->ctx_meta = select_weights(meta, false);
    if (const auto st = build_weights(m->ctx_meta, m->hparams, m->weights); st != TRANSCRIBE_OK) {
        return st;
    }
    const transcribe_backend_request req = (params != nullptr) ? params->backend : TRANSCRIBE_BACKEND_AUTO;
    if (const auto st = load_common::init_backends(req, (params != nullptr) ? params->device : nullptr, kTag, m->plan);
        st != TRANSCRIBE_OK) {
        return st;
    }
    m->backend                           = ggml_backend_name(m->plan.primary);
    m->primary_backend                   = m->plan.primary;
    const char *                 adapter = (params != nullptr) ? params->adapter_path : nullptr;
    transcribe_model_load_params owned_params{};
    if (adapter != nullptr && adapter[0] != '\0') {
        // Merging writes the weights in place: they must live in an owned
        // buffer, not a read-only file mapping.
        transcribe_model_load_params_init(&owned_params);
        if (params != nullptr) {
            owned_params = *params;
        }
        owned_params.no_mmap = true;
        params               = &owned_params;
    }
    const int paged_percent = params != nullptr ? params->encoder_paged_percent : 0;
    const int page_group    = params != nullptr ? params->encoder_page_group : 0;
    if (paged_percent < 0 || paged_percent > 100 || page_group < 0 || page_group > 16) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: invalid encoder paging options", kTag);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (params != nullptr && params->draft_path != nullptr) {
        m->draft_request = params->draft_path;
    }
    int resident = m->hparams.enc_n_layers - (m->hparams.enc_n_layers * paged_percent + 99) / 100;
    if (const char * value = std::getenv("TRANSCRIBE_COHERE_V2_RESIDENT_BLOCKS"); value && *value) {
        const auto end    = value + std::strlen(value);
        const auto result = std::from_chars(value, end, resident);
        if (result.ec != std::errc{} || result.ptr != end || resident < 0) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: expected a nonnegative resident block count", kTag);
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
    }
    if (resident < m->hparams.enc_n_layers) {
        if ((adapter && *adapter) ||
            (m->plan.primary_kind != BackendKind::Vulkan && m->plan.primary_kind != BackendKind::Cpu)) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: paging requires Vulkan or CPU and no adapter", kTag);
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        m->pages              = std::make_unique<EncoderPages>();
        m->pages->resident    = resident;
        m->pages->promote     = promotes_weights(*m);
        // Nano did not recover enough transfer time to justify holding extra states.
        m->pages->group_limit = page_group > 0 ? page_group : m->hparams.enc_n_layers == 24 ? 1 : 4;
        if (const char * value = std::getenv("TRANSCRIBE_COHERE_V2_PAGE_GROUP"); value && *value) {
            const auto end    = value + std::strlen(value);
            auto &     limit  = m->pages->group_limit;
            const auto result = std::from_chars(value, end, limit);
            if (result.ec != std::errc{} || result.ptr != end || limit < 1 || limit > 16) {
                log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: expected a paging group size from 1 to 16", kTag);
                return TRANSCRIBE_ERR_INVALID_ARG;
            }
        }
    }
    if (const auto st = m->pages ? m->pages->load(*m, loader.path(), gguf_data.get()) :
                                   load_common::load_weights(loader.path(), gguf_data.get(), m->ctx_meta, m->plan,
                                                             params, kTag, m->weight_storage);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (adapter != nullptr && adapter[0] != '\0') {
        if (const auto st = merge_dora_adapter(m->weights, adapter, loader.path(), params->adapter_save_path);
            st != TRANSCRIBE_OK) {
            return st;
        }
    }

    m->quantized_weights = weights_are_quantized(m->weights);
    log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: %s weights: pre-encode depthwise convs %s on the CPU", kTag,
            m->quantized_weights ? "quantized" : "reference-dtype",
            m->quantized_weights ? "use the direct op" : "keep the im2col form");
    if (const auto st = promote_weights_to_f32(*m); st != TRANSCRIBE_OK) {
        return st;
    }
    if (const auto st = prepare_batch_norm(*m); st != TRANSCRIBE_OK) {
        return st;
    }
    if (const auto st = pack_weights(*m); st != TRANSCRIBE_OK) {
        return st;
    }
    return TRANSCRIBE_OK;
}

transcribe_status init_context(transcribe_model *                model,
                               const transcribe_session_params * params,
                               transcribe_session **             out_ctx) {
    if (model == nullptr || model->arch != &arch || params == nullptr) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto s       = std::make_unique<CohereV2Session>();
    s->model     = model;
    s->n_threads = params->n_threads;
    s->kv_type   = params->kv_type;
    s->n_ctx     = transcribe_session_params_n_ctx(params);
    *out_ctx     = s.release();
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Per-run configuration
// ---------------------------------------------------------------------------

bool load_draft(CohereV2Model & model, const char * path) {
    if (model.draft_ctx) {
        return model.draft_path == path;
    }
    ggml_context *                                      meta = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_from_file(path, { true, &meta }), gguf_free);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(meta, ggml_free);
    if (!file || !meta || gguf_get_n_tensors(file.get()) != 35) {
        return false;
    }
    auto valid = [&](const std::string & name, int width, int rows = 1, bool quant = false) {
        auto * t = ggml_get_tensor(meta, name.c_str());
        return t && t->ne[0] == width && ggml_nrows(t) == rows &&
               (quant ? t->type == GGML_TYPE_Q8_0 && t->ne[1] == rows : t->type == GGML_TYPE_F32);
    };
    auto linear = [&](const std::string & key, int in, int out) {
        return valid(key + ".weight", in, out, true) && valid(key + ".bias", out);
    };
    if (!linear("in_proj", model.hparams.enc_d_model, 768) || !linear("up", 768, 1536) ||
        !linear("classifier", 768, 16385) || !valid("out_norm.weight", 768)) {
        return false;
    }
    for (const std::string p : { "pre_blocks.0.", "pre_blocks.1.", "blocks.0.", "blocks.1." }) {
        if (!valid(p + "norm1.weight", 768) || !valid(p + "dwconv.weight", 7, 768) || !valid(p + "dwconv.bias", 768) ||
            !linear(p + "pw1", 768, 1536) || !linear(p + "pw2", 768, 768)) {
            return false;
        }
    }
    auto * buffer = ggml_backend_alloc_ctx_tensors(meta, model.plan.primary);
    if (!buffer) {
        return false;
    }
    std::unique_ptr<ggml_backend_buffer, decltype(&safe_buffer_free)> owner(buffer, safe_buffer_free);
    std::ifstream                                                     input(path_from_utf8(path), std::ios::binary);
    std::vector<char>                                                 chunk(1024 * 1024);
    for (int i = 0; i < 35; ++i) {
        auto * tensor = ggml_get_tensor(meta, gguf_get_tensor_name(file.get(), i));
        input.seekg(gguf_get_data_offset(file.get()) + gguf_get_tensor_offset(file.get(), i));
        for (size_t offset = 0; offset < ggml_nbytes(tensor); offset += chunk.size()) {
            const size_t size = std::min(chunk.size(), ggml_nbytes(tensor) - offset);
            if (!input.read(chunk.data(), size)) {
                return false;
            }
            ggml_backend_tensor_set(tensor, chunk.data(), offset, size);
        }
    }
    model.draft_path   = path;
    model.draft_buffer = owner.release();
    model.draft_ctx    = ctx.release();
    return true;
}

struct RunConfig {
    const transcribe_cohere_v2_meeting_run_ext * meeting     = nullptr;
    bool                                         draft       = false;
    bool                                         token_probs = true;
    std::vector<int32_t>                         prompt;
    std::string                                  language;  // a code, or "auto"
    transcribe_timestamp_kind                    ts_kind = TRANSCRIBE_TIMESTAMPS_WORD;
    DumpLevel                                    dump    = DumpLevel::None;
    int                                          cap     = 0;  // total sequence cap (prompt included)
    ggml_type                                    kv_type = GGML_TYPE_F32;

    bool want_words() const { return ts_kind == TRANSCRIBE_TIMESTAMPS_WORD; }
};

DumpLevel resolve_dump_level() {
    if (!transcribe::debug::enabled()) {
        return DumpLevel::None;
    }
    const char * v = transcribe::env::str("TRANSCRIBE_COHERE_V2_DUMP_LEVEL");
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "full") == 0) {
        return DumpLevel::Full;
    }
    if (std::strcmp(v, "light") == 0) {
        return DumpLevel::Light;
    }
    if (std::strcmp(v, "decoder") == 0) {
        return DumpLevel::Decoder;
    }
    if (std::strcmp(v, "none") != 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: unknown TRANSCRIBE_COHERE_V2_DUMP_LEVEL=%s; dumping nothing", kTag, v);
    }
    return DumpLevel::None;
}

bool accepts_ext_kind(const transcribe_model *, transcribe_ext_slot slot, uint32_t kind) {
    return slot == TRANSCRIBE_EXT_SLOT_RUN &&
           (kind == TRANSCRIBE_EXT_KIND_COHERE_V2_RUN || kind == TRANSCRIBE_EXT_KIND_COHERE_V2_MEETING_RUN);
}

transcribe_status run_validate(const transcribe_session *, const transcribe_run_params * params) {
    if (params && params->family && params->family->kind == TRANSCRIBE_EXT_KIND_COHERE_V2_MEETING_RUN) {
        return transcribe_ext_check(params->family, TRANSCRIBE_EXT_KIND_COHERE_V2_MEETING_RUN,
                                    sizeof(transcribe_cohere_v2_meeting_run_ext));
    }
    return transcribe_ext_check(params ? params->family : nullptr, TRANSCRIBE_EXT_KIND_COHERE_V2_RUN,
                                sizeof(transcribe_cohere_v2_run_ext));
}

bool decoder_flash(const CohereV2Model * m, ggml_type kv_type);

transcribe_status make_run_config(CohereV2Session *             s,
                                  CohereV2Model *               m,
                                  const transcribe_run_params * params,
                                  RunConfig &                   rc) {
    const HParams & hp = m->hparams;

    if (const auto st = run_validate(s, params); st != TRANSCRIBE_OK) {
        return st;
    }
    if (params && params->family && params->family->kind == TRANSCRIBE_EXT_KIND_COHERE_V2_RUN) {
        rc.token_probs = !reinterpret_cast<const transcribe_cohere_v2_run_ext *>(params->family)->disable_token_probs;
    }

    // Prompt: prefix + style + language (P apply_transcription_request).
    rc.prompt = hp.prompt_prefix_ids;
    std::string style;
    switch (params != nullptr ? params->transcript_style : TRANSCRIBE_TRANSCRIPT_STYLE_DEFAULT) {
        case TRANSCRIBE_TRANSCRIPT_STYLE_VERBATIM:
            style = "verbatim";
            break;
        case TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN:
            style = "clean";
            break;
        default:
            style = hp.prompt_default_style;
            break;
    }
    int32_t style_id = -1;
    for (size_t i = 0; i < hp.prompt_styles.size(); ++i) {
        if (hp.prompt_styles[i] == style) {
            style_id = hp.prompt_style_ids[i];
        }
    }
    if (style_id < 0) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: transcript style \"%s\" is not in the model's prompt", kTag,
                style.c_str());
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    rc.prompt.push_back(style_id);
    if (params == nullptr || params->language == nullptr || params->language[0] == '\0') {
        rc.language = "auto";
        rc.prompt.push_back(hp.prompt_auto_language_id);
    } else {
        rc.language     = params->language;
        int32_t lang_id = -1;
        for (size_t i = 0; i < hp.prompt_languages.size(); ++i) {
            if (hp.prompt_languages[i] == rc.language) {
                lang_id = hp.prompt_language_ids[i];
            }
        }
        if (lang_id < 0) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: unsupported language \"%s\"", kTag, rc.language.c_str());
            return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
        }
        rc.prompt.push_back(lang_id);
    }

    // Piece spans are available without running the word alignment heads.
    const transcribe_timestamp_kind req = params != nullptr ? params->timestamps : TRANSCRIBE_TIMESTAMPS_AUTO;
    rc.ts_kind                          = req == TRANSCRIBE_TIMESTAMPS_AUTO ? TRANSCRIBE_TIMESTAMPS_SEGMENT : req;
    if (req == TRANSCRIBE_TIMESTAMPS_TOKEN) {
        rc.ts_kind = TRANSCRIBE_TIMESTAMPS_WORD;
    }
    rc.dump           = resolve_dump_level();
    const char * path = m->draft_request.empty() ? std::getenv("TRANSCRIBE_COHERE_V2_DRAFT") : m->draft_request.c_str();
    rc.draft          = path && *path && rc.language == "en" && rc.dump == DumpLevel::None &&
                        m->plan.primary_kind == transcribe::BackendKind::Vulkan;

    if (path && *path && (!rc.draft || !load_draft(*m, path))) {
        // draft_path documents these runs as normal; the variable is a request to check.
        const bool expected = !rc.draft && !m->draft_request.empty();
        log_msg(expected ? TRANSCRIBE_LOG_LEVEL_DEBUG : TRANSCRIBE_LOG_LEVEL_WARN,
                "%s: draft unavailable, using normal decoding. Requires English, Vulkan, no dumps and a head made for "
                "this model",
                kTag);
        rc.draft = false;
    }

    // Sequence cap: generation_config.max_length (prompt included); the
    // session n_ctx knob may only lower it.
    rc.cap = hp.gen_max_length;
    if (s->n_ctx > 0 && s->n_ctx < rc.cap) {
        rc.cap = s->n_ctx;
    }
    if (rc.cap < static_cast<int>(rc.prompt.size()) + 1) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: n_ctx %d leaves no room for the %zu-token prompt", kTag, rc.cap,
                rc.prompt.size());
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    // Auto halves the decoder caches when the weights are quantized anyway and
    // decoder flash attention reads F16 directly.
    const bool f16 = s->kv_type == TRANSCRIBE_KV_TYPE_F16 ||
                     (s->kv_type == TRANSCRIBE_KV_TYPE_AUTO && m->quantized_weights && decoder_flash(m, GGML_TYPE_F16));
    rc.kv_type     = f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Compute helpers
// ---------------------------------------------------------------------------

bool primary_is_cpu(const CohereV2Model * m) {
    return m->plan.primary_kind == transcribe::BackendKind::Cpu;
}

// Greedy steps chained per decode graph compute (DecodeOptions::unroll).
// Metal only: each compute there has a fixed submit / wait cost, while the
// steps run past eos are wasted. Measured on an M5 Pro (10 min of audio,
// decode time): 4 steps cut Nano by 12% and 2B by 4%; 2 or 8 are no better;
// short 2B clips lose ~1% to the overshoot. Other GPU backends keep one step
// per compute until measured. TRANSCRIBE_COHERE_V2_DECODE_UNROLL overrides
// (1 = off; at most 16, which keeps a 2B graph within its node budget).
constexpr int kDecodeUnroll = 4;

// Vulkan: measured on an Intel Arc 140V (Lunar Lake, Windows), Nano Q8_0,
// 6 s and 10 s clips, warm, interleaved runs: 2 steps cut 5-10% of total
// time; 4 and 8 were no better. Other Vulkan GPUs are not measured yet.
constexpr int kDecodeUnrollVulkan = 2;

int decode_unroll(const CohereV2Model * m) {
    const transcribe::BackendKind kind = m->plan.primary_kind;
    if (kind != transcribe::BackendKind::Metal && kind != transcribe::BackendKind::Vulkan) {
        return 1;
    }
    if (const char * env = transcribe::env::str("TRANSCRIBE_COHERE_V2_DECODE_UNROLL"); env != nullptr && env[0]) {
        return std::clamp(std::atoi(env), 1, 16);
    }
    return kind == transcribe::BackendKind::Metal ? kDecodeUnroll : kDecodeUnrollVulkan;
}

transcribe_status new_compute_ctx(CohereV2Session * s, size_t n_tensors, size_t graph_size) {
    if (s->compute_ctx != nullptr) {
        ggml_free(s->compute_ctx);
        s->compute_ctx = nullptr;
    }
    ggml_init_params ip{};
    ip.mem_size    = n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false) + 4096;
    ip.mem_buffer  = nullptr;
    ip.no_alloc    = true;
    s->compute_ctx = ggml_init(ip);
    return s->compute_ctx != nullptr ? TRANSCRIBE_OK : TRANSCRIBE_ERR_OOM;
}

size_t scheduler_capacity(const CohereV2Model * m, size_t streams) {
    const auto & hp      = m->hparams;
    const auto   encoder = m->pages ? m->pages->graph_capacity(hp) : encoder_graph_capacity(hp);
    const size_t steps   = streams > 1 ? streams : static_cast<size_t>(decode_unroll(m));
    const auto   decoder = std::min<size_t>(32768, 1024 + 80 * static_cast<size_t>(hp.dec_n_layers) * steps);
    return std::max(encoder, decoder);
}

transcribe_status ensure_sched(CohereV2Session * s, CohereV2Model * m, size_t streams = 1) {
    const size_t capacity = scheduler_capacity(m, streams);
    if (s->sched && s->scheduler_capacity < capacity) {
        safe_sched_free(std::exchange(s->sched, nullptr));
    }
    if (s->sched == nullptr) {
        s->scheduler_capacity = capacity;
        s->sched = ggml_backend_sched_new(m->plan.scheduler_list.data(), nullptr,
                                          static_cast<int>(m->plan.scheduler_list.size()), capacity, false, true);
        if (s->sched == nullptr) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: ggml_backend_sched_new failed", kTag);
            return TRANSCRIBE_ERR_BACKEND;
        }
    }
    transcribe::configure_sched_n_threads(s->sched, s->n_threads);
    return TRANSCRIBE_OK;
}

transcribe_status alloc_and_compute(CohereV2Session *                s,
                                    ggml_cgraph *                    g,
                                    const std::function<void()> &    fill,
                                    const char *                     what,
                                    std::future<transcribe_status> * input = nullptr) {
    ggml_backend_sched_reset(s->sched);
    if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(s->sched, g, kTag)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s graph allocation failed (out of memory)", kTag, what);
        return TRANSCRIBE_ERR_OOM;
    }
    if (input && input->valid()) {
        if (const auto st = input->get(); st != TRANSCRIBE_OK) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s input failed (%s)", kTag, what, transcribe_status_string(st));
            return st;
        }
    }
    fill();
    if (const ggml_status gs = ggml_backend_sched_graph_compute(s->sched, g); gs != GGML_STATUS_SUCCESS) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: %s compute failed (%d)", kTag, what, static_cast<int>(gs));
        return TRANSCRIBE_ERR_BACKEND;
    }
    return TRANSCRIBE_OK;
}

void dump_list(const std::vector<std::pair<std::string, ggml_tensor *>> & dumps) {
    for (const auto & kv : dumps) {
        transcribe::debug::dump_tensor(kv.first.c_str(), kv.second, kTag);
    }
}

// ---------------------------------------------------------------------------
// Encoder pass of one piece of audio
// ---------------------------------------------------------------------------

struct Encoded {
    std::vector<int32_t> draft;
    int                  n_mel_valid = 0;  // L
    int                  T_full      = 0;
    int                  T_valid     = 0;
    std::vector<float>   enc_dec;  // [T_valid, D] row-major
    std::vector<float>   ctc;      // [T_full, n_classes] (heads)
    std::vector<float>   wbh;      // [L, 2] (heads)
    int64_t              mel_us = 0;
    int64_t              enc_us = 0;
};

void read_outputs(const EncoderGraph & eg, const HParams & hp, bool heads, Encoded & out) {
    const int D = hp.dec_d_model;
    out.enc_dec.resize(static_cast<size_t>(D) * out.T_valid);
    ggml_backend_tensor_get(eg.enc_dec_out, out.enc_dec.data(), 0, out.enc_dec.size() * sizeof(float));
    out.draft.clear();
    int previous = -1;
    for (auto * tile : eg.draft_ids) {
        std::vector<int32_t> ids(ggml_nelements(tile));
        ggml_backend_tensor_get(tile, ids.data(), 0, ids.size() * sizeof(int32_t));
        for (int id : ids) {
            if (id != previous && id != 16384 && id != hp.eos_id) {
                out.draft.push_back(id);
            }
            previous = id;
        }
    }
    if (heads) {
        out.ctc.resize(static_cast<size_t>(hp.ctc_n_classes) * out.T_full);
        ggml_backend_tensor_get(eg.ctc_logits, out.ctc.data(), 0, out.ctc.size() * sizeof(float));
        out.wbh.resize(static_cast<size_t>(2) * out.n_mel_valid);
        ggml_backend_tensor_get(eg.wbh_logits, out.wbh.data(), 0, out.wbh.size() * sizeof(float));
    } else {
        out.ctc.clear();
        out.wbh.clear();
    }
}

struct GroupPiece {
    EncoderGraph                    graph;
    std::vector<float>              mel;
    Encoded                         output;
    std::vector<std::vector<float>> states;
};

transcribe_status extract_mel(CohereV2Model * m, const float * pcm, size_t count, std::vector<float> & buf) {
    int bins = 0, frames = 0;
    if (auto st = m->mel->compute(pcm, count, buf, bins, frames); st != TRANSCRIBE_OK) {
        return st;
    }
    const auto & hp    = m->hparams;
    const int    valid = static_cast<int>(count / hp.fe_hop_length);
    return bins == hp.n_mels && frames == m->mel->n_frames_for(count) && frames == valid + 1 ? TRANSCRIBE_OK :
                                                                                               TRANSCRIBE_ERR_BACKEND;
}

struct MelLookahead {
    const float *                  pcm;
    const std::vector<ChunkSpan> & spans;
    size_t                         next = 0;
    std::vector<float>             buffer;
    // Destroy first so early returns join the worker before releasing its buffer.
    std::future<transcribe_status> pending;

    void start(CohereV2Model * m) {
        if (next >= spans.size()) {
            return;
        }
        const auto   span  = spans[next];
        const size_t count = span.end - span.start;
        if (count < size_t(2 * m->hparams.fe_hop_length)) {
            return;
        }
        try {
            pending = std::async(std::launch::async,
                                 [this, m, span, count] { return extract_mel(m, pcm + span.start, count, buffer); });
        } catch (const std::system_error &) {
            // The next piece can still compute its own mel.
        }
    }
};

struct EncodeOptions {
    const transcribe_cohere_v2_meeting_run_ext * meeting       = nullptr;
    MelLookahead *                               ahead         = nullptr;
    bool                                         draft         = false;
    GroupPiece *                                 group         = nullptr;
    bool                                         heads         = false;
    DumpLevel                                    dump          = DumpLevel::None;
    bool                                         long_form     = false;
    // Batch parity dumps: "" = single path (dec.enc_out, wbh.logits),
    // ".b<i>" = batched utterance i; nullptr = none.
    const char *                                 parity_suffix = nullptr;
};

transcribe_status encode_piece(CohereV2Session *     s,
                               CohereV2Model *       m,
                               const float *         pcm,
                               size_t                n_samples,
                               const EncodeOptions & opt,
                               Encoded &             out) {
    const HParams & hp = m->hparams;
    if (n_samples < static_cast<size_t>(2 * hp.fe_hop_length)) {
        // Per-feature normalization needs >= 2 valid mel frames (variance /
        // (L - 1)); the reference produces NaN features below that.
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: audio too short (%zu samples, need >= %d)", kTag, n_samples,
                2 * hp.fe_hop_length);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    out.n_mel_valid       = static_cast<int>(n_samples / static_cast<size_t>(hp.fe_hop_length));
    const int T_mel       = m->mel->n_frames_for(n_samples);
    int64_t   mel_end     = 0;
    auto      compute_mel = [&]() {
        const int64_t start = ggml_time_us();
        const auto    st    = extract_mel(m, pcm, n_samples, s->mel_buf);
        mel_end             = ggml_time_us();
        out.mel_us          = mel_end - start;
        return st;
    };
    // Graph shapes depend on the sample count alone. Join before the first
    // upload, while the scheduler and backend stay on the calling thread.
    std::future<transcribe_status> pending;
#ifndef TRANSCRIBE_ENABLE_VALIDATION_HOOKS
    const bool prefetched = opt.ahead && opt.ahead->pending.valid();
    if (prefetched) {
        const auto start = ggml_time_us();
        if (auto st = opt.ahead->pending.get(); st != TRANSCRIBE_OK) {
            return st;
        }
        opt.ahead->buffer.swap(s->mel_buf);
        out.mel_us = ggml_time_us() - start;
    } else if (m->plan.primary_kind == transcribe::BackendKind::Vulkan && !m->pages && !opt.group &&
               opt.dump == DumpLevel::None && n_samples >= static_cast<size_t>(hp.fe_sample_rate)) {
        try {
            pending = std::async(std::launch::async, compute_mel);
        } catch (const std::system_error &) {
            // Thread creation failed. Use the synchronous path below.
        }
    }
#else
    constexpr bool prefetched = false;
#endif
    if (!prefetched && !pending.valid()) {
        if (const auto st = compute_mel(); st != TRANSCRIBE_OK) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: mel frontend failed (%s)", kTag, transcribe_status_string(st));
            return st;
        }
    }
#ifdef TRANSCRIBE_ENABLE_VALIDATION_HOOKS
    // Validation hook (compiled in only with -DTRANSCRIBE_ENABLE_VALIDATION_HOOKS):
    // TRANSCRIBE_MEL_FROM_REF=<ref dir> replaces the C++ mel of a single-piece
    // run with the reference's enc.mel.in (same shape), so graph drift can be
    // measured apart from the C++ frontend's. Long-form pieces are not
    // supported (each chunk has its own mel).
    if (const char * ref_dir = transcribe::env::str("TRANSCRIBE_MEL_FROM_REF"); ref_dir != nullptr && ref_dir[0]) {
        if (opt.long_form) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: TRANSCRIBE_MEL_FROM_REF supports single-piece runs only", kTag);
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        const std::string path = std::string(ref_dir) + "/enc.mel.in.f32";
        std::ifstream     f(path, std::ios::binary);
        const size_t      n_bytes = s->mel_buf.size() * sizeof(float);
        if (!f || !f.read(reinterpret_cast<char *>(s->mel_buf.data()), static_cast<std::streamsize>(n_bytes)) ||
            f.peek() != std::char_traits<char>::eof()) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: cannot read %zu bytes of reference mel from '%s'", kTag, n_bytes,
                    path.c_str());
            return TRANSCRIBE_ERR_FILE_NOT_FOUND;
        }
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: TRANSCRIBE_MEL_FROM_REF: using the reference mel from '%s'", kTag,
                path.c_str());
    }
#endif
    const bool dump_mel =
        (opt.long_form && opt.dump != DumpLevel::None) || (!opt.long_form && opt.dump >= DumpLevel::Light);
    if (dump_mel) {
        const long long shape[2] = { hp.n_mels, T_mel };
        transcribe::debug::dump_host_f32("enc.mel.in", s->mel_buf.data(), static_cast<long long>(s->mel_buf.size()),
                                         shape, 2, kTag);
    }

    if (!opt.group) {
        if (const auto st = new_compute_ctx(s, 2 * encoder_graph_capacity(hp), encoder_graph_capacity(hp));
            st != TRANSCRIBE_OK) {
            return st;
        }
    }
    EncoderConfig cfg;
    if (m->pages) {
        cfg.first_paged = m->pages->resident;
    }
    cfg.group        = opt.group != nullptr;
    cfg.meeting      = opt.meeting ? opt.meeting->adapter : nullptr;
    cfg.n_mel_frames = T_mel;
    cfg.n_mel_valid  = out.n_mel_valid;
    if (opt.heads) {
        if (const auto st = ensure_timestamp_heads(*m); st != TRANSCRIBE_OK) {
            return st;
        }
    }
    if (opt.draft) {
        cfg.draft = m->draft_ctx;
    }
    cfg.heads      = opt.heads;
    cfg.dump_level = opt.dump;
    cfg.long_form  = opt.long_form;
    {
        using transcribe::BackendKind;
        const BackendKind k = m->plan.primary_kind;
        cfg.metal           = (k == BackendKind::Metal);
        cfg.vulkan          = (k == BackendKind::Vulkan);
        cfg.gpu = cfg.metal || k == BackendKind::Vulkan || k == BackendKind::Cuda || k == BackendKind::Rocm ||
                  k == BackendKind::Sycl || k == BackendKind::OtherGpu;
    }
    cfg.dw_direct = cfg.gpu || m->quantized_weights;
    {
        // On by default on GPUs; TRANSCRIBE_COHERE_V2_ENC_ROPE_EXT=0 keeps the
        // table form.
        const char * re = std::getenv("TRANSCRIBE_COHERE_V2_ENC_ROPE_EXT");
        cfg.rope_ext    = cfg.gpu && !cfg.metal && !(re != nullptr && re[0] == '0');  // Metal: unmeasured
        const char * fa = std::getenv("TRANSCRIBE_COHERE_V2_ENC_FA");
        cfg.flash_attn  = cfg.gpu && fa != nullptr && fa[0] == '1';
    }
    EncoderGraph eg = build_encoder_graph(s->compute_ctx, m->weights, hp, cfg);
    out.T_full      = eg.T_full;
    out.T_valid     = eg.T_valid;
    if (eg.T_valid < 1) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: audio too short for the encoder", kTag);
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (hp.enc_max_pos > 0 && eg.T_full > hp.enc_max_pos) {
        // Soft limit: RoPE extends past the trained span, quality may drop.
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN,
                "%s: %d encoder frames exceed the trained %d (max_position_embeddings); proceeding (RoPE, soft window)",
                kTag, eg.T_full, hp.enc_max_pos);
    }
    if (const auto st = ensure_sched(s, m); st != TRANSCRIBE_OK) {
        return st;
    }
    if (opt.group) {
        opt.group->graph = std::move(eg);
        opt.group->mel.swap(s->mel_buf);
        return TRANSCRIBE_OK;
    }
    std::vector<float>     cos_tab, sin_tab;
    const bool             dump_rope = !opt.long_form && opt.dump >= DumpLevel::Full;
    const int64_t          t_enc0    = ggml_time_us();
    std::optional<PageRun> paging;
    if (m->pages) {
        paging.emplace(*m->pages, s->sched, eg.page_inputs);
    }
    if (const auto st = alloc_and_compute(
            s, eg.graph,
            [&]() {
                ggml_backend_tensor_set(eg.mel_in, s->mel_buf.data(), 0, s->mel_buf.size() * sizeof(float));
                if (opt.ahead) {
                    opt.ahead->start(m);
                }
                fill_encoder_inputs(eg, hp, dump_rope ? &cos_tab : nullptr, dump_rope ? &sin_tab : nullptr);
                if (opt.meeting) {
                    std::vector<float> pooled(static_cast<size_t>(eg.T_full), 0.0f);
                    for (size_t t = 0; t < pooled.size(); ++t) {
                        for (size_t j = 0; j < 8; ++j) {
                            const size_t padded = t * 8 + j;
                            if (padded >= 4 && padded - 4 < opt.meeting->n_activity) {
                                const auto v = opt.meeting->activity[padded - 4];
                                pooled[t] += ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)) / 8.0f;
                            }
                        }
                    }
                    ggml_backend_tensor_set(eg.activity, pooled.data(), 0, pooled.size() * sizeof(float));
                }
            },
            "encoder", &pending);
        st != TRANSCRIBE_OK) {
        return st;
    }
    // Exclude the portion already counted in mel_us when the two stages overlap.
    out.enc_us = ggml_time_us() - t_enc0 - std::clamp<int64_t>(mel_end - t_enc0, 0, out.mel_us);
    if (paging) {
        if (paging->status != TRANSCRIBE_OK) {
            return paging->status;
        }
        if (paging->next != m->pages->offsets.size()) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: missing encoder paging boundary", kTag);
            return TRANSCRIBE_ERR_BACKEND;
        }
        log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: paged %zu blocks, waited %lld us of %lld us", kTag, paging->next,
                (long long) paging->wait_us, (long long) out.enc_us);
        paging.reset();
    }

    const int D = hp.dec_d_model;
    read_outputs(eg, hp, opt.heads, out);
    if (dump_rope) {
        const long long shape[2] = { out.T_full, hp.enc_head_dim };
        transcribe::debug::dump_host_f32("enc.rope.cos", cos_tab.data(), static_cast<long long>(cos_tab.size()), shape,
                                         2, kTag);
        transcribe::debug::dump_host_f32("enc.rope.sin", sin_tab.data(), static_cast<long long>(sin_tab.size()), shape,
                                         2, kTag);
    }
    dump_list(eg.dumps);
    if (opt.parity_suffix != nullptr && transcribe::debug::enabled()) {
        const std::string sfx       = opt.parity_suffix;
        const long long   eshape[2] = { out.T_valid, D };
        transcribe::debug::dump_host_f32(("dec.enc_out" + sfx).c_str(), out.enc_dec.data(),
                                         static_cast<long long>(out.enc_dec.size()), eshape, 2, kTag);
        if (!sfx.empty() && opt.heads) {
            const long long wshape[2] = { out.n_mel_valid, 2 };
            transcribe::debug::dump_host_f32(("wbh.logits" + sfx).c_str(), out.wbh.data(),
                                             static_cast<long long>(out.wbh.size()), wshape, 2, kTag);
        }
    }
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Decoder: greedy generation over one or more streams
// ---------------------------------------------------------------------------

struct StreamOut {
    std::vector<float>   logprobs;
    std::vector<int32_t> generated;  // without eos
    bool                 eos       = false;
    bool                 truncated = false;
};

// Pinned memory lets the GPU queue all IDs and log probabilities for an
// unrolled graph before synchronizing. Other backends use ordinary reads.
struct StepReadback {
    ggml_backend_t                                                                backend;
    std::unique_ptr<ggml_backend_buffer, decltype(&transcribe::safe_buffer_free)> buffer{
        nullptr, transcribe::safe_buffer_free
    };
    std::vector<int32_t> host_ids;
    std::vector<float>   host_logprobs;
    int32_t *            ids      = nullptr;
    float *              logprobs = nullptr;

    StepReadback(ggml_backend_t primary, int batch, int unroll, bool probs, bool gpu) : backend(primary) {
        const size_t count = static_cast<size_t>(batch) * unroll;
        if (probs && gpu) {
            if (auto * type = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(primary))) {
                buffer.reset(ggml_backend_buft_alloc_buffer(type, count * (sizeof(int32_t) + sizeof(float))));
            }
        }
        if (buffer) {
            ids      = static_cast<int32_t *>(ggml_backend_buffer_get_base(buffer.get()));
            logprobs = reinterpret_cast<float *>(ids + count);
        } else {
            host_ids.resize(count);
            ids = host_ids.data();
            if (probs) {
                host_logprobs.resize(count);
                logprobs = host_logprobs.data();
            }
        }
    }

    void fetch(ggml_backend_sched_t sched, const DecodeGraph & dg, int batch) {
        bool queued = false;
        auto get    = [&](ggml_tensor * tensor, void * dst, size_t bytes) {
            if (buffer && ggml_backend_sched_get_tensor_backend(sched, tensor) == backend) {
                ggml_backend_tensor_get_async(backend, tensor, dst, 0, bytes);
                queued = true;
            } else {
                ggml_backend_tensor_get(tensor, dst, 0, bytes);
            }
        };
        for (size_t j = 0; j < dg.step_argmax.size(); ++j) {
            get(dg.step_argmax[j], ids + j * batch, batch * sizeof(int32_t));
            if (logprobs) {
                get(dg.step_logprobs[j], logprobs + j * batch, batch * sizeof(float));
            }
        }
        if (queued) {
            ggml_backend_synchronize(backend);
        }
    }
};

struct DecodeRequest {
    const transcribe_cohere_v2_meeting_adapter * meeting     = nullptr;
    bool                                         token_probs = true;
    const std::vector<int32_t> *                 prompt      = nullptr;
    int                                          cap         = 0;
    ggml_type                                    kv_type     = GGML_TYPE_F32;
    DumpLevel                                    dump        = DumpLevel::None;  // single stream only
    bool                                         long_form   = false;
};

// On by default on Vulkan; TRANSCRIBE_COHERE_V2_DEC_FA=0 or TRANSCRIBE_NO_FLASH
// keeps the explicit softmax form, as do devices without the flash kernel.
bool decoder_flash(const CohereV2Model * m, ggml_type kv_type) {
    if (m->plan.primary_kind != transcribe::BackendKind::Vulkan) {
        return false;
    }
    const char * flag    = std::getenv("TRANSCRIBE_COHERE_V2_DEC_FA");
    bool         encoder = false;
    bool         decoder = !(flag != nullptr && flag[0] == '0');
    transcribe::flash::apply_env_overrides(encoder, decoder);
    if (!decoder) {
        return false;
    }
    ggml_init_params ip{};
    ip.mem_size        = 8 * ggml_tensor_overhead();
    ip.no_alloc        = true;
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return false;
    }
    const int64_t hd   = m->hparams.dec_head_dim;
    ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hd, 1, m->hparams.dec_n_heads);
    ggml_tensor * k    = ggml_new_tensor_3d(ctx, kv_type, hd, 32, m->hparams.dec_n_kv_heads);
    ggml_tensor * v    = ggml_new_tensor_3d(ctx, kv_type, hd, 32, m->hparams.dec_n_kv_heads);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 32, 1);
    const bool    ok   = ggml_backend_supports_op(m->plan.primary, ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f, 0, 0));
    ggml_free(ctx);
    return ok;
}

KvCache * ensure_cache(CohereV2Session * s, CohereV2Model * m, size_t idx, int n_ctx, int T, ggml_type type) {
    if (s->caches.size() <= idx) {
        s->caches.resize(idx + 1);
    }
    auto & c = s->caches[idx];
    if (!c) {
        c = std::make_unique<KvCache>();
    }
    const bool flash = decoder_flash(m, type);
    if (c->buffer == nullptr || c->flash != flash || c->n_ctx != n_ctx || c->T != T || c->type != type) {
        if (!c->init(m->plan.primary, m->hparams, n_ctx, T, type, flash)) {
            return nullptr;
        }
    }
    return c.get();
}

// Runs the prompt prefill and greedy steps for every stream (encs[i] ->
// cache i). Stops a stream at eos or when its sequence reaches req.cap
// (truncated). Polls cancellation between steps; on abort returns
// TRANSCRIBE_ERR_ABORTED with the tokens generated so far in `outs`.
//
// No repetition stop (transcribe::stop_on_repetition): the reference
// generate() has none, and parity comes first; a looping transcript runs to
// the cap and is reported as truncated.
transcribe_status decode_streams(CohereV2Session *                    s,
                                 CohereV2Model *                      m,
                                 const std::vector<const Encoded *> & encs,
                                 const DecodeRequest &                req,
                                 std::vector<StreamOut> &             outs) {
    const HParams &              hp     = m->hparams;
    const std::vector<int32_t> & prompt = *req.prompt;
    const int                    B      = static_cast<int>(encs.size());
    const int                    P      = static_cast<int>(prompt.size());
    const int                    eos    = hp.eos_id;
    const bool                   single = (B == 1);
    outs.assign(B, StreamOut{});

    if (const auto st = ensure_sched(s, m, encs.size()); st != TRANSCRIBE_OK) {
        return st;
    }
    std::vector<DecStream> streams(B);
    for (int b = 0; b < B; ++b) {
        KvCache * c = ensure_cache(s, m, static_cast<size_t>(b), req.cap, encs[b]->T_valid, req.kv_type);
        if (c == nullptr) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: KV cache allocation failed (out of memory)", kTag);
            return TRANSCRIBE_ERR_OOM;
        }
        streams[b].cache  = c;
        streams[b].n_past = 0;
        // Cross K/V from the enc_dec projection of the valid frames.
        if (const auto st = new_compute_ctx(s, 4096, 1024); st != TRANSCRIBE_OK) {
            return st;
        }
        CrossKvGraph cg = build_cross_kv_graph(s->compute_ctx, m->weights, hp, *c, req.meeting);
        if (const auto st = alloc_and_compute(
                s, cg.graph,
                [&]() {
                    ggml_backend_tensor_set(cg.enc_in, encs[b]->enc_dec.data(), 0,
                                            encs[b]->enc_dec.size() * sizeof(float));
                },
                "cross-kv");
            st != TRANSCRIBE_OK) {
            return st;
        }
    }

    // Batched rows must take the kernel a single stream's rows take (see
    // DecodeOptions::force_vec_dot): only where llamafile would pick sgemm
    // for the batch but not for one stream.
    const bool sgemm_split = primary_is_cpu(m) && kSgemmMinRows > 1 && cpu_has_llamafile();
    auto       force_for   = [&](int n_tok, int n_streams) {
        return sgemm_split && n_tok < kSgemmMinRows && n_streams > 1;
    };

    const auto &     draft  = encs.front()->draft;
    constexpr int    window = 24;
    constexpr float  guard  = 0.05f;
    const bool       verify = single && !draft.empty() && P + window < req.cap;
    std::vector<int> active;
    if (verify) {
        auto &    stream = streams.front();
        auto &    output = outs.front();
        int       cursor = 0, misses = 0, passes = 0;
        const int length      = static_cast<int>(draft.size());
        auto      punctuation = [&](int id) {
            const auto & word = m->text.token(id);
            return !word.empty() && word.find_first_not_of(" .,!?;:-\"'()[]") == std::string::npos;
        };
        auto advance = [&](int accepted, int proposed, int last) {
            cursor += accepted;
            misses           = accepted == proposed || accepted ? 0 : misses + 1;
            const auto & ids = output.generated;
            if (accepted < proposed && ids.size() >= 2) {
                int best = -1;
                for (int j = std::max(0, cursor - (misses >= 2 ? 16 : 6));
                     j < std::min(length - 1, cursor + (misses >= 2 ? 32 : 16)); ++j) {
                    if (draft[j] == ids[ids.size() - 2] && draft[j + 1] == last &&
                        (best < 0 || std::abs(j + 2 - cursor) < std::abs(best - cursor))) {
                        best = j + 2;
                    }
                }
                if (best >= 0) {
                    cursor = best;
                    misses = 0;
                    return;
                }
            }
            if (cursor >= length) {
                return;
            }
            for (int j = cursor + (accepted < proposed); j < std::min(length, cursor + (misses >= 2 ? 13 : 7)); ++j) {
                if (draft[j] == last) {
                    cursor = j + 1;
                    return;
                }
            }
            if (misses) {
                for (int j = cursor - 1; j >= std::max(0, cursor - 4); --j) {
                    if (draft[j] == last) {
                        cursor = j + 1;
                        return;
                    }
                }
            }
            if (!punctuation(last) || (accepted < proposed && punctuation(draft[cursor]))) {
                ++cursor;
            }
        };
        DecodeGraph        graph;
        const float        safe_logprob = -std::log1p(std::exp(-guard)) + 1e-5f;
        std::vector<float> logits;
        while (cursor < length && misses < 2 && !output.eos && !output.truncated) {
            if (s->poll_abort()) {
                return TRANSCRIBE_ERR_ABORTED;
            }
            const bool first  = passes == 0;
            const int  prefix = first ? P : 1;
            const int  rows   = prefix + window;
            if (stream.n_past + rows >= req.cap) {
                break;
            }
            const int            k     = std::min(window, length - cursor);
            std::vector<int32_t> input = first ? prompt : std::vector<int32_t>{ output.generated.back() };
            input.insert(input.end(), draft.begin() + cursor, draft.begin() + cursor + k);
            input.resize(rows, eos);
            if (passes < 2 || !graph.graph) {
                if (auto st = new_compute_ctx(s, 65536, 16384); st != TRANSCRIBE_OK) {
                    return st;
                }
                DecodeOptions opt;
                opt.meeting     = req.meeting;
                opt.n_tok       = rows;
                opt.verify      = true;
                opt.token_probs = req.token_probs;
                opt.static_kv   = first ? 0 : req.cap;
                graph           = build_decode_graph(s->compute_ctx, m->weights, hp, streams, opt);
                ggml_backend_sched_reset(s->sched);
                if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(s->sched, graph.graph, kTag)) {
                    return TRANSCRIBE_ERR_OOM;
                }
            }
            if (first) {
                fill_decode_inputs(graph, hp, streams, rows, input);
            } else {
                fill_static_step_inputs(graph, hp, streams, input);
            }
            if (ggml_backend_sched_graph_compute(s->sched, graph.graph) != GGML_STATUS_SUCCESS) {
                return TRANSCRIBE_ERR_BACKEND;
            }
            std::vector<int32_t> ids(rows);
            std::vector<float>   probs(rows);
            ggml_backend_tensor_get(graph.argmax, ids.data(), 0, rows * sizeof(int32_t));
            if (req.token_probs) {
                ggml_backend_tensor_get(graph.step_logprobs[0], probs.data(), 0, rows * sizeof(float));
            }
            const int vocab = graph.logits->ne[0];
            ++passes;
            stream.n_past += prefix - 1;
            for (int a = 0; a <= k; ++a) {
                const int row      = prefix - 1 + a;
                int       id       = ids[row];
                bool      replayed = false;
                // If the runner-up were within the guard, p(max) could be at most sigmoid(guard).
                if (!req.token_probs || probs[row] <= safe_logprob) {
                    logits.resize(vocab);
                    ggml_backend_tensor_get(graph.logits, logits.data(), size_t(row) * vocab * sizeof(float),
                                            logits.size() * sizeof(float));
                    float runner = -INFINITY;
                    for (int j = 0; j < vocab; ++j) {
                        if (j != id) {
                            runner = std::max(runner, logits[j]);
                        }
                    }
                    const float gap = logits[id] - runner;
                    if (gap <= guard) {
                        replayed = true;
                        graph    = {};
                        if (auto st = new_compute_ctx(s, 65536, 16384); st != TRANSCRIBE_OK) {
                            return st;
                        }
                        DecodeOptions one;
                        one.n_tok       = 1;
                        one.token_probs = req.token_probs;
                        one.static_kv   = req.cap;
                        int span        = 64;
                        while (span <= stream.n_past) {
                            span *= 2;
                        }
                        one.static_window = std::min(span, req.cap);
                        auto retry        = build_decode_graph(s->compute_ctx, m->weights, hp, streams, one);
                        const std::vector<int32_t> pending{ input[row] };
                        if (auto st = alloc_and_compute(
                                s, retry.graph, [&]() { fill_static_step_inputs(retry, hp, streams, pending); },
                                "draft retry");
                            st != TRANSCRIBE_OK) {
                            return st;
                        }
                        ggml_backend_tensor_get(retry.argmax, &id, 0, sizeof(id));
                        if (req.token_probs) {
                            ggml_backend_tensor_get(retry.step_logprobs.front(), &probs[row], 0, sizeof(float));
                        }
                    }
                }
                ++stream.n_past;
                if (id == eos) {
                    output.eos = true;
                    break;
                }
                output.generated.push_back(id);
                if (req.token_probs) {
                    output.logprobs.push_back(probs[row]);
                }
                if (replayed || a == k || id != draft[cursor + a]) {
                    const bool matched = a < k && id == draft[cursor + a];
                    advance(a, matched ? a : k, id);
                    break;
                }
            }
        }
        if (!output.eos && !output.generated.empty()) {
            active.push_back(0);
        }
        if (output.generated.empty() && !output.eos) {
            stream.n_past = 0;
        }
    }
    if (!verify || (active.empty() && !outs.front().eos)) {
        // ---- prefill (step 0) ----
        std::vector<int32_t> next(B, 0);
        std::vector<float>   logprobs(req.token_probs ? B : 0);
        {
            DecodeOptions opt;
            opt.meeting       = req.meeting;
            opt.n_tok         = P;
            opt.token_probs   = req.token_probs;
            opt.force_vec_dot = force_for(P, B);
            opt.dumps_decoder = single && !req.long_form && req.dump >= DumpLevel::Decoder;
            opt.dumps_full    = single && !req.long_form && req.dump >= DumpLevel::Full;
            if (const auto st = new_compute_ctx(s, 65536, 16384); st != TRANSCRIBE_OK) {
                return st;
            }
            DecodeGraph          dg = build_decode_graph(s->compute_ctx, m->weights, hp, streams, opt);
            std::vector<int32_t> toks;
            toks.reserve(static_cast<size_t>(P) * B);
            for (int b = 0; b < B; ++b) {
                toks.insert(toks.end(), prompt.begin(), prompt.end());
            }
            if (const auto st = alloc_and_compute(
                    s, dg.graph, [&]() { fill_decode_inputs(dg, hp, streams, P, toks); }, "prefill");
                st != TRANSCRIBE_OK) {
                return st;
            }
            dump_list(dg.dumps);
            if (single && req.long_form && req.dump != DumpLevel::None) {
                transcribe::debug::dump_tensor("dec.logits_raw", dg.logits, kTag);
            }
            std::vector<int32_t> am(static_cast<size_t>(P) * B);
            if (req.token_probs) {
                ggml_backend_tensor_get(dg.step_logprobs.front(), logprobs.data(), 0, B * sizeof(float));
            }
            ggml_backend_tensor_get(dg.argmax, am.data(), 0, am.size() * sizeof(int32_t));
            for (int b = 0; b < B; ++b) {
                next[b]           = am[static_cast<size_t>(b) * P + (P - 1)];
                streams[b].n_past = P;
            }
        }

        // ---- greedy steps ----
        for (int b = 0; b < B; ++b) {
            if (next[b] == eos) {
                outs[b].eos = true;
            } else {
                outs[b].generated.push_back(next[b]);
                if (req.token_probs) {
                    outs[b].logprobs.push_back(logprobs[b]);
                }
                if (P + 1 >= req.cap) {
                    outs[b].truncated = true;  // the sequence is full without eos
                } else {
                    active.push_back(b);
                }
            }
        }
    }
    bool             reserved     = false;
    int              step         = 0;
    // GPU: one position-independent step graph per set of active streams
    // (DecodeOptions::static_kv), built and allocated once and refilled each
    // step; rebuilt only when a stream finishes. CPU: the exact-length graph
    // of every step (the reference-dtype parity path).
    const bool       static_steps = !primary_is_cpu(m);
    // Metal, one stream: chain several greedy steps per graph compute (see
    // DecodeOptions::unroll), which amortizes the fixed per-compute cost.
    // Off for batches (a stopping stream discards the rest of the block for
    // all of them) and when the step-8 logits are dumped.
    const int        unroll       = single && req.dump < DumpLevel::Full ? decode_unroll(m) : 1;
    StepReadback     readback(m->plan.primary, B, unroll, req.token_probs, static_steps);
    DecodeGraph      sg;
    std::vector<int> sg_active;
    std::vector<int> sg_windows;
    while (!active.empty()) {
        ++step;
        if (s->poll_abort()) {
            return TRANSCRIBE_ERR_ABORTED;
        }
        std::vector<DecStream> act;
        std::vector<int32_t>   toks;
        for (int b : active) {
            act.push_back(streams[b]);
            toks.push_back(outs[b].generated.back());
        }
        const int     nb = static_cast<int>(act.size());
        DecodeOptions opt;
        opt.meeting       = req.meeting;
        opt.n_tok         = 1;
        opt.token_probs   = req.token_probs;
        opt.force_vec_dot = force_for(1, nb);
        DecodeGraph dg;
        if (static_steps) {
            // Self-attention spans a power-of-two window (>= every active
            // stream's n_past + 1, at least 64 rows, at most the cache) instead
            // of the whole cache; the step graph is rebuilt when it grows.
            // Unrolled steps each get the window their own step would, and
            // need cache rows up to n_past + n_steps - 1.
            int max_past = 0;
            for (const auto & a : act) {
                max_past = std::max(max_past, a.n_past);
            }
            const int        n_steps = max_past + unroll <= req.cap ? unroll : 1;
            std::vector<int> windows(static_cast<size_t>(n_steps));
            for (int j = 0; j < n_steps; ++j) {
                int win = 64;
                while (win < max_past + j + 1) {
                    win *= 2;
                }
                windows[static_cast<size_t>(j)] = std::min(win, req.cap);
            }
            if (sg.graph == nullptr || sg_active != active || windows != sg_windows) {
                opt.static_kv     = req.cap;
                opt.static_window = windows[0];
                opt.unroll        = n_steps;
                opt.step_windows  = windows;
                sg_windows        = windows;
                if (const auto st = new_compute_ctx(s, 65536, 16384); st != TRANSCRIBE_OK) {
                    return st;
                }
                sg        = build_decode_graph(s->compute_ctx, m->weights, hp, act, opt);
                sg_active = active;
                ggml_backend_sched_reset(s->sched);
                if (!TRANSCRIBE_ALLOC_SCHED_GRAPH(s->sched, sg.graph, kTag)) {
                    log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: decode step graph allocation failed (out of memory)",
                            kTag);
                    return TRANSCRIBE_ERR_OOM;
                }
            }
            dg                          = sg;
            static const bool step_prof = std::getenv("TRANSCRIBE_EXP_STEP_PROF") != nullptr;
            const auto        tp0       = std::chrono::steady_clock::now();
            fill_static_step_inputs(dg, hp, act, toks);
            const auto tp1 = std::chrono::steady_clock::now();
            if (const ggml_status gs = ggml_backend_sched_graph_compute(s->sched, dg.graph);
                gs != GGML_STATUS_SUCCESS) {
                log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: decode step compute failed (%d)", kTag, static_cast<int>(gs));
                return TRANSCRIBE_ERR_BACKEND;
            }
            if (step_prof) {
                const auto           tp2 = std::chrono::steady_clock::now();
                std::vector<int32_t> probe(static_cast<size_t>(nb));
                ggml_backend_tensor_get(dg.step_argmax.back(), probe.data(), 0, probe.size() * sizeof(int32_t));
                const auto tp3 = std::chrono::steady_clock::now();
                auto       us  = [](auto a, auto b) {
                    return std::chrono::duration<double, std::micro>(b - a).count();
                };
                std::fprintf(stderr, "step-prof: fill %.0f compute %.0f get %.0f us splits %d nodes %d steps %zu\n",
                             us(tp0, tp1), us(tp1, tp2), us(tp2, tp3), ggml_backend_sched_get_n_splits(s->sched),
                             ggml_graph_n_nodes(dg.graph), dg.step_argmax.size());
            }
        } else {
            if (!reserved) {
                // Reserve the scheduler for the longest step of this decode so
                // the per-step allocations never regrow the compute buffer.
                std::vector<DecStream> worst = act;
                for (auto & ws : worst) {
                    ws.n_past = req.cap - 2;
                }
                if (new_compute_ctx(s, 65536, 16384) == TRANSCRIBE_OK) {
                    DecodeGraph wg = build_decode_graph(s->compute_ctx, m->weights, hp, worst, opt);
                    ggml_backend_sched_reset(s->sched);
                    ggml_backend_sched_reserve(s->sched, wg.graph);
                }
                reserved = true;
            }
            if (const auto st = new_compute_ctx(s, 65536, 16384); st != TRANSCRIBE_OK) {
                return st;
            }
            dg = build_decode_graph(s->compute_ctx, m->weights, hp, act, opt);
            if (const auto st = alloc_and_compute(
                    s, dg.graph, [&]() { fill_decode_inputs(dg, hp, act, 1, toks); }, "decode step");
                st != TRANSCRIBE_OK) {
                return st;
            }
        }
        if (single && step == 8 && !req.long_form && req.dump >= DumpLevel::Full) {
            // dec.logits_raw.gen8: decode step 8 (step 0 = prefill; step k
            // feeds generated token k-1 at position P + k - 1).
            std::vector<float> lg(static_cast<size_t>(hp.vocab_size));
            ggml_backend_tensor_get(dg.logits, lg.data(), 0, lg.size() * sizeof(float));
            const long long shape[2] = { 1, hp.vocab_size };
            transcribe::debug::dump_host_f32("dec.logits_raw.gen8", lg.data(), static_cast<long long>(lg.size()), shape,
                                             2, kTag);
        }
        // Consume the steps in order, exactly as separate single steps would.
        // Once a stream stops, the later unrolled steps ran with a stream set
        // the serial loop would not have used: drop them and recompute.
        readback.fetch(s->sched, dg, nb);
        for (size_t j = 0; j < dg.step_argmax.size(); ++j) {
            if (j > 0) {
                ++step;
            }
            const auto *     am = readback.ids + j * nb;
            std::vector<int> still;
            for (int i = 0; i < nb; ++i) {
                const int b = active[i];
                streams[b].n_past += 1;
                const int cur_len = streams[b].n_past + 1;  // sequence length incl. this token
                if (am[i] == eos) {
                    outs[b].eos = true;
                    continue;
                }
                outs[b].generated.push_back(am[i]);
                if (req.token_probs) {
                    outs[b].logprobs.push_back(readback.logprobs[j * nb + i]);
                }
                if (cur_len >= req.cap) {
                    outs[b].truncated = true;
                    continue;
                }
                still.push_back(b);
            }
            const bool stopped = still.size() != active.size();
            active.swap(still);
            if (stopped) {
                break;
            }
        }
    }

    // ---- teacher-forced logits (debug, full level, single stream) ----
    if (single && !req.long_form && req.dump >= DumpLevel::Full) {
        // One prefill pass over sequence[:-1], sequence = prompt + generated
        // (+ eos when generation ended on it).
        std::vector<int32_t> seq = prompt;
        seq.insert(seq.end(), outs[0].generated.begin(), outs[0].generated.end());
        if (!outs[0].eos) {
            seq.pop_back();
        }
        if (!seq.empty() && static_cast<int>(seq.size()) <= req.cap) {
            std::vector<DecStream> one{
                DecStream{ streams[0].cache, 0 }
            };
            DecodeOptions opt;
            opt.meeting = req.meeting;
            opt.n_tok   = static_cast<int>(seq.size());
            if (new_compute_ctx(s, 65536, 16384) == TRANSCRIBE_OK) {
                DecodeGraph dg = build_decode_graph(s->compute_ctx, m->weights, hp, one, opt);
                if (alloc_and_compute(
                        s, dg.graph, [&]() { fill_decode_inputs(dg, hp, one, opt.n_tok, seq); }, "teacher-forced") ==
                    TRANSCRIBE_OK) {
                    transcribe::debug::dump_tensor("dec.forced.logits_raw", dg.logits, kTag);
                }
            }
        }
    }
    return TRANSCRIBE_OK;
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

// One decoded piece of audio (the whole input, or one long-form chunk).
struct PieceResult {
    std::vector<transcribe_session::TokenEntry> tokens;
    std::string                                 text;   // stripped
    std::vector<AlignedWord>                    words;  // frames relative to the piece
    std::string                                 align_error;
    int                                         n_mel_valid = 0;
    bool                                        truncated   = false;
};

void decode_piece(const TextProcessor & text, const StreamOut & stream, PieceResult & piece) {
    std::vector<std::string> fragments;
    const auto &             ids = stream.generated;
    piece.text                   = text.decode(ids.data(), ids.size(), stream.logprobs.empty() ? nullptr : &fragments);
    for (size_t i = 0; i < stream.logprobs.size(); ++i) {
        if (text.is_special(ids[i])) {
            continue;
        }
        transcribe_session::TokenEntry token{};
        token.id   = ids[i];
        token.p    = std::exp(stream.logprobs[i]);
        token.text = std::move(fragments[piece.tokens.size()]);
        piece.tokens.push_back(std::move(token));
    }
}

void align_piece(CohereV2Model * m, const RunConfig & rc, const Encoded & e, bool dump, PieceResult & pr) {
    const HParams &      hp = m->hparams;
    std::vector<CtcWord> words;
    bool                 label_error = false;
    m->text.map_to_ctc_labels(pr.text, rc.language, words, label_error);
    AlignParams ap;
    ap.subsampling_factor  = hp.ts_sub_factor;
    ap.window_frames       = hp.ts_window_frames;
    ap.penalty             = hp.ts_penalty;
    ap.min_duration_frames = hp.ts_min_duration;
    AlignOutput ao         = align_row(words, label_error, e.ctc.data(), e.T_full, hp.ctc_n_classes, hp.ctc_blank_id,
                                       e.wbh.data(), e.n_mel_valid, ap);
    pr.words               = std::move(ao.words);
    pr.align_error         = ao.error;
    if (dump && !ao.frame_labels.empty()) {
        std::vector<float> lab(ao.frame_labels.begin(), ao.frame_labels.end());
        const long long    n = static_cast<long long>(lab.size());
        transcribe::debug::dump_host_f32("ctc.align.labels", lab.data(), n, &n, 1, kTag);
        transcribe::debug::dump_host_f32("ctc.align.scores", ao.frame_scores.data(), n, &n, 1, kTag);
    }
}

// Groups a segment's tokens into words the way map_to_ctc_labels does (a new
// word at each leading U+2581, or one per token for zh / ja) and links both
// directions. The aligner re-tokenizes the text, so the counts can differ;
// the tokens then stay unlinked.
template <typename Result>
void link_token_words(const TextProcessor &                    text,
                      bool                                     spaced,
                      const transcribe_session::SegmentEntry & seg,
                      Result &                                 out) {
    std::vector<int> starts;
    const int        end = seg.first_token + seg.n_tokens;
    for (int i = seg.first_token; i < end; ++i) {
        if (starts.empty() || !spaced || text.token(out.tokens[i].id).compare(0, 3, "\xE2\x96\x81") == 0) {
            starts.push_back(i);
        }
    }
    if (static_cast<int>(starts.size()) != seg.n_words) {
        return;
    }
    starts.push_back(end);
    for (int w = 0; w < seg.n_words; ++w) {
        auto & word      = out.words[seg.first_word + w];
        word.first_token = starts[w];
        word.n_tokens    = starts[w + 1] - starts[w];
        for (int i = starts[w]; i < starts[w + 1]; ++i) {
            out.tokens[i].word_index = seg.first_word + w;
            out.tokens[i].t0_ms      = word.t0_ms;
            out.tokens[i].t1_ms      = word.t1_ms;
        }
    }
}

// Joins pieces into the session's result slot (or a ResultSet; same member
// names): P decode(audio_chunk_index) / _reassemble_chunk_texts and
// align_word_timestamps(audio_chunk_index).
template <typename Result>
void assemble_result(CohereV2Model * m, const RunConfig & rc, const std::vector<PieceResult> & pieces, Result & out) {
    const HParams &          hp = m->hparams;
    std::vector<std::string> texts;
    std::string              concat;
    for (const auto & p : pieces) {
        if (!p.text.empty()) {
            texts.push_back(p.text);
            concat += p.text;
        }
    }
    bool no_space = false;
    for (const auto & l : hp.no_space_languages) {
        no_space = no_space || l == rc.language;
    }
    if (rc.language == "auto") {
        no_space = is_chinese_or_japanese_script(concat);
    }
    std::string full;
    for (size_t i = 0; i < texts.size(); ++i) {
        if (i != 0 && !no_space) {
            full.push_back(' ');
        }
        full += texts[i];
    }
    out.full_text   = full;
    out.raw_text    = full;
    out.result_kind = rc.ts_kind;
    out.has_result  = true;
    out.segments.clear();
    out.words.clear();
    out.tokens.clear();
    auto append_tokens = [&](const PieceResult & piece, transcribe_session::SegmentEntry & seg) {
        bool join = seg.n_tokens > 0 && !no_space;
        for (auto token : piece.tokens) {
            token.seg_index = static_cast<int>(out.segments.size());
            if (join) {
                token.text.insert(0, " ");
                join = false;
            }
            out.tokens.push_back(std::move(token));
            ++seg.n_tokens;
        }
    };

    const int64_t ms_per_frame = static_cast<int64_t>(hp.fe_hop_length) * 1000 / hp.fe_sample_rate;
    if (rc.ts_kind == TRANSCRIBE_TIMESTAMPS_NONE) {
        if (!full.empty()) {
            transcribe_session::SegmentEntry seg{};
            seg.text = full;
            for (const auto & piece : pieces) {
                if (!piece.text.empty()) {
                    append_tokens(piece, seg);
                }
            }
            out.segments.push_back(std::move(seg));
        }
        return;
    }
    int64_t offset_frames = 0;
    for (const auto & p : pieces) {
        const int64_t t0 = offset_frames * ms_per_frame;
        const int64_t t1 = (offset_frames + p.n_mel_valid) * ms_per_frame;
        if (!p.text.empty()) {
            transcribe_session::SegmentEntry seg{};
            seg.text        = p.text;
            seg.first_token = static_cast<int>(out.tokens.size());
            append_tokens(p, seg);
            seg.t0_ms      = t0;
            seg.t1_ms      = t1;
            seg.first_word = static_cast<int>(out.words.size());
            if (rc.ts_kind == TRANSCRIBE_TIMESTAMPS_WORD) {
                for (const auto & w : p.words) {
                    transcribe_session::WordEntry we{};
                    we.text      = w.text;
                    we.t0_ms     = (offset_frames + w.start_frame) * ms_per_frame;
                    we.t1_ms     = (offset_frames + w.end_frame) * ms_per_frame;
                    we.seg_index = static_cast<int>(out.segments.size());
                    out.words.push_back(std::move(we));
                }
            }
            seg.n_words = static_cast<int>(out.words.size()) - seg.first_word;
            link_token_words(m->text, !no_space || rc.language == "auto", seg, out);
            out.segments.push_back(std::move(seg));
        }
        offset_frames += p.n_mel_valid;
    }
}

void log_alignment_errors(const std::vector<PieceResult> & pieces) {
    for (size_t i = 0; i < pieces.size(); ++i) {
        if (!pieces[i].align_error.empty()) {
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: word alignment of piece %zu failed (%s); its words are missing",
                    kTag, i, pieces[i].align_error.c_str());
        }
    }
}

// ---------------------------------------------------------------------------
// Single utterance
// ---------------------------------------------------------------------------

transcribe_status encode_group(CohereV2Session *         s,
                               CohereV2Model *           m,
                               const float *             pcm,
                               const ChunkSpan *         spans,
                               std::vector<GroupPiece> & group,
                               EncodeOptions             opt) {
    const size_t capacity = m->pages->graph_capacity(m->hparams);
    if (auto st = new_compute_ctx(s, group.size() * 9000, capacity); st != TRANSCRIBE_OK) {
        return st;
    }
    auto * graph = ggml_new_graph_custom(s->compute_ctx, capacity, false);
    for (size_t i = 0; i < group.size(); i++) {
        auto & piece = group[i];
        opt.group    = &piece;
        if (auto st = encode_piece(s, m, pcm + spans[i].start, spans[i].end - spans[i].start, opt, piece.output);
            st != TRANSCRIBE_OK) {
            return st;
        }
    }
    const auto start      = ggml_time_us();
    // Expand every piece up to the same boundary before entering the
    // next block. Only the last piece triggers the slot swap.
    auto &     boundaries = group.back().graph.page_inputs;
    for (size_t page = 0; page < boundaries.size(); page++) {
        for (auto & piece : group) {
            ggml_build_forward_expand(graph, piece.graph.page_inputs[page]);
        }
    }
    for (auto & piece : group) {
        ggml_build_forward_expand(graph, piece.graph.states.front());
    }
    PageRun run(*m->pages, s->sched, boundaries);
    auto    st = alloc_and_compute(
        s, graph,
        [&] {
            for (auto & piece : group) {
                ggml_backend_tensor_set(piece.graph.mel_in, piece.mel.data(), 0, piece.mel.size() * sizeof(float));
                fill_encoder_inputs(piece.graph, m->hparams);
            }
        },
        "group");
    if (st != TRANSCRIBE_OK) {
        return st;
    }
    if (run.status != TRANSCRIBE_OK) {
        return run.status;
    }
    if (run.next != m->pages->offsets.size()) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s: missing grouped paging boundary", kTag);
        return TRANSCRIBE_ERR_BACKEND;
    }
    for (auto & piece : group) {
        for (auto * t : piece.graph.states) {
            auto & state = piece.states.emplace_back(ggml_nelements(t));
            ggml_backend_tensor_get(t, state.data(), 0, ggml_nbytes(t));
        }
    }
    group.front().output.enc_us = ggml_time_us() - start;
    log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "group %zu pages %zu wait %lld us encode %lld us", group.size(), run.next,
            (long long) run.wait_us, (long long) group.front().output.enc_us);
    return TRANSCRIBE_OK;
}

// Transcribes one recording (chunked when long) into the session's result
// slot. Returns OK, ABORTED (partial result kept), OUTPUT_TRUNCATED (result
// kept), or an error.
transcribe_status transcribe_one(CohereV2Session * s,
                                 CohereV2Model *   m,
                                 const float *     pcm,
                                 size_t            n_samples,
                                 const RunConfig & rc,
                                 bool              allow_dumps) {
    const HParams & hp = m->hparams;
    ChunkerParams   cp;
    cp.sample_rate      = hp.fe_sample_rate;
    cp.max_audio_clip_s = hp.chunk_max_audio_clip_s;
    cp.overlap_s        = hp.chunk_overlap_s;
    cp.energy_window    = hp.chunk_energy_window;

    std::vector<ChunkSpan> spans;
    bool                   long_form = false;
    if (fits_single_pass(n_samples, cp)) {
        spans.push_back({ 0, n_samples });
    } else {
        long_form = true;
        spans     = split_audio_chunks_energy(pcm, n_samples, cp);
        std::string desc;
        for (const auto & sp : spans) {
            desc += " [" + std::to_string(sp.start) + ", " + std::to_string(sp.end) + ")";
        }
        log_msg(TRANSCRIBE_LOG_LEVEL_INFO, "%s: long form: %zu samples -> %zu piece(s):%s", kTag, n_samples,
                spans.size(), desc.c_str());
    }
    const DumpLevel dump = allow_dumps ? rc.dump : DumpLevel::None;

    std::vector<PieceResult>                            pieces;
    bool                                                aborted = false;
    transcribe_status                                   err     = TRANSCRIBE_OK;
    int64_t                                             mel_us = 0, enc_us = 0, dec_us = 0;
    // The per-piece projection and timestamp graphs must outlive decoder resets.
    std::unique_ptr<ggml_context, decltype(&ggml_free)> grouped_ctx(nullptr, ggml_free);
    std::vector<GroupPiece>                             group;
    size_t                                              first       = 0;
    // A group shares one pass over the paged weights. Keep short trailing
    // slivers on the original path so partial-result handling stays local.
    const size_t                                        group_limit = m->pages ? m->pages->group_limit : 1;
    const bool   grouped = group_limit > 1 && spans.size() > 1 && dump == DumpLevel::None &&
                           spans.back().end - spans.back().start >= size_t(2 * hp.fe_hop_length);
    MelLookahead ahead{ pcm, spans, 0, {}, {} };
    for (size_t ci = 0; ci < spans.size(); ++ci) {
        if (s->poll_abort()) {
            aborted = true;
            break;
        }
        const ChunkSpan & sp = spans[ci];
        PieceResult       pr;
        pr.n_mel_valid = static_cast<int>((sp.end - sp.start) / static_cast<size_t>(hp.fe_hop_length));
        if (long_form && dump != DumpLevel::None) {
            const std::string pfx = "chunk." + std::to_string(ci) + ".";
            transcribe::debug::push_name_prefix(pfx.c_str());
        }
        Encoded       enc;
        EncodeOptions eo;
#ifndef TRANSCRIBE_ENABLE_VALIDATION_HOOKS
        if (!m->pages && spans.size() > 1 && dump == DumpLevel::None &&
            m->plan.primary_kind == transcribe::BackendKind::Vulkan) {
            ahead.next = ci + 1;
            eo.ahead   = &ahead;
        }
#endif
        eo.meeting           = rc.meeting;
        eo.draft             = rc.draft;
        eo.heads             = rc.want_words() || (m->caps.max_timestamp_kind == TRANSCRIBE_TIMESTAMPS_WORD &&
                                                   dump >= (long_form ? DumpLevel::Decoder : DumpLevel::Light));
        eo.dump              = dump;
        eo.long_form         = long_form;
        eo.parity_suffix     = (!long_form && dump != DumpLevel::None) ? "" : nullptr;
        transcribe_status st = TRANSCRIBE_OK;
        if (grouped) {
            if (ci == first + group.size()) {
                group.clear();
                grouped_ctx.reset();
                first = ci;
                group.resize(std::min(group_limit, spans.size() - ci));
                st = encode_group(s, m, pcm, spans.data() + ci, group, eo);
                grouped_ctx.reset(std::exchange(s->compute_ctx, nullptr));
            }
            if (st == TRANSCRIBE_OK) {
                auto & piece = group[ci - first];
                auto & eg    = piece.graph;
                enc          = std::move(piece.output);
                const auto t = ggml_time_us();
                st           = alloc_and_compute(
                    s, eg.graph,
                    [&] {
                        for (size_t i = 0; i < eg.tail_inputs.size(); i++) {
                            auto & data = i < piece.states.size() ? piece.states[i] : piece.mel;
                            ggml_backend_tensor_set(eg.tail_inputs[i], data.data(), 0, data.size() * sizeof(float));
                        }
                    },
                    "tail");
                if (st == TRANSCRIBE_OK) {
                    read_outputs(eg, hp, eo.heads, enc);
                }
                enc.enc_us += ggml_time_us() - t;
            }
        } else {
            st = encode_piece(s, m, pcm + sp.start, sp.end - sp.start, eo, enc);
        }
        if (st == TRANSCRIBE_ERR_INVALID_ARG && long_form && pieces.size() > 0) {
            // A trailing sliver shorter than two mel frames: nothing to
            // transcribe (the reference would feed NaN features).
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: skipping %zu-sample long-form piece %zu (too short)", kTag,
                    static_cast<size_t>(sp.end - sp.start), ci);
            pieces.push_back(pr);
            if (long_form && dump != DumpLevel::None) {
                transcribe::debug::pop_name_prefix();
            }
            continue;
        }
        if (st != TRANSCRIBE_OK) {
            if (long_form && dump != DumpLevel::None) {
                transcribe::debug::pop_name_prefix();
            }
            err = st;
            break;
        }
        mel_us += enc.mel_us;
        enc_us += enc.enc_us;

        const int64_t          t_dec0 = ggml_time_us();
        std::vector<StreamOut> outs;
        DecodeRequest          dr;
        dr.meeting     = rc.meeting ? rc.meeting->adapter : nullptr;
        dr.token_probs = rc.token_probs;
        dr.prompt      = &rc.prompt;
        dr.cap         = rc.cap;
        dr.kv_type     = rc.kv_type;
        dr.dump        = dump;
        dr.long_form   = long_form;
        st             = decode_streams(s, m, { &enc }, dr, outs);
        if (!outs.empty()) {
#ifdef TRANSCRIBE_COHERE_WORD_ALTERNATIVES
            if (allow_dumps && !long_form && !rc.meeting && st == TRANSCRIBE_OK && rc.token_probs) {
                s->review_ids = rc.prompt;
                for (auto id : outs[0].generated) {
                    if (!m->text.is_special(id)) {
                        s->review_positions.push_back(static_cast<int>(s->review_ids.size()));
                    }
                    s->review_ids.push_back(id);
                }
                s->review_valid = static_cast<int>(s->review_ids.size()) - 1;
            }
#endif
            decode_piece(m->text, outs[0], pr);
            pr.truncated = outs[0].truncated;
        }
        if (st == TRANSCRIBE_OK && rc.want_words()) {
            align_piece(m, rc, enc, !long_form && dump >= DumpLevel::Light, pr);
        }
        dec_us += ggml_time_us() - t_dec0;
        if (long_form && dump != DumpLevel::None) {
            transcribe::debug::pop_name_prefix();
        }
        pieces.push_back(std::move(pr));
        if (st == TRANSCRIBE_ERR_ABORTED) {
            aborted = true;
            break;
        }
        if (st != TRANSCRIBE_OK) {
            err = st;
            break;
        }
    }
    s->t_mel_us    = mel_us;
    s->t_encode_us = enc_us;
    s->t_decode_us = dec_us;
    if (err != TRANSCRIBE_OK && pieces.empty()) {
        return err;
    }
    for (const auto & p : pieces) {
        if (p.truncated) {
            s->was_truncated = true;
            log_msg(TRANSCRIBE_LOG_LEVEL_WARN,
                    "%s: output truncated at the %d-token sequence cap before end-of-text; transcript may be "
                    "incomplete",
                    kTag, rc.cap);
        }
    }
    log_alignment_errors(pieces);
    assemble_result(m, rc, pieces, *s);
    if (err != TRANSCRIBE_OK) {
        return err;
    }
    if (aborted) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    return s->truncation_status();
}

transcribe_status run(transcribe_session *          session,
                      const float *                 pcm,
                      int                           n_samples,
                      const transcribe_run_params * params) {
    if (session == nullptr || pcm == nullptr || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto * s = static_cast<CohereV2Session *>(session);
    auto * m = static_cast<CohereV2Model *>(s->model);
    if (m == nullptr || m->plan.scheduler_list.empty() || !m->mel.has_value()) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (s->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    std::lock_guard<std::mutex> lock(m->compute_mutex);
#ifdef TRANSCRIBE_COHERE_WORD_ALTERNATIVES
    s->review_positions.clear();
    s->review_ids.clear();
#endif
    transcribe::debug::init();
    RunConfig rc;
    if (const auto st = make_run_config(s, m, params, rc); st != TRANSCRIBE_OK) {
        return st;
    }
    if (params && params->family && params->family->kind == TRANSCRIBE_EXT_KIND_COHERE_V2_MEETING_RUN) {
        if (transcribe_ext_check(params->family, TRANSCRIBE_EXT_KIND_COHERE_V2_MEETING_RUN,
                                 sizeof(transcribe_cohere_v2_meeting_run_ext)) != TRANSCRIBE_OK) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        auto * ext = reinterpret_cast<const transcribe_cohere_v2_meeting_run_ext *>(params->family);
        if (!ext->adapter || ext->adapter->model != m || !ext->activity || m->pages ||
            m->hparams.fe_sample_rate != 16000 || ext->n_activity != static_cast<size_t>(n_samples / 160)) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        for (size_t i = 0; i < ext->n_activity; ++i) {
            if (!std::isfinite(ext->activity[i]) || ext->activity[i] < 0 || ext->activity[i] > 1) {
                return TRANSCRIBE_ERR_INVALID_ARG;
            }
        }
        ChunkerParams cp;
        cp.sample_rate      = m->hparams.fe_sample_rate;
        cp.max_audio_clip_s = m->hparams.chunk_max_audio_clip_s;
        cp.overlap_s        = m->hparams.chunk_overlap_s;
        cp.energy_window    = m->hparams.chunk_energy_window;
        if (!fits_single_pass(static_cast<size_t>(n_samples), cp)) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
        rc.meeting = ext;
        rc.draft   = false;
    }
    s->clear_result();
    return transcribe_one(s, m, pcm, static_cast<size_t>(n_samples), rc, /*allow_dumps=*/true);
}

// ---------------------------------------------------------------------------
// Offline batch: encoder (+ heads) per utterance, serially (the single path's
// code, so bit-identical); decoder batched across the utterances (row ops
// batched, attention per stream with single-path shapes; see decoder.h).
// Recordings longer than the single-pass limit take the long-form path one
// by one.
// ---------------------------------------------------------------------------

transcribe_status run_batch(transcribe_session *          session,
                            const float * const *         pcm,
                            const int *                   n_samples,
                            int                           n,
                            const transcribe_run_params * params) {
    if (session == nullptr || pcm == nullptr || n_samples == nullptr || n <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto * s = static_cast<CohereV2Session *>(session);
    auto * m = static_cast<CohereV2Model *>(s->model);
    if (m == nullptr || m->plan.scheduler_list.empty() || !m->mel.has_value()) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (params && params->family && params->family->kind == TRANSCRIBE_EXT_KIND_COHERE_V2_MEETING_RUN) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lock(m->compute_mutex);
#ifdef TRANSCRIBE_COHERE_WORD_ALTERNATIVES
    s->review_positions.clear();
    s->review_ids.clear();
#endif
    transcribe::debug::init();
    RunConfig rc;
    if (const auto st = make_run_config(s, m, params, rc); st != TRANSCRIBE_OK) {
        return st;
    }
    if (rc.draft) {
        log_msg(TRANSCRIBE_LOG_LEVEL_WARN, "%s: draft unavailable for batch API, using normal decoding", kTag);
        rc.draft = false;
    }
    const HParams & hp = m->hparams;
    ChunkerParams   cp;
    cp.sample_rate      = hp.fe_sample_rate;
    cp.max_audio_clip_s = hp.chunk_max_audio_clip_s;
    cp.overlap_s        = hp.chunk_overlap_s;
    cp.energy_window    = hp.chunk_energy_window;

    std::vector<transcribe_session::ResultSet> results(n);
    std::vector<char>                          done(n, 0);
    std::vector<int>                           short_idx;
    bool                                       any_trunc = false;

    auto finish = [&](int upto_inclusive_count) {
        for (int i = 0; i < upto_inclusive_count; ++i) {
            s->batch_results.push_back(std::move(results[i]));
        }
        if (!s->batch_results.empty()) {
            const auto & r0      = s->batch_results[0];
            s->segments          = r0.segments;
            s->words             = r0.words;
            s->tokens            = r0.tokens;
            s->full_text         = r0.full_text;
            s->raw_text          = r0.raw_text;
            s->result_kind       = r0.result_kind;
            s->has_result        = r0.has_result;
            s->detected_language = r0.detected_language;
        }
        s->was_truncated = any_trunc;
    };

    // Pass 1: classify; long recordings go through the long-form path.
    for (int b = 0; b < n; ++b) {
        if (pcm[b] == nullptr || n_samples[b] <= 0) {
            results[b].status = TRANSCRIBE_ERR_INVALID_ARG;
            done[b]           = 1;
            continue;
        }
        if (!fits_single_pass(static_cast<size_t>(n_samples[b]), cp)) {
            continue;  // long form, below
        }
        short_idx.push_back(b);
    }

    // Pass 2: encoder per short utterance.
    std::vector<Encoded> encs(n);
    std::vector<int>     ok_idx;
    for (int b : short_idx) {
        if (s->poll_abort()) {
            finish(0);
            return TRANSCRIBE_ERR_ABORTED;
        }
        EncodeOptions eo;
        eo.heads             = rc.want_words();
        const std::string sf = ".b" + std::to_string(b);
        eo.parity_suffix     = sf.c_str();
        const auto st        = encode_piece(s, m, pcm[b], static_cast<size_t>(n_samples[b]), eo, encs[b]);
        if (st != TRANSCRIBE_OK) {
            results[b].status = st;
            done[b]           = 1;
            continue;
        }
        ok_idx.push_back(b);
    }

    // Pass 3: one batched decode over the short utterances.
    if (!ok_idx.empty()) {
        std::vector<const Encoded *> ep;
        for (int b : ok_idx) {
            ep.push_back(&encs[b]);
        }
        const int64_t          t_dec0 = ggml_time_us();
        std::vector<StreamOut> outs;
        DecodeRequest          dr;
        dr.token_probs     = rc.token_probs;
        dr.prompt          = &rc.prompt;
        dr.cap             = rc.cap;
        dr.kv_type         = rc.kv_type;
        const auto    st   = decode_streams(s, m, ep, dr, outs);
        const int64_t dt   = ggml_time_us() - t_dec0;
        const int64_t dper = dt / static_cast<int64_t>(ok_idx.size());
        for (size_t i = 0; i < ok_idx.size(); ++i) {
            const int b = ok_idx[i];
            if (i >= outs.size()) {
                break;
            }
            PieceResult pr;
            pr.n_mel_valid = encs[b].n_mel_valid;
            decode_piece(m->text, outs[i], pr);
            pr.truncated = outs[i].truncated;
            if (st == TRANSCRIBE_OK && rc.want_words()) {
                align_piece(m, rc, encs[b], false, pr);
            }
            std::vector<PieceResult> pieces{ std::move(pr) };
            log_alignment_errors(pieces);
            auto & rs = results[b];
            assemble_result(m, rc, pieces, rs);
            rs.t_mel_us    = encs[b].mel_us;
            rs.t_encode_us = encs[b].enc_us;
            rs.t_decode_us = dper;
            if (st == TRANSCRIBE_ERR_ABORTED) {
                rs.status = TRANSCRIBE_ERR_ABORTED;
            } else if (st != TRANSCRIBE_OK) {
                rs.status     = st;
                rs.has_result = false;
            } else if (pieces[0].truncated) {
                rs.status = TRANSCRIBE_ERR_OUTPUT_TRUNCATED;
                any_trunc = true;
                log_msg(TRANSCRIBE_LOG_LEVEL_WARN,
                        "%s: utterance %d truncated at the %d-token sequence cap before end-of-text", kTag, b, rc.cap);
            }
            done[b] = 1;
        }
        if (st == TRANSCRIBE_ERR_ABORTED) {
            // Keep results in order up to the first unfinished utterance.
            int k = 0;
            while (k < n && done[k]) {
                ++k;
            }
            finish(k);
            return TRANSCRIBE_ERR_ABORTED;
        }
        if (st != TRANSCRIBE_OK && st != TRANSCRIBE_ERR_ABORTED) {
            finish(0);
            return st;
        }
    }

    // Pass 4: long recordings, one by one through the long-form path.
    for (int b = 0; b < n; ++b) {
        if (done[b]) {
            continue;
        }
        if (s->poll_abort()) {
            int k = 0;
            while (k < n && done[k]) {
                ++k;
            }
            finish(k);
            return TRANSCRIBE_ERR_ABORTED;
        }
        s->clear_result();
        s->was_truncated         = false;
        s->stopped_on_repetition = false;
        const auto st = transcribe_one(s, m, pcm[b], static_cast<size_t>(n_samples[b]), rc, /*allow_dumps=*/false);
        any_trunc     = any_trunc || st == TRANSCRIBE_ERR_OUTPUT_TRUNCATED;
        if (st == TRANSCRIBE_OK || s->has_result) {
            results[b] = s->capture_result(st);
        } else {
            results[b].status = st;
        }
        done[b] = 1;
        if (st == TRANSCRIBE_ERR_ABORTED) {
            int k = 0;
            while (k < n && done[k]) {
                ++k;
            }
            finish(k);
            return TRANSCRIBE_ERR_ABORTED;
        }
    }
    s->clear_result();
    finish(n);
    return TRANSCRIBE_OK;
}

#ifdef TRANSCRIBE_COHERE_WORD_ALTERNATIVES
struct Review {
    CohereV2Session *  s;
    CohereV2Model *    m;
    std::vector<float> logits;

    ~Review() { s->release_scratch(); }

    bool step(int pos, int id) {
        if (s->poll_abort() || pos < 0 || pos >= s->caches.front()->n_ctx ||
            new_compute_ctx(s, 65536, 16384) != TRANSCRIBE_OK) {
            return false;
        }
        std::vector<DecStream> streams{
            { s->caches.front().get(), pos }
        };
        DecodeOptions opt;
        auto          graph = build_decode_graph(s->compute_ctx, m->weights, m->hparams, streams, opt);
        if (alloc_and_compute(
                s, graph.graph, [&] { fill_decode_inputs(graph, m->hparams, streams, 1, { id }); }, "review") !=
            TRANSCRIBE_OK) {
            return false;
        }
        logits.resize(graph.logits->ne[0]);
        ggml_backend_tensor_get(graph.logits, logits.data(), 0, logits.size() * sizeof(float));
        float  peak = *std::max_element(logits.begin(), logits.end());
        double sum  = 0;
        for (auto v : logits) {
            sum += std::exp(double(v - peak));
        }
        const float norm = peak + std::log(sum);
        for (auto & v : logits) {
            v -= norm;
        }
        return std::isfinite(norm) && !s->poll_abort();
    }

    bool prefix(int pos) {
        if (pos < 1 || s->caches.empty() || !s->caches.front() || ensure_sched(s, m) != TRANSCRIBE_OK) {
            return false;
        }
        int start = std::min(pos - 1, s->review_valid);
        for (int i = start; i < pos; ++i) {
            s->review_valid = i;
            if (!step(i, s->review_ids[i])) {
                return false;
            }
            s->review_valid = i + 1;
        }
        return true;
    }

    std::vector<int> best(int k) const {
        std::vector<int> ids(logits.size());
        std::iota(ids.begin(), ids.end(), 0);
        k = std::min(k, int(ids.size()));
        std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        ids.resize(k);
        return ids;
    }

    bool boundary(int id) const { return m->text.token(id).compare(0, 3, "\xE2\x96\x81") == 0; }

    int score(int word, const char * const * candidates, int count, transcribe_cohere_emit emit, void * context) {
        const auto & w     = s->words[word];
        int          first = w.first_token, n = w.n_tokens;
        if (first < 0 || n < 1 || n > 6 || first + n > int(s->review_positions.size())) {
            return 0;
        }
        int pos = s->review_positions[first];
        if (s->review_positions[first + n - 1] != pos + n - 1 || !boundary(s->review_ids[pos])) {
            return 0;
        }
        const auto chosen   = s->review_ids.begin() + pos;
        const auto original = m->text.decode(&*chosen, n);
        if (original != w.text) {
            return 0;
        }
        auto punctuation = [&](int id) {
            const auto & piece = m->text.token(id);
            return !piece.empty() && piece.find_first_not_of(".,!?;:") == std::string::npos;
        };
        while (n > 1 && punctuation(chosen[n - 1])) {
            --n;
        }
        int split = 0;
        if (!count) {
            for (int i = 1; i < n; ++i) {
                if (s->tokens[first + i].p < s->tokens[first + split].p) {
                    split = i;
                }
            }
            if (s->tokens[first + split].p >= 0.85f) {
                return 0;
            }
        }
        pos += split;
        if (!prefix(pos)) {
            return -1;
        }
        const auto root     = logits;
        const auto branches = count ? std::vector<int>{} : best(10);
        float      baseline = 0;
        for (int i = split; i < n; ++i) {
            if (i > split && !step(pos + i - split - 1, chosen[i - 1])) {
                return -1;
            }
            baseline += logits[chosen[i]];
        }
        int attempts = 0, emitted = 0;
        for (int j = 0; j < (count ? count : int(branches.size())); ++j) {
            if (s->poll_abort()) {
                return -1;
            }
            std::vector<int32_t> ids(chosen, chosen + split);
            if (count) {
                if (!candidates[j] || std::strlen(candidates[j]) > 128) {
                    continue;
                }
                ids = m->text.encode(candidates[j]);
                if (ids.empty() || ids.size() > 6 || m->text.decode(ids.data(), ids.size()) != candidates[j] ||
                    std::any_of(ids.begin(), ids.end(), [&](int id) { return m->text.is_special(id); })) {
                    continue;
                }
                while (ids.size() > 1 && punctuation(ids.back())) {
                    ids.pop_back();
                }
            } else {
                int id = branches[j];
                if (root[id] - baseline < -8.0f) {
                    break;
                }
                if (id == chosen[split] || punctuation(id) || m->text.is_special(id) || boundary(id) != (split == 0)) {
                    continue;
                }
                if (++attempts > 4) {
                    break;
                }
                ids.push_back(id);
            }
            float score    = root[ids[split]];
            bool  complete = count != 0;
            for (int i = split + 1; i <= 6; ++i) {
                if (count && i == int(ids.size())) {
                    break;
                }
                if (!step(pos + i - split - 1, ids[i - 1])) {
                    return -1;
                }
                if (!count) {
                    int next = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
                    if (next == m->hparams.eos_id || boundary(next) || punctuation(next)) {
                        complete = true;
                        break;
                    }
                    if (i == 6 || m->text.is_special(next)) {
                        break;
                    }
                    ids.push_back(next);
                }
                score += logits[ids[i]];
            }
            auto text = m->text.decode(ids.data(), ids.size());
            if (count) {
                text = candidates[j];
            }
            if (complete && !text.empty() && (count || (text != original && score - baseline >= -8.0f)) &&
                std::isfinite(score - baseline)) {
                emit(context, j, text.c_str(), score - baseline);
                ++emitted;
            }
        }
        return emitted;
    }
};
#endif

}  // namespace

extern const Arch arch = {
    /* .name             = */ "cohere_v2",
    /* .load_header      = */ load_header,
    /* .load_weights     = */ load_weights,
    /* .init_context     = */ init_context,
    /* .run              = */ run,
    /* .run_batch        = */ run_batch,
    /* .stream_validate  = */ nullptr,
    /* .stream_begin     = */ nullptr,
    /* .stream_feed      = */ nullptr,
    /* .stream_finalize  = */ nullptr,
    /* .stream_reset     = */ nullptr,
    /* .accepts_ext_kind = */ accepts_ext_kind,
    /* .run_validate = */ run_validate,
};

}  // namespace transcribe::cohere_v2

#ifdef TRANSCRIBE_COHERE_WORD_ALTERNATIVES
extern "C" int transcribe_cohere_top_k(transcribe_session *       session,
                                       int                        token,
                                       transcribe_cohere_choice * out,
                                       int                        k) try {
    using namespace transcribe::cohere_v2;
    if (!session || !session->model || session->model->arch != &arch || !out || k < 1 || k > 64) {
        return -1;
    }
    auto                        s = static_cast<CohereV2Session *>(session);
    auto                        m = static_cast<CohereV2Model *>(s->model);
    std::lock_guard<std::mutex> lock(m->compute_mutex);
    Review                      r{ s, m, {} };
    if (token < 0 || token >= int(s->review_positions.size()) || !r.prefix(s->review_positions[token])) {
        return -1;
    }
    int i = 0;
    for (int id : r.best(k)) {
        out[i++] = { id, m->text.token(id).c_str(), r.logits[id] };
    }
    return i;
} catch (...) {
    return -1;
}

extern "C" int transcribe_cohere_score_word(transcribe_session *   session,
                                            int                    word,
                                            const char * const *   candidates,
                                            int                    count,
                                            transcribe_cohere_emit emit,
                                            void *                 context) try {
    using namespace transcribe::cohere_v2;
    if (!session || !session->model || session->model->arch != &arch || !emit || count < 0 || count > 5 ||
        (count && !candidates)) {
        return -1;
    }
    auto                        s = static_cast<CohereV2Session *>(session);
    auto                        m = static_cast<CohereV2Model *>(s->model);
    std::lock_guard<std::mutex> lock(m->compute_mutex);
    if (word < 0 || word >= int(s->words.size()) || s->review_positions.size() != s->tokens.size()) {
        return -1;
    }
    return Review{ s, m, {} }.score(word, candidates, count, emit, context);
} catch (...) {
    return -1;
}
#endif
