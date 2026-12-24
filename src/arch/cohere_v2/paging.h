#pragma once

#include "cohere_v2.h"
#include "encoder.h"
#include "ggml-alloc.h"
#include "gguf.h"
#ifdef GGML_USE_VULKAN
#    include "ggml-vulkan.h"
#endif
#include "transcribe-log.h"
#include "transcribe-path.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <future>
#include <mutex>
#include <thread>

namespace transcribe::cohere_v2 {

struct EncoderPages {
    // The two slots are shared by all sessions of this model.
    std::mutex                   mutex;
    // One thread copies from the OS file cache slower than the GPU consumes.
    std::array<std::ifstream, 4> files;
    int                          resident    = 0;
    size_t                       group_limit = 4;
    bool                         promote     = false;
    std::vector<size_t>          page_sizes;
    std::vector<size_t>          offsets;
    std::vector<uint8_t>         staging;
    ggml_context *               ctx    = nullptr;
    ggml_backend_buffer_t        buffer = nullptr;
    ggml_tensor *                slots[2]{};
    ggml_backend_buffer_t        slot_buffers[2]{};
    void *                       mapped[2]{};

    // The pieces share the same weight leaves.
    size_t graph_capacity(const HParams & hp) const {
        return encoder_graph_capacity(hp) + (group_limit - 1) * (1024 + 96 * static_cast<size_t>(hp.enc_n_layers));
    }

    ~EncoderPages() {
        for (auto & slot : slot_buffers) {
            safe_buffer_free(slot);
        }
        safe_buffer_free(buffer);
        if (ctx) {
            ggml_free(ctx);
        }
    }

    transcribe_status load(CohereV2Model & m, const std::string & path, gguf_context * gguf) {
        for (auto & in : files) {
            in.open(path_from_utf8(path), std::ios::binary | std::ios::ate);
        }
        auto &     file   = files[0];
        const auto length = file.tellg();
        if (!files.back() || length < 0) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "cohere_v2: cannot open encoder weight file %s", path.c_str());
            return TRANSCRIBE_ERR_GGUF;
        }
        const int n = m.hparams.enc_n_layers - resident;
        offsets.resize(n);
        std::vector<size_t> sizes(n);

        struct Alias {
            ggml_tensor * tensor;
            int           page;
            size_t        offset;
        };

        std::vector<Alias> aliases;
        ctx = ggml_init({ (size_t(gguf_get_n_tensors(gguf)) + 2) * ggml_tensor_overhead() + 256, nullptr, true });
        if (!ctx) {
            return TRANSCRIBE_ERR_OOM;
        }
        for (auto * t = ggml_get_first_tensor(m.ctx_meta); t; t = ggml_get_next_tensor(m.ctx_meta, t)) {
            const auto idx = gguf_find_tensor(gguf, t->name);
            if (idx < 0) {
                return TRANSCRIBE_ERR_GGUF;
            }
            const size_t start = gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, idx);
            const size_t bytes = ggml_nbytes(t);
            if (start > size_t(length) || bytes > size_t(length) - start) {
                log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "cohere_v2: truncated GGUF at %s", t->name);
                return TRANSCRIBE_ERR_GGUF;
            }
            int layer = -1;
            if (std::sscanf(t->name, "enc.blocks.%d.", &layer) == 1 && layer >= resident &&
                layer < m.hparams.enc_n_layers) {
                const int page = layer - resident;
                if (!sizes[page]) {
                    offsets[page] = start;
                }
                if (start < offsets[page] + sizes[page] ||
                    start - offsets[page] - sizes[page] >= gguf_get_alignment(gguf)) {
                    log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "cohere_v2: paging requires contiguous blocks at %s", t->name);
                    return TRANSCRIBE_ERR_GGUF;
                }
                sizes[page] = start - offsets[page] + bytes;
                // Batch norm is folded once at load, before any page is present.
                const bool fold_depthwise =
                    m.plan.primary_kind == transcribe::BackendKind::Vulkan && std::strstr(t->name, ".conv.depthwise.");
                if (!std::strstr(t->name, ".conv.bn.") && !fold_depthwise) {
                    if (promote && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16)) {
                        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "cohere_v2: CPU paging cannot promote %s", t->name);
                        return TRANSCRIBE_ERR_INVALID_ARG;
                    }
                    aliases.push_back({ t, page, start - offsets[page] });
                    continue;
                }
            }
            auto * copy = ggml_dup_tensor(ctx, t);
            ggml_set_name(copy, t->name);
            aliases.push_back({ t, -1, 0 });
        }
        const size_t capacity = *std::max_element(sizes.begin(), sizes.end());
        if (!capacity) {
            return TRANSCRIBE_ERR_GGUF;
        }
        bool needs_staging = false;
        page_sizes         = std::move(sizes);
        for (int i = 0; i < std::min(n, 2); ++i) {
            slots[i] = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, capacity);
#ifdef GGML_USE_VULKAN
            // Preallocated slots are skipped by the context allocator. Leave
            // any unmappable slot there for the normal tensor_set path.
            if (m.plan.primary_kind == BackendKind::Vulkan) {
                slot_buffers[i] = ggml_backend_vk_alloc_mapped(m.plan.primary, capacity, &mapped[i]);
                if (auto * slot = slot_buffers[i]) {
                    ggml_backend_buffer_set_usage(slot, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    if (ggml_backend_tensor_alloc(slot, slots[i], ggml_backend_buffer_get_base(slot)) !=
                        GGML_STATUS_SUCCESS) {
                        return TRANSCRIBE_ERR_BACKEND;
                    }
                }
            }
#endif
            needs_staging |= mapped[i] == nullptr;
        }
        staging.resize(needs_staging ? capacity : std::min<size_t>(capacity, 1024 * 1024));
        buffer = ggml_backend_alloc_ctx_tensors(ctx, m.plan.primary);
        if (!buffer) {
            return TRANSCRIBE_ERR_OOM;
        }
        ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto * copy = ggml_get_first_tensor(ctx);
        for (auto & a : aliases) {
            auto * base = a.page < 0 ? copy : slots[a.page % 2];
            if (a.offset % ggml_backend_buffer_get_alignment(base->buffer) != 0 ||
                ggml_backend_tensor_alloc(base->buffer, a.tensor, static_cast<char *>(base->data) + a.offset) !=
                    GGML_STATUS_SUCCESS) {
                log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "cohere_v2: unsupported slot alignment at %s", a.tensor->name);
                return TRANSCRIBE_ERR_BACKEND;
            }
            if (a.page < 0) {
                const auto idx = gguf_find_tensor(gguf, copy->name);
                file.seekg(gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, idx));
                for (size_t pos = 0; pos < ggml_nbytes(copy);) {
                    const size_t bytes = std::min(staging.size(), ggml_nbytes(copy) - pos);
                    if (!file.read(reinterpret_cast<char *>(staging.data()), bytes)) {
                        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "cohere_v2: failed to read %s", copy->name);
                        return TRANSCRIBE_ERR_GGUF;
                    }
                    ggml_backend_tensor_set(copy, staging.data(), pos, bytes);
                    pos += bytes;
                }
                copy = ggml_get_next_tensor(ctx, copy);
            }
        }
        return TRANSCRIBE_OK;
    }

    bool fetch(size_t i) {
        // The scheduler has synchronized the slot's previous reader.
        void *       dst   = mapped[i % 2];
        char *       out   = static_cast<char *>(dst ? dst : staging.data());
        const size_t share = page_sizes[i] / files.size() + 1;
        const auto   read  = [&](size_t part) {
            const size_t begin = std::min(part * share, page_sizes[i]);
            auto &       in    = files[part];
            in.clear();
            in.seekg(offsets[i] + begin);
            return bool(in.read(out + begin, std::min(share, page_sizes[i] - begin)));
        };
        std::array<std::future<bool>, std::tuple_size_v<decltype(files)> - 1> others;
        for (size_t part = 0; part < others.size(); ++part) {
            others[part] = std::async(std::launch::async, read, part + 1);
        }
        bool ok = read(0);
        for (auto & other : others) {
            ok &= other.get();
        }
        if (!ok) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "cohere_v2: failed to read encoder block %zu at byte %zu", resident + i,
                    offsets[i]);
            return false;
        }
        if (!dst) {
            ggml_backend_tensor_set(slots[i % 2], staging.data(), 0, page_sizes[i]);
        }
        return true;
    }
};

struct PageRun {
    EncoderPages &                     pages;
    std::unique_lock<std::mutex>       lock;
    ggml_backend_sched_t               sched;
    const std::vector<ggml_tensor *> & inputs;
    size_t                             next    = 0;
    int64_t                            wait_us = 0;
    transcribe_status                  status  = TRANSCRIBE_OK;

    // One producer per pass. The callback releases the preceding slot
    // only after the backend has synchronized all its readers.
    std::mutex              guard;
    std::condition_variable changed;
    bool                    stop     = false;
    bool                    ready    = false;
    transcribe_status       transfer = TRANSCRIBE_OK;
    std::thread             reader;

    void read_pages() {
        for (size_t i = 0; i < inputs.size(); ++i) {
            transcribe_status result = TRANSCRIBE_OK;
            try {
                if (!pages.fetch(i)) {
                    result = TRANSCRIBE_ERR_GGUF;
                }
            } catch (...) {
                result = TRANSCRIBE_ERR_BACKEND;
            }
            std::unique_lock<std::mutex> hold(guard);
            transfer = result;
            ready    = true;
            changed.notify_one();
            if (result != TRANSCRIBE_OK) {
                return;
            }
            changed.wait(hold, [this] { return stop || !ready; });
            if (stop) {
                return;
            }
        }
    }

    PageRun(EncoderPages & p, ggml_backend_sched_t s, const std::vector<ggml_tensor *> & x) :
        pages(p),
        lock(p.mutex),
        sched(s),
        inputs(x),
        reader([this] { read_pages(); }) {
        ggml_backend_sched_set_eval_callback(s, callback, this);
    }

    ~PageRun() {
        ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
        {
            std::lock_guard<std::mutex> hold(guard);
            stop = true;
        }
        changed.notify_one();
        reader.join();
    }

    // The scheduler synchronizes at x, the input of each paged block.
    // The preceding block has finished, so its slot can hold the next page.
    static bool callback(ggml_tensor * t, bool ask, void * data) {
        auto & run = *static_cast<PageRun *>(data);
        if (ask) {
            return run.next < run.inputs.size() && t == run.inputs[run.next];
        }
        const auto                   start = ggml_time_us();
        std::unique_lock<std::mutex> hold(run.guard);
        run.changed.wait(hold, [&run] { return run.ready; });
        run.wait_us += ggml_time_us() - start;
        run.status = run.transfer;
        if (run.status != TRANSCRIBE_OK) {
            log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "cohere_v2: encoder page transfer failed at block %zu",
                    run.pages.resident + run.next);
            return false;
        }
        ++run.next;
        run.ready = false;
        run.changed.notify_one();
        return true;
    }
};

}  // namespace transcribe::cohere_v2
