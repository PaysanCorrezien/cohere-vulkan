#ifndef TRANSCRIBE_COHERE_V2_H
#define TRANSCRIBE_COHERE_V2_H

#include "transcribe.h"

// RUN extension for both cohere_v2 variants. NULL enables token probabilities.
#define TRANSCRIBE_EXT_KIND_COHERE_V2_RUN 0x4E523243u

struct transcribe_cohere_v2_run_ext {
    struct transcribe_ext ext;
    bool                  disable_token_probs;
};

static inline void transcribe_cohere_v2_run_ext_init(struct transcribe_cohere_v2_run_ext * params) {
    if (params) {
        params->ext.size            = sizeof(*params);
        params->ext.kind            = TRANSCRIBE_EXT_KIND_COHERE_V2_RUN;
        params->disable_token_probs = false;
    }
}

#ifdef __cplusplus
extern "C" {
#endif

#ifdef TRANSCRIBE_COHERE_WORD_ALTERNATIVES
struct transcribe_cohere_choice {
    int          id;
    const char * text;
    float        log_probability;
};

TRANSCRIBE_API int transcribe_cohere_top_k(struct transcribe_session *       session,
                                           int                               token,
                                           struct transcribe_cohere_choice * out,
                                           int                               k);

typedef void (*transcribe_cohere_emit)(void *, int, const char *, float);

TRANSCRIBE_API int transcribe_cohere_score_word(struct transcribe_session * session,
                                                int                         word,
                                                const char * const *        candidates,
                                                int                         count,
                                                transcribe_cohere_emit      emit,
                                                void *                      context);
#endif

#define TRANSCRIBE_EXT_KIND_COHERE_V2_MEETING_RUN 0x4E524D43u

struct transcribe_cohere_v2_meeting_adapter;

struct transcribe_cohere_v2_meeting_run_ext {
    struct transcribe_ext                               ext;
    const struct transcribe_cohere_v2_meeting_adapter * adapter;
    const float *                                       activity;
    size_t                                              n_activity;
};

TRANSCRIBE_API void transcribe_cohere_v2_meeting_run_ext_init(struct transcribe_cohere_v2_meeting_run_ext * ext);
TRANSCRIBE_API transcribe_status
transcribe_cohere_v2_meeting_adapter_load(const struct transcribe_model *                model,
                                          const char *                                   path,
                                          struct transcribe_cohere_v2_meeting_adapter ** out);
TRANSCRIBE_API void transcribe_cohere_v2_meeting_adapter_free(struct transcribe_cohere_v2_meeting_adapter * adapter);

#ifdef __cplusplus
}
#endif

#endif
