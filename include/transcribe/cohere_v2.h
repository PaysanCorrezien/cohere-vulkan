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

#endif
