#pragma once

#include "cohere_v2.h"
#include "transcribe/cohere_v2.h"

struct MeetingRank {
    ggml_tensor * down = nullptr;
    ggml_tensor * up   = nullptr;
};

struct MeetingPair {
    MeetingRank q;
    MeetingRank v;
};

struct transcribe_cohere_v2_meeting_adapter {
    const transcribe::cohere_v2::CohereV2Model * model  = nullptr;
    ggml_context *                               ctx    = nullptr;
    ggml_backend_buffer_t                        buffer = nullptr;
    ggml_tensor *                                w1     = nullptr;
    ggml_tensor *                                b1     = nullptr;
    ggml_tensor *                                w2     = nullptr;
    ggml_tensor *                                b2     = nullptr;
    std::vector<MeetingPair>                     encoder;
    std::vector<MeetingPair>                     decoder;
    ~transcribe_cohere_v2_meeting_adapter();
};
