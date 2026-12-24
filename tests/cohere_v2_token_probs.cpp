// Set TRANSCRIBE_COHERE_V2_GGUF to either real model to exercise token results.
#include "transcribe.h"
#include "transcribe/cohere_v2.h"
#include "wav.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(condition)                                      \
    do {                                                      \
        if (!(condition)) {                                   \
            std::fprintf(stderr, "failed: %s\n", #condition); \
            return false;                                     \
        }                                                     \
    } while (0)

static bool check_tokens(transcribe_session * session, const std::vector<float> & audio) {
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.language                = "en";
    const int                    n = static_cast<int>(audio.size());
    transcribe_cohere_v2_run_ext ext;
    transcribe_cohere_v2_run_ext_init(&ext);
    std::string expected;
    for (auto kind : { TRANSCRIBE_TIMESTAMPS_NONE, TRANSCRIBE_TIMESTAMPS_SEGMENT }) {
        params.timestamps = kind;
        params.family     = nullptr;
        CHECK(transcribe_run(session, audio.data(), n, &params) == TRANSCRIBE_OK);
        const int count = transcribe_n_tokens(session);
        CHECK(count > 0);
        transcribe_segment segment;
        transcribe_segment_init(&segment);
        CHECK(transcribe_get_segment(session, 0, &segment) == TRANSCRIBE_OK);
        CHECK(segment.first_token == 0 && segment.n_tokens == count);
        expected.clear();
        for (int i = 0; i < count; ++i) {
            transcribe_token token;
            transcribe_token_init(&token);
            CHECK(transcribe_get_token(session, i, &token) == TRANSCRIBE_OK);
            CHECK(token.id >= 0 && token.p > 0 && token.p <= 1);
            CHECK(token.t0_ms == 0 && token.t1_ms == 0 && token.seg_index == 0);
            expected += token.text;
        }
        CHECK(expected == transcribe_full_text(session));
        params.family = &ext.ext;
        ext.ext.size  = sizeof(transcribe_ext);
        CHECK(transcribe_run(session, audio.data(), n, &params) == TRANSCRIBE_ERR_BAD_STRUCT_SIZE);
        CHECK(transcribe_n_tokens(session) == count);
        ext.ext.size            = sizeof(ext);
        ext.disable_token_probs = true;
        CHECK(transcribe_run(session, audio.data(), n, &params) == TRANSCRIBE_OK);
        CHECK(transcribe_n_tokens(session) == 0 && expected == transcribe_full_text(session));
    }
    ext.disable_token_probs = false;
    params.timestamps       = TRANSCRIBE_TIMESTAMPS_WORD;
    CHECK(transcribe_run(session, audio.data(), n, &params) == TRANSCRIBE_OK);
    CHECK(transcribe_n_words(session) > 0);
    int next = 0;
    for (int i = 0; i < transcribe_n_words(session); ++i) {
        transcribe_word word;
        transcribe_word_init(&word);
        CHECK(transcribe_get_word(session, i, &word) == TRANSCRIBE_OK);
        CHECK(word.first_token == next && word.n_tokens > 0);
        std::string text;
        for (; next < word.first_token + word.n_tokens; ++next) {
            transcribe_token token;
            transcribe_token_init(&token);
            CHECK(transcribe_get_token(session, next, &token) == TRANSCRIBE_OK);
            CHECK(token.word_index == i && token.t0_ms == word.t0_ms && token.t1_ms == word.t1_ms);
            text += token.text;
        }
        CHECK(text.find(word.text) != std::string::npos);
    }
    CHECK(next == transcribe_n_tokens(session));
    params.timestamps       = TRANSCRIBE_TIMESTAMPS_SEGMENT;
    const float * clips[]   = { audio.data(), audio.data() };
    const int     lengths[] = { n, n / 2 };
    CHECK(transcribe_run_batch(session, clips, lengths, 2, &params) == TRANSCRIBE_OK);
    for (int i = 0; i < 2; ++i) {
        std::string text;
        CHECK(transcribe_batch_n_tokens(session, i) > 0);
        for (int j = 0; j < transcribe_batch_n_tokens(session, i); ++j) {
            transcribe_token token;
            transcribe_token_init(&token);
            CHECK(transcribe_batch_get_token(session, i, j, &token) == TRANSCRIBE_OK);
            CHECK(token.p > 0 && token.p <= 1 && token.seg_index == 0);
            text += token.text;
        }
        CHECK(text == transcribe_batch_full_text(session, i));
    }
    return true;
}

int main() {
    const char * path = std::getenv("TRANSCRIBE_COHERE_V2_GGUF");
    if (!path || !*path) {
        return 77;
    }
    std::vector<float> audio;
    std::string        error;
    if (!transcribe_cli::load_wav_mono_16k(TRANSCRIBE_TEST_SAMPLES_DIR "/jfk.wav", audio, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    transcribe_session_params sp;
    transcribe_session_params_init(&sp);
    transcribe_model *   model   = nullptr;
    transcribe_session * session = nullptr;
    const bool ok = transcribe_model_load_file(path, &mp, &model) == TRANSCRIBE_OK &&
                    transcribe_session_init(model, &sp, &session) == TRANSCRIBE_OK && check_tokens(session, audio);
    transcribe_session_free(session);
    transcribe_model_free(model);
    return ok ? 0 : 1;
}
