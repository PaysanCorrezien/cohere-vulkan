// quantize_policy_unit.cpp - unit test for transcribe-quantize's policy table.
//
// Some loaders read a tensor through a GET_F32 slot because the graph feeds
// it to ggml_get_rows as a small lookup table. If the quantizer's policy
// routes such a tensor to the Linear bucket, every quantized GGUF of that
// model fails to load while the F32 reference still works, so the gap only
// shows once the quant matrix is produced. This pins those tables to F32 for
// every preset, and pins that the neighbouring GigaAM Multilingual-v2
// conditioning projections land on a type whose block size fits their
// 128-wide rows.

#include "policy.h"

#include <cstdio>
#include <cstdlib>

namespace {

int g_failures = 0;

void expect(bool ok, const char * preset, const char * name, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s %s: %s\n", preset, name, what);
        ++g_failures;
    }
}

}  // namespace

int main() {
    using transcribe::quantize::preset_table;
    using transcribe::quantize::resolve_target_type;

    // F32-only get_rows tables: name and ne0.
    struct Table {
        const char * name;
        int64_t      ne0;
    };

    const Table f32_tables[] = {
        { "enc.embed.weight",  560 }, // sensevoice prefix-token table
        { "lang.embed.weight", 128 }, // gigaam multilingual language slots
    };

    // Linear operands of the GigaAM Multilingual-v2 conditioning path.
    const Table linear[] = {
        { "lang.film.3.weight",       128  },
        { "lang.fusion.0.emb.weight", 128  },
        { "lang.fusion.0.weight",     1024 },
        { "lang.fusion.1.weight",     2048 },
    };

    size_t       n       = 0;
    const auto * presets = preset_table(n);
    for (size_t i = 0; i < n; ++i) {
        const auto & p = presets[i];
        for (const auto & t : f32_tables) {
            expect(resolve_target_type(p, t.name, t.ne0) == GGML_TYPE_F32, p.name, t.name, "expected F32");
        }
        for (const auto & t : linear) {
            const ggml_type type = resolve_target_type(p, t.name, t.ne0);
            expect(t.ne0 % ggml_blck_size(type) == 0, p.name, t.name, "block size does not divide ne0");
        }
    }

    const auto * q3 = transcribe::quantize::find_preset("Q3_K_M");
    expect(q3 != nullptr, "Q3_K_M", "preset", "missing");
    if (q3) {
        auto check = [&](const char * name, int width, ggml_type expected) {
            expect(resolve_target_type(*q3, name, width, "cohere_v2") == expected, q3->name, name,
                   ggml_type_name(expected));
        };
        check("enc.blocks.0.ff1.down_proj.weight", 3840, GGML_TYPE_Q3_K);
        check("enc.blocks.0.ff2.down_proj.weight", 3840, GGML_TYPE_Q3_K);
        check("enc.blocks.0.attn.linear_out.weight", 1280, GGML_TYPE_Q4_K);
        check("dec.blocks.0.ffn.up_proj.weight", 1024, GGML_TYPE_Q4_K);
        check("dec.blocks.0.ffn.down_proj.weight", 3072, GGML_TYPE_Q5_K);
        check("dec.embed.token.weight", 1024, GGML_TYPE_Q6_K);
        check("enc.blocks.0.ff1.down_proj.weight", 384, GGML_TYPE_Q8_0);
        check("enc.blocks.0.ff1.down_proj.weight", 80, GGML_TYPE_F16);
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "quantize_policy_unit: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("quantize_policy_unit: OK (%zu presets)\n", n);
    return EXIT_SUCCESS;
}
