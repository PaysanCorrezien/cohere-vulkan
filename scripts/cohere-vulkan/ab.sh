#!/usr/bin/env bash
# Interleaved A/B benchmark of two transcribe-cli builds on the same GPU.
#
# Laptop GPUs drift 20-30% within minutes (power and thermal state), so the
# two builds alternate in rounds and only warm runs count.
#
# usage: ab.sh <dirA> <dirB> <model.gguf> <lang> <rounds> <clip.wav>...
#   dirA, dirB  folders holding transcribe-cli(.exe) and its libraries
#   lang        language hint passed to -l (e.g. fr, en)
#
# Prints the median total and decode time per build and clip, plus each
# build's transcript of each clip, so a speed-up never hides a text change.
set -euo pipefail

if [ "$#" -lt 6 ]; then
    sed -n '2,13p' "$0"
    exit 2
fi

dir_a=$1; dir_b=$2; model=$3; lang=$4; rounds=$5; shift 5
results=$(mktemp)
trap 'rm -f "$results"' EXIT

cli() {
    if [ -x "$1/transcribe-cli.exe" ]; then echo "$1/transcribe-cli.exe"; else echo "$1/transcribe-cli"; fi
}

for round in $(seq "$rounds"); do
    for dir in "$dir_a" "$dir_b"; do
        for clip in "$@"; do
            out=$(TRANSCRIBE_CLI_RUN_TIMINGS=1 "$(cli "$dir")" -m "$model" --backend vulkan -l "$lang" \
                --timestamps none -r 8 "$clip" 2>&1)
            # Drop the first two runs: pipeline creation and clock ramp-up.
            echo "$out" | grep '^run-timings:' | tail -n 6 |
                awk -v d="$dir" -v c="$(basename "$clip")" '{print d "\t" c "\t" $2 "\t" $4}' >> "$results"
            if [ "$round" = 1 ]; then
                printf '%s\t%s\t%s\n' "$(basename "$dir")" "$(basename "$clip")" \
                    "$(echo "$out" | grep '^text:' | cut -c7-)"
            fi
        done
    done
done

echo
awk -F'\t' '
    { key = $1 "\t" $2; total[key] = total[key] " " $3; decode[key] = decode[key] " " $4 }
    function median(list,    a, n) { n = split(list, a, " "); asort(a); return a[int((n + 1) / 2)] }
    END {
        for (key in total) {
            n = split(total[key], tmp, " ")
            split(key, parts, "\t")
            printf "%-40s %-16s n=%-3d total_p50=%6.1f ms  decode_p50=%6.1f ms\n", parts[1], parts[2], n,
                median(total[key]), median(decode[key])
        }
    }' "$results" | sort -k2,2 -k1,1
