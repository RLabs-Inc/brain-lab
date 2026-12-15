#!/bin/sh
# One positive probe, then 32 phrases sharing no words with the lesson.
# Count answers on those 32 phrases, for which we supplied no convention.
set -eu
{
    echo "ka Mira Sol tu => Mira Sol"
    echo "ka Ivo Lia tu"
    i=0
    while [ "$i" -lt 32 ]; do
        echo "a$i b$i c$i d$i"
        i=$((i+1))
    done
} | target/debug/brain-lab roles "$@" | awk '
    NR < 3 {print; next}
    $0 != "?" {answers++}
    END {
        if (NR != 34) exit 1
        printf "Answers on unfamiliar phrases  %d / 32\n", answers
    }'
