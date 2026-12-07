#!/bin/bash
# =============================================================================
#  examples.sh — a guided tour of Part 5, in the order of the textbook.
#
#  Each example runs ./run.sh with a preset and says what to look for. Open the
#  PNG files it writes to ./out next to the WAV files and listen while you look.
#
#  Usage:
#     ./examples.sh            # show the menu
#     ./examples.sh chirp      # run one example
# =============================================================================
set -euo pipefail
ORIG="$PWD"   # to resolve a relative path passed to "mine"
cd "$(dirname "${BASH_SOURCE[0]}")"

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    B='\033[1m'; C='\033[36m'; D='\033[2m'; X='\033[0m'
else
    B=''; C=''; D=''; X=''
fi

RUN=./run.sh
note() { printf "\n${B}● %s${X}\n  ${D}%s${X}\n\n" "$1" "$2"; }

menu() {
    printf "${B}Voice — guided examples${X}  ${D}(pictures and sounds go to ./out)${X}\n"
    printf "${D}usage: ./examples.sh <name>${X}\n\n"
    printf "  ${C}selftest${X}  check the toolkit against answers worked out on paper   (Ch. 0)\n"
    printf "  ${C}sine${X}      one pure tone → one horizontal line                     (Ch. 2)\n"
    printf "  ${C}chord${X}     three notes at once → three lines                       (Ch. 2)\n"
    printf "  ${C}vowel${X}     a cartoon \"ah\": harmonics and formants                  (Ch. 2)\n"
    printf "  ${C}chirp${X}     a rising tone: straight in Hz, bent in mel              (Ch. 3)\n"
    printf "  ${C}dataset${X}   who speaks, how long the clips are                      (Ch. 1)\n"
    printf "  ${C}digits${X}    spectrograms of one speaker saying 0–9                  (Ch. 3)\n"
    printf "  ${C}mine${X}      your own recording:  ./examples.sh mine my.wav          (Ch. 1)\n"
    printf "  ${C}judge${X}     train and grade the digit recogniser (Mac)              (Ch. 4)\n"
    printf "  ${C}mistake${X}   hear what the judge gets wrong (Mac)                    (Ch. 4)\n"
    printf "  ${C}nonsense${X}  ask the judge about a vowel that is no digit (Mac)       (Ch. 4)\n"
    printf "  ${C}codec${X}     train the codec, measure each codebook (Mac, 21 min)    (Ch. 5–7)\n"
    printf "  ${C}roundtrip${X} a \"seven\" → 384 tokens → sound, 1–4 books (Mac)         (Ch. 7)\n"
    printf "  ${C}gpt${X}       train the GPT on codec tokens, grade it (Mac, 6 min)     (Ch. 8–9)\n"
    printf "  ${C}speak${X}     the GPT says 0–9, twice each (Mac)                       (Ch. 9)\n\n"
}

cmd="${1:-menu}"
case "$cmd" in
    selftest)
        note "selftest" "Seven checks whose right answers follow from the maths in Chapters 1–3."
        $RUN selftest ;;
    sine)
        note "sine — 440 Hz" "out/sine.png: one thin line at 440 Hz. Its thickness is the Hann window's main lobe."
        $RUN synth sine ;;
    chord)
        note "chord — A major" "Three lines, close together: the notes are only 114 and 105 Hz apart."
        $RUN synth chord ;;
    vowel)
        note "vowel — a cartoon \"ah\"" "out/vowel.png: stripes every 120 Hz (harmonics), brightest near 700 and 1220 Hz (formants)."
        $RUN synth vowel ;;
    chirp)
        note "chirp — 100 → 3500 Hz" "out/chirp.png is a straight diagonal; out/chirp.mel.png bends, because mel stretches the low end."
        $RUN synth chirp ;;
    dataset)
        note "dataset — the Free Spoken Digit Dataset" "3000 clips, 6 speakers. Note how short they are: almost all fit in 0.77 s."
        $RUN dataset ;;
    digits)
        note "digits — george says 0 to 9" "Compare the pictures: vowels are bright stripes low down; the 's' of six and seven is hiss at the top."
        for d in 0 1 2 3 4 5 6 7 8 9; do
            $RUN spectrogram "data/fsdd/recordings/${d}_george_0.wav" | tail -1
        done ;;
    mine)
        file="${2:-}"
        [ -n "$file" ] || { echo "usage: ./examples.sh mine <file.wav>"; exit 1; }
        case "$file" in /*) ;; *) file="$ORIG/$file" ;; esac
        note "mine — your own recording" "Any WAV works. On a Mac, convert a voice memo with:  afconvert -f WAVE -d LEI16@8000 -c 1 in.m4a out.wav"
        $RUN spectrogram "$file" ;;
    judge)
        note "judge — the digit recogniser" "Trains in seconds. Read the confusion matrix: every number off the diagonal is a mistake."
        $RUN judge ;;
    mistake)
        note "mistake — 6_jackson_1.wav" "Said six, heard seven. Listen with: afplay data/fsdd/recordings/6_jackson_1.wav"
        $RUN listen data/fsdd/recordings/6_jackson_1.wav ;;
    nonsense)
        note "nonsense — a synthetic vowel" "A judge always answers. Low confidence is the only sign the question made no sense."
        $RUN synth vowel >/dev/null
        $RUN listen out/vowel.wav ;;
    codec)
        note "codec — sound → tokens → sound" "Trains for about 21 minutes the first time. Then listen to out/codec/*.books1.wav … books4.wav in order."
        $RUN codec ;;
    roundtrip)
        note "roundtrip — 7_george_0.wav" "The tokens of one recording, and the judge on its decoded versions. Listen: afplay out/7_george_0.codec1.wav"
        $RUN roundtrip data/fsdd/recordings/7_george_0.wav ;;
    gpt)
        note "gpt — a Transformer over codec tokens" "Trains until the validation loss stops improving, then speaks 100 clips. Listen in out/generated/."
        $RUN gpt ;;
    speak)
        note "speak — every digit, twice" "Each run draws new clips. Try --temperature 0.6 and 1.2 too (Chapter 9.3)."
        $RUN speak all --count 2 ;;
    menu|help|-h|--help)
        menu ;;
    *)
        printf "Unknown example: %s\n\n" "$cmd"; menu; exit 1 ;;
esac
