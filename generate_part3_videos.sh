#!/usr/bin/env bash
# Generate the six Part-3 comparison videos for the workshop.
#
# Runs all 6 generations sequentially through the Docker container.
# Total ~18-25 minutes at 480P on a single GPU.
#
# Output:  ./outputs/01_baseline.mp4 ... ./outputs/06_image_B.mp4
#
# Prereqs:
#   - wan22-workshop image built (docker build -t wan22-workshop .)
#   - Wan2.2-S2V-14B/ directory present with model weights
#   - examples/ directory present with the curated example pack
#     (run the SWITCHdrive download cell of the notebook once to populate it,
#      or unzip it manually here)

set -euo pipefail

mkdir -p outputs examples .hf_cache

# Examples to use — these are the filenames in the SWITCHdrive pack
SPEECH_IMG="examples/speech_rick-Einstein.png"
SPEECH_AUD="examples/speech_rick-Einstein.mp3"
MUSIC_AUD="examples/sing_Viva la vida.mp3"
ALT_IMG="examples/sing_Viva la vida.png"      # image B (different identity)

# Prompts
PROMPT_A="A person speaking with expressive gestures, cinematic lighting"
PROMPT_B="A close-up portrait, dramatic studio lighting, intense gaze"

# Verify example files are present
for f in "$SPEECH_IMG" "$SPEECH_AUD" "$MUSIC_AUD" "$ALT_IMG"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: missing $f"
        echo "Run the SWITCHdrive download cell of the notebook first, or unzip the pack into ./examples/"
        exit 1
    fi
done

# Generate a silence track matching the speech audio's duration
SILENCE_AUD="examples/_silence.wav"
if [[ ! -f "$SILENCE_AUD" ]]; then
    echo "Creating silent audio track..."
    # Use the running container's ffmpeg to make a silence file of matching length
    docker run --rm -v "$(pwd):/workspace" --entrypoint "" wan22-workshop \
        bash -c "DURATION=\$(ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 /workspace/$SPEECH_AUD) && \
                 ffmpeg -f lavfi -i anullsrc=channel_layout=mono:sample_rate=16000 -t \$DURATION -y /workspace/$SILENCE_AUD" \
        2>&1 | tail -5
fi

# Generation wrapper — invokes generate.py inside the container
generate() {
    local NAME=$1
    local IMG=$2
    local AUD=$3
    local PROMPT=$4
    local SEED=$5

    if [[ -f "outputs/${NAME}.mp4" ]]; then
        echo "▶ ${NAME}.mp4 already exists, skipping"
        return
    fi

    echo
    echo "==============================================================="
    echo "Generating: $NAME"
    echo "  image:  $IMG"
    echo "  audio:  $AUD"
    echo "  prompt: $PROMPT"
    echo "  seed:   $SEED"
    echo "==============================================================="

    docker run --rm \
        --gpus all \
        --ipc=host --shm-size=16g \
        -v "$(pwd)/Wan2.2-S2V-14B:/workspace/Wan2.2-S2V-14B" \
        -v "$(pwd)/outputs:/workspace/outputs" \
        -v "$(pwd)/examples:/workspace/examples" \
        -v "$(pwd)/.hf_cache:/workspace/.hf_cache" \
        --entrypoint "" \
        wan22-workshop \
        python /workspace/Wan2.2/generate.py \
            --task s2v-14B \
            --size "832*480" \
            --ckpt_dir /workspace/Wan2.2-S2V-14B \
            --offload_model True \
            --convert_model_dtype \
            --prompt "$PROMPT" \
            --image "/workspace/$IMG" \
            --audio "/workspace/$AUD" \
            --save_file "/workspace/outputs/${NAME}.mp4" \
            --base_seed "$SEED"

    if [[ -f "outputs/${NAME}.mp4" ]]; then
        echo "✓ outputs/${NAME}.mp4 ($(du -h outputs/${NAME}.mp4 | cut -f1))"
    else
        echo "✗ generation failed for $NAME"
        exit 1
    fi
}

START=$(date +%s)

# The six comparisons from the notebook's Part 3 table
generate "01_baseline"    "$SPEECH_IMG" "$SPEECH_AUD"  "$PROMPT_A" 42
generate "02_seed_123"    "$SPEECH_IMG" "$SPEECH_AUD"  "$PROMPT_A" 123
generate "03_prompt_B"    "$SPEECH_IMG" "$SPEECH_AUD"  "$PROMPT_B" 42
generate "04_music"       "$SPEECH_IMG" "$MUSIC_AUD"   "$PROMPT_A" 42
generate "05_silence"     "$SPEECH_IMG" "$SILENCE_AUD" "$PROMPT_A" 42
generate "06_image_B"     "$ALT_IMG"    "$SPEECH_AUD"  "$PROMPT_A" 42

END=$(date +%s)
ELAPSED=$((END - START))
MINS=$((ELAPSED / 60))

echo
echo "==============================================================="
echo "All six videos generated in ${MINS} minutes"
echo "==============================================================="
ls -la outputs/
