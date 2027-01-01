# ACE Music V1 Flash for Fabric

Experimental desktop CLI using [ACE Music](https://acemusic.ai) and Fabric's
in-tree llama and GGML. The target is off by default and runs in its own process.
It does not install an SDK entry point or change the ACE-Step and MiniMax CLIs.

## Build

Run from the Fabric root with a C++17 compiler. Enable the desired GGML backend
for the host, for example `-DGGML_METAL=ON` on Apple silicon.

```sh
cmake -S . -B build-flash -DCMAKE_BUILD_TYPE=Release \
  -DFABRIC_BUILD_SPEECH=ON -DSPEECH_BUILD_AUDIOGEN=ON \
  -DSPEECH_BUILD_TESTS=ON -DAUDIOGEN_BUILD_FLASH=ON \
  -DSPEECH_BUILD_WHISPER=OFF -DSPEECH_BUILD_PARAKEET=OFF -DSPEECH_BUILD_TTS=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build build-flash --config Release --target ace-music-cli test-ace-music-flash test-ace-music-loop
ctest --test-dir build-flash/engines/speech/audiogen -C Release -R ace-music --output-on-failure
```

## Prepare local weights

Check the separate [model terms](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/24af681c6be59f85cca8213a898de2e0b854ea04/LICENSE)
before use. This target never downloads assets. Point `MODEL` at a trusted local copy
of that revision with the original lm, dit and decoder directories. Point `FLASH`
at the upstream source revision in [NOTICE](NOTICE). Use the conversion environment
from that project with Fabric's gguf-py and conversion dependencies. The Python
tools run once, outside the native CLI. The following example uses a POSIX shell.

```sh
export PYTHONPATH="$PWD/gguf-py:$FLASH"
mkdir -p "$OUT"
python convert_hf_to_gguf.py "$MODEL/lm" --outtype f16 --outfile "$OUT/base.gguf"
python "$FLASH/src/cpp/convert/convert_lm.py" --gguf "$OUT/base.gguf" --lm "$MODEL/lm" --out "$OUT/lm.gguf"
python "$FLASH/src/cpp/convert/convert_dit.py" --dit "$MODEL/dit" --out "$OUT/dit.gguf"
python "$FLASH/src/cpp/convert/convert_audio_decoder.py" --decoder "$MODEL/decoder" --out "$OUT/decoder.gguf" --f16
```

The intermediate base GGUF lacks the loop. The final model stores 24 physical
layers, reserves three visits through layers 8–15 and uses two visits by default.
The converter constructs the initial state with NumPy seed 42 when the checkpoint
omits the table. The converted weights differ in precision from the BF16 source.

Set `ACE_MUSIC_FLASH_LM="$OUT/lm.gguf"` in the CTest environment to run the
CPU integration test for repeated layers, suffix embeddings and position limits.
Only this test is skipped when the weights are unavailable.

## Generate music

```sh
build-flash/bin/ace-music-cli --models "$OUT" --prompt 'Warm solo piano' \
  --duration 30 --seed 7 --abc --out piano.wav
build-flash/bin/ace-music-cli --models "$OUT" --prompt 'Acoustic Latin pop' \
  --lyrics-file lyrics.txt --language es --duration 60 --seed 7 --out song.wav
build-flash/bin/ace-music-cli --models "$OUT" --prompt 'Jazz trio' \
  --score piano.wav.abc --bpm 120 --key 'C major' --meter 4 --out trio.wav
```

* Use a new output name. The CLI also saves the plan, raw music codes and optional ABC.
  Supply a plain ABC file without wrapper tags. Tempo, key and meter overrides
  are explicit. The CLI does not parse or transpose the score.
* Device selection uses GGML device names. `--threads` controls the LM CPU pool.
  Audio graphs use the backend's separate pool. The selected device can fall back
  to CPU for unsupported operations.
* Duration sets a ceiling of 25 codes per second. EOS may stop early. The model's
  context budget also includes text and ABC. The sampler uses a flat plan parser
  and reapplies user fields before score and music generation. Sampling and
  plan overrides may differ from the Python implementation.
* The DiT uses midpoint sampling with 16 steps, a 768-code window, 256 codes of
  shared context and 16 regenerated frames. A linear crossfade joins the overlap.
  Each update flushes stable stereo float32 samples at 48 kHz and refreshes the
  WAV header. A sub-window track is delivered at the end. Peaks can exceed 1.0.
* Standard output gives JSON timing in seconds. First PCM includes model load.
  Generation starts after load and includes file writes. RTF is generation time
  divided by actual audio duration. A shorter time to first PCM alone does not
  guarantee gapless listening.

Only run with trusted local model files. Upstream loaders can terminate on corrupt
assets. In-process use needs recoverable errors, cancellation and lifecycle handling.
