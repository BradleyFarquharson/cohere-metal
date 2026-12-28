# cohere-metal

[Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) running on your Mac's GPU, on hand-written Metal kernels. There's no PyTorch, Core ML or MLX at runtime, unless you opt in to the [Neural Engine encoder](#the-neural-engine-encoder). It's Swift, about 3,500 lines of Metal, and one weights file.

On an M5 Pro it transcribes LibriSpeech test-clean at **397x real time** with a **1.77% word error rate**. That's the same accuracy as Cohere's own PyTorch code, and **5.9x faster**. A typical 6-second sentence comes back in about **15 ms**.

This is an unofficial port and isn't affiliated with Cohere. Cohere Labs made the model and released it under Apache 2.0.

## Results

LibriSpeech test-clean: 2,620 clips, 5.4 hours of read English speech. Measured on a MacBook Pro (M5 Pro, 24 GB, macOS 27.2) that was also running other apps. Each clip is timed from samples in memory to finished text, one clip at a time, with no batching.

| Engine | WER | Speed (RTFx) | Per clip (median) | Per clip (p95) |
|---|---|---|---|---|
| **cohere-metal** (this repo, 4-bit decoder) | **1.77%** | **397x** | **16.1 ms** | **34.0 ms** |
| cohere-metal, 8-bit decoder | 1.77% | 351x | 18.1 ms | 40.2 ms |
| Cohere's PyTorch code (transformers on the GPU via MPS, bf16) | 1.78% | 67x | 92.3 ms | 232 ms |
| Parakeet TDT 0.6B v2 (FluidAudio's Core ML port, CPU + Neural Engine) | 2.00% | 165x | 41.7 ms | 69.0 ms |

Clean mode, which drops fillers and false starts, scores 1.82% on Metal and 1.83% on PyTorch, at 399x and 62x real time.

The Metal engine and Cohere's code wrote word-for-word the same text on 2,465 of the 2,620 clips (94%). The other 155 differ. The two use different number formats (fp16 and 4-bit here, bf16 there), and on a close call between two words that can tip the choice either way.

Parakeet's model card reports 1.69% on this set, using NVIDIA's own code and normalizer. The 2.00% here comes from FluidAudio's Core ML port, scored with the same normalizer as every other row. A repeat run of Metal and Parakeet landed within 3% of these speeds.

- **WER**: word error rate, where lower is better. References and transcripts both go through Whisper's English normalizer, the one the Open ASR Leaderboard uses, here without its British-to-American spelling map.
- **RTFx**: seconds of audio transcribed per second of compute, where higher is better.
- **Per clip**: the median and 95th-percentile time for one clip. The median clip is 5.8 s long, and the longest is 35 s (59 ms with `cohere-metal bench`).
- **Versions**: transformers 5.27.0.dev0, torch 2.15.0, FluidAudio 0.17.7.

The 4-bit decoder scores exactly the same as the 8-bit one, and runs 13% faster.

Run `bench/librispeech.sh --pytorch` to reproduce all of this on your own Mac.

## Quick start

You need macOS 26 or later on Apple Silicon, and Xcode 26 or later (it was built and tested with Xcode 27.1 and Swift 6.4). The one-time export also needs Python (tested with 3.12).

```bash
git clone https://github.com/BradleyFarquharson/cohere-metal && cd cohere-metal

# 1. Export the model once (downloads about 0.9 GB from Hugging Face and writes 871 MB to ~/.cache/cohere-metal/nano)
python3 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt
.venv/bin/python tools/export.py

# 2. Build and transcribe
swift build -c release
.build/release/cohere-metal transcribe recording.m4a
```

The CLI reads anything macOS can decode, including wav, m4a, mp3, flac and aiff. Recordings longer than 35 s are split at their quietest points, the same way Cohere's own code does it. Use `--verbatim` to keep fillers and false starts, and `--timing` to see where the time goes.

The first run after a build takes a few seconds longer while macOS compiles the kernels for your GPU. After that, loading takes well under a second.

### Use the 2.15B model instead of Nano

The same GPU engine also runs [Cohere Transcribe 2.0 (2.15B)](https://huggingface.co/CohereLabs/cohere-transcribe-2.0). Nano remains the default. To export the larger checkpoint at 8 bits and select it for one run:

```bash
.venv/bin/python tools/export.py --model-dir CohereLabs/cohere-transcribe-2.0 \
    --encoder-quant q8 --decoder-quant q4 --out "$HOME/.cache/cohere-metal/full-q8q4"
COHERE_METAL_DIR="$HOME/.cache/cohere-metal/full-q8q4" .build/release/cohere-metal transcribe recording.m4a
```

In Swift, pass the exported directory to `Engine(folder:)`. The 8-bit version stores the encoder at 8 bits and the decoder at 4. It is as accurate as the fp16 one, is at least as fast on most clips, uses half the GPU memory, and includes the word timestamp and forced-alignment heads (layer 8 CTC + layer 24 word-boundary), so there is little reason to export fp16 (leave out the two `--…-quant` options and it goes to `~/.cache/cohere-metal/full` without alignment heads to stay under 4 GiB, unless `--include-alignment` is passed). The Neural Engine encoder and the separate 200 MB compact model remain Nano-only. The other tables on this page describe Nano.

On the same M5 Pro, scored the same way and timed in one sitting, the 2.15B model makes fewer errors and runs about 3x slower than Nano:

| | Model file | GPU memory | test-clean WER | test-other WER | test-clean speed | 87 s recording |
|---|---|---|---|---|---|---|
| Nano | 913 MB | 965 MB | 1.82% | 3.45% | 421x | 161 ms |
| **2.15B, 8-bit** | **2.15 GB** | **2,090 MB** | **1.54%** | **2.73%** | **152x** | **478 ms** |
| 2.15B, fp16 | 4.27 GB | 4,192 MB | 1.55% | 2.73% | 133x | 491 ms |

## Smaller models

Three smaller versions of Nano are opt-in; standard Nano stays the default.

- **The 8-bit model** (485 MB) stores the encoder at 8 bits and the decoder at 4. It's as accurate as standard Nano, uses about half the GPU memory, and keeps word timestamps.
- **The 200 MB model** (210 MB) stores the encoder at 3 bits. It uses a quarter of the GPU memory. On clean speech it's as accurate as Cohere's own code; on noisy speech it makes about 1 more error in 1,000 words.
- **The 132 MB model** stores about four in five weights in 2 bits and the rest in 3, in the decoder too. It's a seventh of standard Nano's size and as fast as the 200 MB model. It makes about 1 more error in 1,000 words than standard Nano on clean speech, and about 5 more on noisy speech. In the 13 other languages it makes about 7 more, most of all in Greek, Chinese and Polish (see below).

LibriSpeech, clean mode, scored the same way as the table above:

| | Model file | GPU memory | test-clean WER | test-other WER |
|---|---|---|---|---|
| Cohere's PyTorch code (bf16) | 912 MB | | 1.83% | 3.46% |
| cohere-metal, standard Nano | 913 MB | 965 MB | 1.82% | 3.45% |
| **cohere-metal, 8-bit model** | **485 MB** | **512 MB** | **1.82%** | **3.47%** |
| **cohere-metal, 200 MB model** | **210 MB** | **254 MB** | **1.84%** | 3.56% |
| **cohere-metal, 132 MB model** | **132 MB** | **225 MB** | **1.94%** | 3.94% |
| **200 MB model with `--beam`** | **210 MB** | **266 MB** | **1.83%** | 3.52% |

- test-other is LibriSpeech's harder set: 2,939 clips, 5.3 hours of noisier, less clear speech.
- **Other languages.** On 100 clips of FLEURS in each of the 13 languages besides English, the average error rate is 6.8% for standard Nano, 6.7% for the 8-bit model, 7.1% for the 200 MB model and 7.5% for the 132 MB one (verbatim mode, Whisper's basic normalizer, characters instead of words for Chinese, Japanese and Korean). With so few clips a language, only the averages say much. `tools/fleurs.py` downloads the clips.
- **Speed.** On test-clean the 8-bit model ran at 431x real time, standard Nano at 397x, the 200 MB model at 377x and Cohere's PyTorch code at 62x. On an 87-second recording the 8-bit model is about as fast as standard Nano, and the 200 MB model about 5% slower. In a later sitting the 132 MB model ran at 389x and the 200 MB one at 372x; on the 87-second recording they tie. These were measured with other apps running, so treat them as rough.
- **Load time.** 0.07 s for the 8-bit model, 0.06 s for the 200 MB one and about 0.1 s for the 132 MB one, which unpacks its decoder first and needs about 32 MB more GPU memory while it does.
- **Memory.** The GPU memory column includes the model file, which macOS can drop and read again when it needs the room. Without the file, the app takes about 180 MB with the 132 MB model and 134 MB with the 200 MB one, because the 132 MB model keeps an unpacked copy of its decoder.
- `--beam` takes a second look at words the model is unsure of, on about one clip in seven. It gains a little accuracy and costs about a quarter of the speed (about 280x on test-clean).
- Word timestamps work with the 8-bit model, within 10 ms of standard Nano's on 2,197 of 2,199 words. The 200 MB and 132 MB models don't have them yet.
- `--beam` works with standard Nano too: 1.79% on test-clean and 3.42% on test-other, a little better than Cohere's code.

### Build them

The 8-bit model comes from the same export as standard Nano, with two options:

```bash
.venv/bin/python tools/export.py --encoder-quant q8 --decoder-quant q4 --out ~/.cache/cohere-metal/nano-q8q4
COHERE_METAL_DIR=~/.cache/cohere-metal/nano-q8q4 .build/release/cohere-metal transcribe recording.m4a
```

From Swift, pass its folder: `Engine(folder: URL(fileURLWithPath: path))`. The Neural Engine export works from it too.

For the 200 MB model you need standard Nano first (see Quick start). Then:

```bash
.venv/bin/pip install -r tools/requirements.txt   # adds scipy, if your .venv is older
tools/build_compact.sh                            # writes ~/.cache/cohere-metal/nano-compact
.build/release/cohere-metal transcribe --compact ~/.cache/cohere-metal/nano-compact recording.m4a
```

The script downloads LibriSpeech dev-clean (337 MB) the first time and takes about a minute after that. It uses 160 of those clips to see how the encoder's inputs look on real speech. dev-clean shares no speakers with the test sets above. You can pass your own manifest of clips instead.

For the 132 MB model, build the 200 MB one first, then:

```bash
tools/build_tiny.sh                               # writes ~/.cache/cohere-metal/nano-tiny
.build/release/cohere-metal transcribe --compact ~/.cache/cohere-metal/nano-tiny recording.m4a
```

It calibrates on 800 clips, a third of them English and the rest spread over the 13 other languages, so it also downloads LibriSpeech dev-other (314 MB) and the start of FLEURS dev (roughly 500 MB). After that it takes 4 to 7 minutes. No test clip is among them. An earlier version used 400 English clips: it scored 3.78% on test-other, but 9.1% instead of 7.5% in the other languages.

`tools/build_tiny.sh 0` makes a 120 MB version, all at 2 bits, and `tools/build_tiny.sh all` a 175 MB one, all at 3 bits. With the earlier English clips they scored 2.12% and 1.88% on test-clean, and 4.07% and 3.50% on test-other.

From Swift, use `CompactEngine(folder:)` in place of `Engine()` for either. It has the same `transcribe` call, plus `transcribeBeam`.

### How the 200 MB model is made smaller

- **Encoder at 3 bits.** Each encoder weight matrix is rotated with a Walsh-Hadamard transform, which spreads out the few unusually large weights, then rounded to 3 bits in groups of 64. The rounding uses GPTQ, which makes up for each column's error in the columns still to come, guided by how the encoder's inputs look on real speech.
- **Unpacked on the fly.** Just before each matrix multiply, a kernel unpacks that matrix into a 12 MB scratch buffer small enough to stay in the chip's cache. The multiply then runs on the same fp16 tensor-op kernels as standard Nano.
- **Decoder at 4 bits.** Standard Nano already runs its decoder at 4 bits; here the 4-bit copy is the only one stored, and the output layer shares the token embedding's copy.

### How the 132 MB model is made smaller

- **2 bits a weight, 256 possible values.** Rounding to 2 bits normally leaves each weight 4 values to choose from. Here a weight's value is looked up with its own 2 bits plus those of the three weights above it in the matrix, so its neighbours' bits narrow down which 4 of 256 values it can take. The bits are chosen for a whole column at once, with a Viterbi search inside GPTQ. This is trellis-coded quantization, the idea behind [QTIP](https://arxiv.org/abs/2406.11235).
- **Still quick to unpack.** A weight only needs bits that are already in memory, never another weight's value, so the GPU can unpack every weight at the same time.
- **A third bit where it counts.** The all-2-bit model is run on speech next to the full one, to see which matrices would bring its next-word choices closest to the full model's for the fewest extra bytes. Those get 3 bits. The rest stay at 2.
- **The decoder too.** Its matrices and the token embedding are stored the same way, which takes them from 51 MB to about 28. The decoder multiplies by all its weights for every token, so looking them up each time was slow. Instead the engine unpacks them once, at load, into the 4-bit layout the 200 MB model uses, and runs the same kernels.

`tools/export_compact.py` can also write 2-bit and ternary (-1, 0, +1) encoders. They're smaller but noticeably less accurate: in our tests a ternary model was 121 MB and scored 2.6% on test-clean.

## Use it from Swift

```swift
// Package.swift
.package(url: "https://github.com/BradleyFarquharson/cohere-metal", branch: "main")
// target dependency: .product(name: "CohereMetal", package: "cohere-metal")

import CohereMetal

let engine = try Engine()                                   // loads ~/.cache/cohere-metal/nano
let (text, timing) = try engine.transcribe(samples)         // 16 kHz mono Float samples in [-1, 1)
let (raw, _) = try engine.transcribe(samples, mode: .verbatim)
```

An `Engine` handles one transcription at a time. Make one when your app starts and keep it.

`Engine` runs standard Nano, the 8-bit model and the 2.15B model; the 200 MB and 132 MB ones need `CompactEngine`. `SpeechModels.open` looks in a model's folder and picks the right one. Both are a `SpeechModel`, so code written for that works with every model:

```swift
let model = try SpeechModels.open(folder)                   // any model's folder
let (text, _) = try model.transcribe(samples, mode: .clean, language: "en")
```

The small models can't time words: asking them to throws `EngineError.unsupported`.

If you already have a guess at the words, `transcribe(_:mode:language:guess:)` takes it as token IDs and gives the same text sooner. The small models check 32 guessed tokens at a time instead of writing them one by one; the others ignore the guess. It returns the tokens, so that a read of a recording can be the guess for a later read of more of it, which is how [live typing](#live-typing) uses it.

The package builds for macOS 15 and iOS 18, so an app that still supports those can depend on it. There, `Engine()` throws `EngineError.needsMacOS26`, and the app can fall back to another engine.

For Swift Concurrency apps, `CohereTranscriber` wraps any of the models in an actor with serialized GPU access, automatic keep-warm while speaking, and explicit `unload()` / `load()` memory management:

```swift
let transcriber = try CohereTranscriber()
await transcriber.startKeepingWarm()                        // call while the person is speaking
let result = try await transcriber.transcribe(samples, language: "en")
await transcriber.stopKeepingWarm()
```

## Run it as a local server

`cohere-metal serve` loads the model once and keeps it on the GPU, so other programs on the Mac can send it audio over HTTP without paying the load time on every clip. It has no dependencies beyond the CLI itself.

```bash
.build/release/cohere-metal serve --port 8080 --language auto
curl -s http://127.0.0.1:8080/health
curl -s -X POST http://127.0.0.1:8080/v1/audio/transcriptions -F file=@recording.m4a
curl -s -X POST http://127.0.0.1:8080/v1/audio/transcriptions -F file=@recording.m4a -F language=de -F timestamps=true
curl -s -X POST http://127.0.0.1:8080/v1/audio/align -F file=@clip.wav -F text="Known transcript."
```

- **Endpoints.** `GET /health` names the model, chip and GPU profile. `POST /v1/warmup` wakes the GPU clocks after idle (see "Latency after idle"). `POST /v1/audio/transcriptions` takes a multipart `file` plus optional `language`, `mode` (`clean` or `verbatim`), `timestamps` and `confidence`; it answers with `text`, `timing_ms`, and `words` when asked. With `confidence=true` it adds `word_confidences` and `mean_confidence`, and a `confidence` to each of `words`: 0 to 1, how sure the model was, not a calibrated chance of being right. `POST /v1/audio/align` takes a `file` and its `text`.
- **Audio.** Anything macOS can decode, sent as a multipart file or as the raw request body. Raw 16 kHz mono PCM, as signed 16-bit little-endian samples, works with `Content-Type: audio/pcm`, and as 32-bit little-endian floats (a numpy `float32` array's bytes) with `Content-Type: audio/pcm-f32`; for a multipart file, add `?format=pcm16` or `?format=pcmf32` to the address. A request can hold up to 256 MiB: about 140 minutes of 16-bit samples, or 70 of floats.
- **Errors.** A failed request answers `{"error": ...}` with a status that says whose fault it was: `400` for a malformed request or audio that can't be decoded, `422` when the engine works but can't do the job as asked (a language the bundle wasn't exported with, word times from an export without the timestamp heads, a clip too long to align), and `500` when the engine or GPU failed.
- **Models.** Add `--compact <dir>` to serve the 200 MB or 132 MB model. Those answer `422` to requests for word times or confidence.
- **Scope.** It listens on 127.0.0.1 by default and handles one request at a time, the same as one `Engine`. It refuses requests that come from web pages, but it has no authentication, so only bind it to another address on a network you trust.

## Live typing

`LiveTranscription` puts the words into a text box while someone is still speaking, instead of all at once when they stop. Append sound as it arrives, call `update()` whenever you like, and make the edits it returns. `finish()` returns the last edits and the whole text.

```swift
let live = try LiveTranscription(model)                     // any model; .fix, or typing: .appendOnly
live.append(samples)                                        // 16 kHz mono, as the microphone gives it
for edit in try live.update() { box = edit.applied(to: box) }   // or select edit.offset..+delete and type edit.insert
let (edits, text) = try live.finish()
```

```bash
.build/release/cohere-metal live recording.m4a              # plays it at speaking speed and shows the box
.build/release/cohere-metal live --json recording.m4a       # the edits, with their times
.build/release/cohere-metal live --compact ~/.cache/cohere-metal/nano-tiny recording.m4a   # with a small model
```

Each `update()` reads the unfinished part again, and the model's newest words change from one read to the next. Most of that churn is commas and capitals: on 300 LibriSpeech dev clips, 1,427 of the 1,985 changes to a word that wasn't among the newest two were punctuation or case. So `LiveTyping` types a word only once it has come out the same for 0.3 s of speech, never types the newest word, and types a word's punctuation with the word after it. In `.fix` mode a typed word is put right once the reads agree on a different word for 0.7 s, but commas and capitals are left alone until a pause. A pause of a second ends a piece, which is read once more from start to end and made to match exactly. Edits are in place and only change what differs, in UTF-16 offsets so they line up with macOS's accessibility ranges. `.appendOnly` never takes anything back until the end, for boxes where the app can't check its text is still there.

Measured with `cohere-metal livebench` and `bench/live_score.py`: sound arrives 10 ms at a time, the words are read every 0.1 s of it, and each read's real GPU time on the M5 Pro is added to the clock. A word's delay is from the moment it ends in the audio, using the whole clip's word timestamps, until the last of its letters is in the box.

| 300 LibriSpeech test clips, 4–30 s (clean and other) | `.fix` | `.appendOnly` |
| --- | --- | --- |
| In the box after the word ends, median | 0.34 s | 0.36 s |
| 90% of words within | 0.68 s | 2.76 s |
| Typed words changed while speaking, per 100 words | 1.49 | 0 |
| Changed at a pause / at the end, per 100 words | 0 / 1.12 | 0.03 / 1.81 |
| Word error rate (whole clip at once: 1.77%) | 1.78% | 1.78% |

Without live typing every word waits for the end: a median 3.9 s after it was said on the dev clips. On 20 one-minute takes made from consecutive test clips with 0.3–1.2 s pauses between them, the median is 0.35 s, 90% are in within 0.90 s, and per 100 words 1.97 change while speaking, 1.17 at a pause and 0.18 at the end. Pieces are read without the words around them, which costs a little accuracy: 2.82% wrong words, against 2.67% reading 35 s at a time. Ending pieces at 0.6 s pauses was quicker (90% within 0.67 s) but less accurate (3.01% on the takes, 1.98% on the test clips); at 1.5 s, 2.58% but 5.19 changes per 100 words and 90% within 1.22 s.

The small models type just as promptly. On 80 test clips and 8 one-minute takes of the same kind, in `.fix` mode:

| | Standard Nano | 200 MB model | 132 MB model |
| --- | --- | --- | --- |
| In the box after the word ends, median / 90% within | 0.35 / 0.75 s | 0.34 / 0.72 s | 0.35 / 0.76 s |
| The same on the takes | 0.35 / 0.79 s | 0.35 / 0.78 s | 0.35 / 0.80 s |
| Word error rate live (whole clip at once) | 2.35% (2.20%) | 2.35% (2.25%) | 2.45% (2.30%) |

With them, each read is the guess for the next one, which changes nothing that is typed. Read back to back, a read takes about 12 ms instead of 16–19. At speaking pace, where the GPU slows down between reads, it takes about 16 ms instead of 21.

Chinese and Japanese, written without spaces between words, aren't supported yet.

## Word timestamps

The model times every word itself, at 10 ms resolution, with two small heads on the encoder: a CTC head that finds each word, and a boundary head that places its start and end. Both heads read the same encoder pass. Following Whisper Notes’ approach, the CTC head scores only the transcript’s distinct labels and the blank. Forced alignment already knows the labels. When transcribing, the engine saves the CTC input and scores it once the text is ready.

```bash
.build/release/cohere-metal transcribe --timestamps meeting.m4a   # JSON: {"text", "words": [{"text", "start", "end"}, ...]}
.build/release/cohere-metal transcribe --srt meeting.m4a          # or --vtt: subtitles from the word times
.build/release/cohere-metal align meeting.m4a "Known transcript." # forced alignment without running the decoder
```

```swift
let result = try engine.transcribe(samples, timestamps: true)
for word in result.words { print(word.text, word.start, word.end) }  // seconds from the start of the audio

// How sure the model was of each word, 0 to 1, with or without the times (not on the small models yet):
let scored = try engine.transcribe(samples, confidence: true)
for word in scored.wordConfidences where word.confidence < 0.6 { print("check:", word.text) }

// Or force-align an existing transcript directly (encoder + alignment heads only):
let aligned = try engine.align(samples, text: "Known transcript.", language: "en")
```

The times match Cohere's own code (transformers' `align_word_timestamps`), in fp32. On 52 LibriSpeech clips (2,198 words, from 2 s to 107 s, three of them long enough to be split into chunks), the engine's starts and ends differ from transformers' by **0.02 ms on average**: 4,366 of 4,372 land on the very same 10 ms frame, and the other six are one or two frames away. (The comparison pairs the words both transcripts share; 45 of the 52 transcripts are word for word the same, and the rest differ by a word or so, as fp16 and fp32 can.) The engine ports transformers' alignment step by step, and each step gives the Python's answers exactly: the heads' tokenizer on 157,368 words, torchaudio's forced alignment and the boundary placement on 2,000 random cases each, ties included. Words made only of punctuation get no time, as in transformers.

Timing every word costs **about 5% more time** (4 to 6% across five paired runs, each clip timed with and without in turn): 341x real time becomes 322x on LibriSpeech test-clean. The heads add about 2 ms of GPU time to a 35 s chunk (3%), and aligning the words takes about 0.4 ms of CPU per clip. With timestamps off the engine does no extra work, and the transcripts are identical either way (all 2,620 clips).

To reproduce: `bench/timestamps_ref.py` writes transformers' times for the test clips, `cohere-metal eval --manifest bench/data/ts-manifest.jsonl --out t.jsonl --timestamps` writes the engine's, `bench/timestamps_score.py` compares them, and `cohere-metal tsbench --manifest bench/data/manifest.jsonl` measures the cost.

With the [Neural Engine encoder](#the-neural-engine-encoder) on, a call that asks for timestamps encodes on the GPU, because the heads read two of the GPU encoder's layers.

The timestamps need a bundle exported by this version of `tools/export.py`, which adds the heads at the end of `weights.bin`. Older bundles still transcribe; asking them for timestamps says to export again.

## How it gets its speed

The model has two halves: an encoder that reads the whole clip at once, and a decoder that writes the text one token at a time.

- **Features on the GPU.** The mel spectrogram is computed by a kernel, so audio goes to the GPU once and stays there.
- **Encoder on the matrix units.** Multiplies across the whole sequence use Metal 4 tensor ops, which run on the GPU's matrix hardware. The bias, activation and residual add are done on the result while it is still in registers, so nothing makes an extra trip through memory. The encoder stays in fp16.
- **Decoder at 4 bits.** Generating each token means reading every decoder weight, so the decoder is limited by memory bandwidth. Its matrices are re-packed to 4-bit groups when the model loads, which reads 37% fewer bytes per token than int8 at the same accuracy. The matrix-vector kernels keep many loads in flight.
- **The CPU never holds up the GPU.** Decoder steps are queued well ahead. The next token is chosen on the GPU, and the position and end-of-text flag live there too. The CPU only checks between batches of steps whether the text has ended.
- **No copies.** The weights file is memory-mapped straight into one GPU buffer.
- **Exact folds at export.** BatchNorm folds into the convolution before it. Q, K and V become one matrix. The cross-attention keys and values absorb the encoder-to-decoder projection. Each of these is exact up to rounding.

`cohere-metal profile <audio>` shows GPU time per kernel.

### Latency after idle

Apple GPUs lower their clocks after a few seconds of idle. The first clip after a pause can take 47 to 180 ms instead of 15 ms (`cohere-metal idlebench`). For dictation, call `engine.keepWarm()` every 200 ms while the person is speaking. It runs the model on a second of silence (`transcribe` itself skips silent audio), which keeps the clocks up, so the real transcription is fast when they stop talking (19 to 24 ms in the same test).

## The Neural Engine encoder

The encoder can run on the Neural Engine instead of the GPU, through Core ML. The decoder stays on the GPU. This is opt-in, and the GPU stays the default, because on an M5 Pro the Neural Engine is a little slower:

- **Same accuracy.** On LibriSpeech test-clean it scores 1.83% against the GPU's 1.82%, and writes the same text on 2,561 of the 2,620 clips. The rest are close calls between two words that tip the other way.
- **About 20% slower overall.** LibriSpeech runs at about 80% of the GPU's speed, and a 10-second clip takes about 32 ms instead of 25 ms.
- **The same or a little faster on long recordings.** Audio over 35 s is cut into chunks, and the Neural Engine encodes the next chunk while the GPU decodes this one. An 87-second recording takes about 160 ms instead of 170 ms.
- **Less power.** The GPU and Neural Engine together used about 25% less energy per hour of audio. That's small in absolute terms: about 0.05 Wh per hour of audio either way.
- **A slow first start.** The first time a Mac loads the model, macOS compiles it for the Neural Engine, which takes a few minutes (3 to 6 in our tests). The GPU encoder transcribes in the meantime, so nothing waits. macOS keeps the compiled model, and later starts take a few seconds, but it may drop it when memory runs short.

Export the Core ML model once, after the main export. It takes about 17 minutes on an M5 Pro and writes 730 MB to `~/.cache/cohere-metal/nano` (a 366 MB package and the 367 MB compiled copy the engine reads). It needs coremltools 9.0, on top of the main export's requirements.

```bash
.venv/bin/pip install -r tools/requirements-coreml.txt
.venv/bin/python tools/export_coreml.py
```

Then turn it on with `COHERE_METAL_ENCODER=ane` in the CLI, or from Swift:

```swift
let engine = try Engine(encoder: .neuralEngine)   // loads encoder.mlmodelc in the background
try engine.waitForNeuralEngine()                  // optional: block until it's ready (clips use the GPU until then)
```

## Checking it's the same model

`tools/reference.py check <wav>` runs a plain fp32 PyTorch forward pass over the exported weights and compares its tokens with Cohere's own implementation. The LibriSpeech table above compares the finished engine with Cohere's code on 2,620 clips.

Hub exports record the source repository and commit, independently of `--model-name`. For a loose local checkpoint or an older bundle without a recorded Hub commit, use `tools/reference.py check --model-dir /path/to/original/checkpoint clip.wav`; the checker won't substitute the latest Hub weights.

## A quirk in the released weights

One row of the CTC head that times words (`aux_ctc.heads.8`, the row for the Greek word piece "διαίτε", id 8834) is about four times larger than the rest: its length is 506, where the median row is 121 and the next largest 152. It wins every frame. On 40 test-clean clips it was the top choice in all 3,470 frames, ahead of the next token by 635 logits on average. Word times still come out right, because forced alignment only compares the tokens in the transcript, and this row lowers all of them by the same amount. But anyone reading the head's own predictions, without a transcript, gets "διαίτε" everywhere. The engine leaves the row as released, so its times match transformers'.

## Limits

- **Languages.** The export builds prompts for all 14 of the model's languages and `auto` (`--language de`, or `language: "de"` in Swift). Accuracy is measured most thoroughly on English; the other 13 have 100 clips each (see Accuracy). Word timestamps split words at spaces; Chinese and Japanese are timed token by token (a character or a few), as in transformers, which leaves out the characters outside the model's vocabulary (such as 馆 and 塔) where this engine times them too.
- **Forced alignment length.** `Engine.align` aligns single clips up to 35 s directly (longer recordings should be split first).
- **No true streaming.** The model reads whole clips. [Live typing](#live-typing) gets live text by reading the unfinished part again as it grows.
- **Measured on an M5 Pro.** Every number in this README comes from one M5 Pro. The encoder's tile sizes are tuned separately for M3 and M4 chips and for M5 chips, each with a small-GPU and a large-GPU table; contributors measured them on an M3 Ultra, M4 Pro, M5 Pro, M5 Max and M5 Ultra. `COHERE_METAL_PROFILE=apple9-compact` (or `apple9-wide`, `apple10-compact`, `apple10-wide`) overrides the detected one.
- **iPhone and iPad.** The package builds for iOS and iPadOS 26, and a contributor ran it on an iPhone with an A20 Pro. It hasn't been tested on other devices.

## Layout

```
Sources/CohereMetal/    SpeechModel.swift (what every model can do) and Chunks.swift (long recordings, silence, retries);
                        the engine: Engine.swift (the passes), Kernels.metal (its GPU kernels), Model.swift (weights);
                        word timestamps in AlignmentHeads.swift + Alignment.metal (GPU) and WordTimes.swift (CPU);
                        live typing in LiveTranscription.swift (pieces, reads) and LiveTyping.swift (what to type);
                        checking guesses in CompactEngine+Draft.swift + Draft.metal (small models)
Sources/cohere-metal/   the CLI; Server.swift is `cohere-metal serve`
tools/export.py         Hugging Face model -> weights.bin + index.json + vocab.json + alignment.json
tools/reference.py      fp32 PyTorch reference over the exported weights
tools/export_coreml.py  the optional Neural Engine encoder -> encoder.mlmodelc (see "The Neural Engine encoder")
tools/build_compact.sh  the 200 MB model (see "Smaller models"): calibrate, then tools/export_compact.py;
                        it runs in CompactEngine.swift + Compact.metal
tools/build_tiny.sh     the 132 MB model: trellis.py + trellis.c (coding), trellis_decoder_stats.py and trellis_mix.py
                        (what to spend bits on), export_trellis.py (packing), fleurs.py (speech in 13 languages)
bench/                  LibriSpeech download, runners and scoring
```

## License

The code is under the MIT License. The model weights are Cohere's, under Apache 2.0. See the [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).

If you use cohere-metal in your app, keep the [MIT license](LICENSE) with it, and please credit Bradley Farquharson with a link to [this repo](https://github.com/BradleyFarquharson/cohere-metal).
