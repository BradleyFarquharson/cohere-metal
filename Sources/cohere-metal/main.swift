import AVFoundation
import CohereMetal
import Foundation

let usage = """
cohere-metal: Cohere Transcribe 2.0 and Nano on the Mac's GPU.

  cohere-metal transcribe [--language <code>|auto] [--verbatim] [--timing] [--timestamps | --srt | --vtt] [--compact <dir>] [--beam] <audio>...
      Prints the transcript of each file (any format macOS can read: wav, m4a, mp3, flac, ...).
      --language selects any of the 14 Cohere languages (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh) or auto (default: en).
      --verbatim keeps fillers and false starts; the default is clean text.
      --timestamps prints JSON instead: {"text", "words": [{"text", "start", "end"}, ...]}, times in seconds.
      --srt and --vtt print subtitles made from the word times.
      --compact runs the 200 MB model made by tools/build_compact.sh (no word times yet). $COHERE_METAL_COMPACT does the same.
      --beam takes a second look at uncertain words: a little more accurate, slower on hard clips (no word times yet).
  cohere-metal align [--language <code>] [--timing] [--srt | --vtt] [--] <audio> <text>
      Force-aligns an existing transcript to an audio clip (<= 35 s) without running the decoder.
      The text may start with a dash ("- Hello there."); after -- nothing is read as an option.
  cohere-metal serve [--host 127.0.0.1] [--port 8080] [--language <code>|auto] [--verbatim]
      Keeps the model loaded and answers HTTP requests on this Mac (see "Run it as a local server" in the README):
      GET /health, POST /v1/warmup, POST /v1/audio/transcriptions, POST /v1/audio/align.
  cohere-metal eval --manifest m.jsonl --out r.jsonl [--language <code>|auto] [--verbatim] [--timestamps | --beam] [--compact <dir>]
      Transcribes every clip in a manifest ({"id", "wav"} per line) and writes {"id", "hyp", "proc_s"} per line,
      plus r.jsonl.meta.json. Used by bench/librispeech.sh. --timestamps adds "words": [[text, start, end], ...].
  cohere-metal live [--append] [--json] <audio>
      Plays the audio as if it were being spoken and types the words as they come (see "Live typing" in the README).
      --json prints each edit to the text box instead: {"t", "offset", "delete", "insert"}, counted in UTF-16 units.
  cohere-metal livebench --manifest m.jsonl --out r.jsonl [--append]
      The same for every clip in a manifest, at speaking speed, with each edit's time; bench/live_score.py scores it.
  cohere-metal bench <audio> [n] [--compact <dir>]   times n runs of one file (default 20); --timestamps times them with word times
  cohere-metal membench <audio> [--timestamps | --compact <dir>]    memory after loading and after one transcription
  cohere-metal profile <audio>         GPU time per kernel (one compute pass each, so slower than a real run)
  cohere-metal tsbench --manifest m.jsonl   time with and without --timestamps, clip by clip, alternating
  cohere-metal calibrate --manifest m.jsonl --out <dir> [--limit 160]
      Records how the encoder's inputs look on real speech, for tools/export_compact.py. Used by tools/build_compact.sh.

Developer probes: gemmbench, gemvbench, stepbench [cfg...], idlebench <audio> [gap s] [n] (see main.swift).
The model is read from ~/.cache/cohere-metal/nano, or $COHERE_METAL_DIR (make it with tools/export.py).
COHERE_METAL_ENCODER=ane runs the encoder on the Neural Engine (make encoder.mlmodelc with tools/export_coreml.py).
It loads in the background; transcribe uses the GPU encoder until then, and the other commands wait for it.
"""

/// Reads any audio file macOS can decode as 16 kHz mono float samples.
func readAudio(_ path: String) throws -> [Float] {
    try AudioLoader.load16kMono(path: path)
}

func option(_ name: String, in args: [String]) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}

/// The `align` command's arguments (everything after the word "align"): its options, then the audio path and the
/// transcript. Only align's own flags are options, so transcript text that starts with a dash stays text, and
/// nothing after `--` is an option. Returns nil when the audio path or the text is missing, or when something that
/// looks like an option comes before the audio path.
func parseAlignArguments(_ args: [String])
    -> (audio: String, text: String, language: String?, timing: Bool, subtitles: String?)? {
    var positional: [String] = []
    var language: String?, timing = false, subtitles: String?
    var optionsEnded = false
    var idx = 0
    while idx < args.count {
        let a = args[idx]
        idx += 1
        if !optionsEnded {
            switch a {
            case "--": optionsEnded = true; continue
            case "--language", "-l":
                guard idx < args.count else { return nil }
                language = args[idx].lowercased(); idx += 1; continue
            case "--timing": timing = true; continue
            case "--srt", "--vtt": if subtitles != "srt" { subtitles = String(a.dropFirst(2)) }; continue
            default: if positional.isEmpty && a.hasPrefix("-") { return nil }  // an unknown option, not an audio path
            }
        }
        positional.append(a)
    }
    guard positional.count >= 2 else { return nil }
    return (positional[0], positional.dropFirst().joined(separator: " "), language, timing, subtitles)
}

func chipName() -> String {
    var size = 0
    sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
    var buf = [CChar](repeating: 0, count: max(size, 1))
    sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0)
    return String(cString: buf)
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write((message + "\n").data(using: .utf8)!)
    exit(2)
}

let args = Array(CommandLine.arguments.dropFirst())
let mode: Engine.Mode = args.contains("--verbatim") ? .verbatim : .clean
let language: String = (option("--language", in: args) ?? option("-l", in: args) ?? "en").lowercased()
let subtitles = args.contains("--srt") ? "srt" : args.contains("--vtt") ? "vtt" : nil
let timestamps = args.contains("--timestamps") || subtitles != nil
// COHERE_METAL_INT4: decoder roles kept at 4 bits ("all", the default; "none" for an all-int8 decoder; or a comma list
// of Engine.Role names). It applies to decoder matrices the bundle stores as fp16; a bundle exported with them already
// quantized runs them as stored (see Engine.int4Roles).
let int4: Set<Engine.Role> = {
    let v = ProcessInfo.processInfo.environment["COHERE_METAL_INT4"] ?? "all"
    if v == "all" { return Set(Engine.Role.allCases) }
    return Set(v.split(separator: ",").compactMap { Engine.Role(rawValue: String($0)) })
}()

// COHERE_METAL_ENCODER: "gpu" (the default) or "ane", the encoder through Core ML on the Neural Engine.
let encoderBackend: Engine.EncoderBackend = {
    let v = ProcessInfo.processInfo.environment["COHERE_METAL_ENCODER"] ?? "gpu"
    guard let b = Engine.EncoderBackend(rawValue: v) else { fail("COHERE_METAL_ENCODER must be gpu or ane, not \(v)") }
    return b
}()

/// The engine with its Neural Engine encoder (if any) loaded, so timings measure that path. Prints the load times;
/// `load` is the engine's, `ready` until the Neural Engine encoder has loaded too.
func loadedEngine() throws -> (engine: Engine, load: Double, ready: Double) {
    let t0 = Date()
    let engine = try Engine(int4: int4, encoder: encoderBackend)
    if let s = option("--skip-enc", in: args) {
        engine.skipEncLayers = Set(s.split(separator: ",").compactMap { Int($0) })
    }
    if let s = option("--skip-dec", in: args) {
        engine.skipDecLayers = Set(s.split(separator: ",").compactMap { Int($0) })
    }
    let load = Date().timeIntervalSince(t0)
    print(String(format: "model loaded in %.2f s", load))
    try engine.waitForNeuralEngine()
    let ready = Date().timeIntervalSince(t0)
    if encoderBackend == .neuralEngine { print(String(format: "Neural Engine encoder ready after %.2f s", ready)) }
    return (engine, load, ready)
}

do {
    if (args.first == "eval" || args.first == "transcribe") && args.contains("--beam") && timestamps {
        fail("--beam does not give word times yet; leave out --beam or --timestamps")
    }
    switch args.first {
    case "transcribe":
        var files: [String] = []
        var idx = 1
        while idx < args.count {
            let a = args[idx]
            if ["--language", "-l", "--compact", "--skip-enc", "--skip-dec"].contains(a) {
                idx += 2
                continue
            }
            if !a.hasPrefix("-") { files.append(a) }
            idx += 1
        }
        if files.isEmpty { fail(usage) }
        if let compactDir = option("--compact", in: args) ?? ProcessInfo.processInfo.environment["COHERE_METAL_COMPACT"] {
            if timestamps { fail("--timestamps, --srt and --vtt need the standard Nano bundle; leave out --compact") }
            let ce = try CompactEngine(folder: URL(fileURLWithPath: compactDir, isDirectory: true))
            for path in files {
                let audio = try readAudio(path)
                let start = Date()
                let text = args.contains("--beam")
                    ? try ce.transcribeBeam(audio, mode: mode, language: language).text
                    : try ce.transcribe(audio, mode: mode, language: language).text
                print(files.count > 1 ? "\(path): \(text)" : text)
                if args.contains("--timing") {
                    fail0(String(format: "  %.1f s of audio in %.1f ms", Double(audio.count) / 16000,
                                 Date().timeIntervalSince(start) * 1000))
                }
            }
            break
        }
        let engine = try Engine(int4: int4, encoder: encoderBackend)
    if let s = option("--skip-enc", in: args) {
        engine.skipEncLayers = Set(s.split(separator: ",").compactMap { Int($0) })
    }
    if let s = option("--skip-dec", in: args) {
        engine.skipDecLayers = Set(s.split(separator: ",").compactMap { Int($0) })
    }
        for path in files {
            let audio = try readAudio(path)
            if args.contains("--beam") {
                let start = Date()
                let text = try engine.transcribeBeam(audio, mode: mode, language: language).text
                print(files.count > 1 ? "\(path): \(text)" : text)
                if args.contains("--timing") {
                    fail0(String(format: "  %.1f s of audio in %.1f ms", Double(audio.count) / 16000,
                                 Date().timeIntervalSince(start) * 1000))
                }
                continue
            }
            let result = try engine.transcribe(audio, mode: mode, language: language, timestamps: timestamps)
            let t = result.timing
            if let subtitles {
                print(Subtitles.render(result.words, format: subtitles), terminator: "")
            } else if timestamps {
                var json: [String: Any] = ["text": result.text,
                                           "words": result.words.map { ["text": $0.text, "start": $0.start, "end": $0.end] }]
                if files.count > 1 { json["file"] = path }
                if let error = result.alignmentError { json["alignment_error"] = error }
                let data = try JSONSerialization.data(withJSONObject: json, options: files.count > 1 ? [.sortedKeys] : [.prettyPrinted, .sortedKeys])
                print(String(decoding: data, as: UTF8.self))
            } else {
                print(files.count > 1 ? "\(path): \(result.text)" : result.text)
            }
            if args.contains("--timing") {
                fail0(String(format: "  %.1f s of audio in %.1f ms (encoder GPU %.1f, decoder %.1f; %d tokens)",
                             Double(audio.count) / 16000, (t.total + result.alignSeconds) * 1000, t.encoder * 1000,
                             t.decoder * 1000, t.tokens) + (timestamps ? String(format: "; aligning words %.2f ms", result.alignSeconds * 1000) : ""))
            }
        }

    case "align":
        // align reads its own options: the global ones above scan every argument, transcript text included.
        guard let parsed = parseAlignArguments(Array(args.dropFirst())) else { fail(usage) }
        let transcriptText = parsed.text, subtitles = parsed.subtitles
        let engine = try Engine(int4: int4, encoder: encoderBackend)
        let audio = try readAudio(parsed.audio)
        let aligned = try engine.align(audio, text: transcriptText, language: parsed.language ?? "en")
        if let subtitles {
            print(Subtitles.render(aligned.words, format: subtitles), terminator: "")
        } else {
            var json: [String: Any] = [
                "text": transcriptText,
                "words": aligned.words.map { ["text": $0.text, "start": $0.start, "end": $0.end] },
            ]
            if let error = aligned.alignmentError { json["alignment_error"] = error }
            let data = try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            print(String(decoding: data, as: UTF8.self))
        }
        if parsed.timing {
            // Wall-clock, like transcribe --timing: the encoder + heads pass from the first command encoded to the
            // GPU finishing, then matching the words on the CPU.
            let t = aligned.timing
            fail0(String(format: "  %.1f s of audio aligned in %.2f ms (encoder + heads %.2f ms, %.2f ms of it encoding commands; matching words %.2f ms)",
                         Double(audio.count) / 16000, (t.total + aligned.alignSeconds) * 1000,
                         t.encoder * 1000, t.cpuEncode * 1000, aligned.alignSeconds * 1000))
        }

    case "serve":
        let host = option("--host", in: args) ?? "127.0.0.1"
        let portText = option("--port", in: args) ?? "8080"
        guard let port = UInt16(portText) else { fail("invalid --port: \(portText)") }
        let engine = try loadedEngine().engine
        try HTTPServer.run(engine: engine, host: host, port: port, defaultLanguage: language, defaultMode: mode)

    case "bench":
        guard args.count > 1 else { fail(usage) }
        if let compactDir = option("--compact", in: args) ?? ProcessInfo.processInfo.environment["COHERE_METAL_COMPACT"] {
            let t0 = Date()
            let ce = try CompactEngine(folder: URL(fileURLWithPath: compactDir, isDirectory: true))
            print(String(format: "compact model loaded in %.3f s (weights %.2f MiB, Metal GPU %.1f MiB)",
                         Date().timeIntervalSince(t0), Double(ce.weightsBytes) / 1048576.0, Double(ce.device.currentAllocatedSize) / 1048576.0))
            let audio = try readAudio(args[1])
            let n = args.count > 2 ? Int(args[2]) ?? 15 : 15
            _ = try ce.transcribe(audio, mode: mode, language: language)
            var totals: [Double] = []; var last = Engine.Timing()
            for _ in 0..<n {
                let (_, t) = try ce.transcribe(audio, mode: mode, language: language)
                totals.append(t.total); last = t
            }
            totals.sort()
            print(String(format: "%.1f s of audio [compact]: p50 %.2f ms, min %.2f ms (encoder %.2f, decoder %.2f; %d tokens, %d steps)",
                         Double(audio.count) / 16000, totals[n / 2] * 1000, totals[0] * 1000, last.encoder * 1000,
                         last.decoder * 1000, last.tokens, last.steps))
            break
        }
        let engine = try loadedEngine().engine
        let audio = try readAudio(args[1])
        let n = args.count > 2 ? Int(args[2]) ?? 20 : 20
        _ = try engine.transcribe(audio, timestamps: timestamps)
        var totals: [Double] = []
        var last = Engine.Timing()
        for _ in 0..<n {
            let result = try engine.transcribe(audio, timestamps: timestamps)
            totals.append(result.timing.total + result.alignSeconds)
            last = result.timing
        }
        totals.sort()
        print(String(format: "%.1f s of audio: p50 %.2f ms, min %.2f ms (encoder %.2f, decoder %.2f; %d tokens, %d steps)",
                     Double(audio.count) / 16000, totals[n / 2] * 1000, totals[0] * 1000, last.encoder * 1000,
                     last.decoder * 1000, last.tokens, last.steps))

    case "eval":
        guard let manifest = option("--manifest", in: args), let outPath = option("--out", in: args) else { fail(usage) }
        if let compactDir = option("--compact", in: args) ?? ProcessInfo.processInfo.environment["COHERE_METAL_COMPACT"] {
            let t0 = Date()
            let ce = try CompactEngine(folder: URL(fileURLWithPath: compactDir, isDirectory: true))
            if let s = option("--skip-enc", in: args) {
                ce.skipEncLayers = Set(s.split(separator: ",").compactMap { Int($0) })
            }
            let loadS = Date().timeIntervalSince(t0)
            print(String(format: "compact model loaded in %.3f s (weights %.2f MiB, Metal GPU %.1f MiB)",
                         loadS, Double(ce.weightsBytes) / 1048576.0, Double(ce.device.currentAllocatedSize) / 1048576.0))
            let clips = try String(contentsOfFile: manifest, encoding: .utf8).split(separator: "\n").compactMap {
                try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]
            }
            let useBeamC = args.contains("--beam")
            let beamTauC = Float(option("--tau", in: args) ?? "0.5") ?? 0.5
            let beamAlphaC = Double(option("--alpha", in: args) ?? "0.8") ?? 0.8
            let beamWidthC = Int(option("--beam-width", in: args) ?? "4") ?? 4
            if let first = clips.first, let wav = first["wav"] as? String {
                if useBeamC {
                    _ = try? ce.transcribeBeam(try readAudio(wav), mode: mode, language: language,
                                               beamWidth: beamWidthC, marginTau: beamTauC, lengthAlpha: beamAlphaC)
                } else {
                    _ = try? ce.transcribe(try readAudio(wav), mode: mode, language: language)
                }
            }
            FileManager.default.createFile(atPath: outPath, contents: nil)
            let out = try FileHandle(forWritingTo: URL(fileURLWithPath: outPath))
            var failed = 0, beamTriggered = 0; var audioS = 0.0, procS = 0.0
            for (n, clip) in clips.enumerated() {
                let id = clip["id"] as? String ?? ""
                let clipLang = (option("--language", in: args) != nil || option("-l", in: args) != nil)
                    ? language : ((clip["lang"] as? String)?.lowercased() ?? language)
                var row: [String: Any] = ["id": id, "lang": clipLang]
                do {
                    let audio = try readAudio(clip["wav"] as? String ?? "")
                    let start = DispatchTime.now().uptimeNanoseconds
                    let txt: String
                    if useBeamC {
                        let br = try ce.transcribeBeam(audio, mode: mode, language: clipLang,
                                                       beamWidth: beamWidthC, marginTau: beamTauC, lengthAlpha: beamAlphaC)
                        txt = br.text
                        if br.didBeam { beamTriggered += 1 }
                    } else {
                        txt = try ce.transcribe(audio, mode: mode, language: clipLang).text
                    }
                    let s = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
                    row["hyp"] = txt; row["proc_s"] = s; row["dur"] = Double(audio.count) / 16000
                    audioS += Double(audio.count) / 16000; procS += s
                } catch { failed += 1; row["error"] = String(describing: error) }
                out.write(try JSONSerialization.data(withJSONObject: row))
                out.write("\n".data(using: .utf8)!)
                if (n + 1) % 100 == 0 || n + 1 == clips.count { print("\(n + 1)/\(clips.count) done") }
            }
            try out.close()
            let meta: [String: Any] = [
                "engine": useBeamC ? "cohere-metal-compact-beam" : "cohere-metal-compact", "weights_bytes": ce.weightsBytes,
                "metal_gpu_bytes": ce.device.currentAllocatedSize, "load_s": loadS,
                "clips": clips.count, "failed": failed, "beam_triggered": beamTriggered,
                "audio_s": audioS, "proc_s": procS, "chip": chipName(),
            ]
            try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: outPath + ".meta.json"))
            print(String(format: "%.0f s of audio in %.1f s: %.0fx real time (Metal GPU %.1f MiB%@)",
                         audioS, procS, audioS / max(procS, 1e-9), Double(ce.device.currentAllocatedSize) / 1048576.0,
                         useBeamC ? ", beam \(beamTriggered)/\(clips.count)" : ""))
            break
        }
        let (engine, loadS, readyS) = try loadedEngine()
        let clips = try String(contentsOfFile: manifest, encoding: .utf8).split(separator: "\n").compactMap {
            try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]
        }
        let useBeam = args.contains("--beam")
        let beamTau = Float(option("--tau", in: args) ?? "0.5") ?? 0.5
        let beamAlpha = Double(option("--alpha", in: args) ?? "0.8") ?? 0.8
        let beamWidth = Int(option("--beam-width", in: args) ?? "4") ?? 4
        if let first = clips.first, let wav = first["wav"] as? String {  // warm-up
            if useBeam {
                _ = try? engine.transcribeBeam(try readAudio(wav), mode: mode, language: language,
                                               beamWidth: beamWidth, marginTau: beamTau, lengthAlpha: beamAlpha)
            } else {
                _ = try? engine.transcribe(try readAudio(wav), mode: mode, language: language, timestamps: timestamps)
            }
        }
        FileManager.default.createFile(atPath: outPath, contents: nil)
        let out = try FileHandle(forWritingTo: URL(fileURLWithPath: outPath))
        var failed = 0
        var audioS = 0.0, procS = 0.0
        var beamedCount = 0
        for (n, clip) in clips.enumerated() {
            let id = clip["id"] as? String ?? ""
            let clipLang = (option("--language", in: args) != nil || option("-l", in: args) != nil)
                ? language : ((clip["lang"] as? String)?.lowercased() ?? language)
            var row: [String: Any] = ["id": id, "lang": clipLang]
            do {
                let audio = try readAudio(clip["wav"] as? String ?? "")
                let start = DispatchTime.now().uptimeNanoseconds
                if useBeam {
                    let res = try engine.transcribeBeam(audio, mode: mode, language: clipLang,
                                                        beamWidth: beamWidth, marginTau: beamTau, lengthAlpha: beamAlpha)
                    let s = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
                    row["hyp"] = res.text
                    row["did_beam"] = res.didBeam
                    if res.didBeam { beamedCount += 1 }
                    row["proc_s"] = s
                    row["dur"] = Double(audio.count) / 16000
                    audioS += Double(audio.count) / 16000
                    procS += s
                } else {
                    let result = try engine.transcribe(audio, mode: mode, language: clipLang, timestamps: timestamps)
                    let s = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
                    row["hyp"] = result.text
                    if timestamps {
                        row["words"] = result.words.map { [$0.text, $0.start, $0.end] as [Any] }
                        if let error = result.alignmentError { row["alignment_error"] = error }
                    }
                    row["proc_s"] = s
                    row["dur"] = Double(audio.count) / 16000
                    audioS += Double(audio.count) / 16000
                    procS += s
                }
            } catch {
                failed += 1
                row["error"] = String(describing: error)
            }
            out.write(try JSONSerialization.data(withJSONObject: row))
            out.write("\n".data(using: .utf8)!)
            if (n + 1) % 100 == 0 || n + 1 == clips.count {
                print("\(n + 1)/\(clips.count) done" + (useBeam ? " (beamed \(beamedCount))" : ""))
            }
        }
        try out.close()
        let meta: [String: Any] = [
            "engine": "cohere-metal", "model": engine.model.config.model, "mode": mode.rawValue, "language": language, "timestamps": timestamps,
            "encoder": encoderBackend.rawValue,
            // what ran, not what COHERE_METAL_INT4 asked for: a bundle with quantized weights runs them as stored
            "int4": engine.int4Roles.count == Engine.Role.allCases.count ? "all"
                : engine.int4Roles.isEmpty ? "none" : engine.int4Roles.map(\.rawValue).sorted().joined(separator: ","),
            "encoder_weights": engine.encoderWeights,
            "load_s": loadS, "ready_s": readyS, "clips": clips.count, "failed": failed, "audio_s": audioS, "proc_s": procS,
            "chip": chipName(), "macos": ProcessInfo.processInfo.operatingSystemVersionString,
            "timing": "wall clock around Engine.transcribe on 16 kHz samples in memory (features + GPU + detokenize)",
        ]
        try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: outPath + ".meta.json"))
        print(String(format: "%.0f s of audio in %.1f s: %.0fx real time", audioS, procS, audioS / max(procS, 1e-9)))

    case "profile":
        guard args.count > 1 else { fail(usage) }
        let engine = try loadedEngine().engine
        let audio = try readAudio(args[1])
        _ = try engine.transcribe(audio, timestamps: timestamps)
        _ = try engine.transcribe(audio, timestamps: timestamps)
        guard let profiler = Profiler(device: engine.device) else { fail("no GPU timestamps on this device") }
        engine.profiler = profiler
        let t = try engine.transcribe(audio, timestamps: timestamps).timing
        let rows = profiler.report()
        let total = rows.reduce(0) { $0 + $1.1 }
        print(String(format: "%.1f s audio, %d tokens: GPU busy %.2f ms (profiled run, wall %.2f ms)", Double(audio.count) / 16000, t.tokens,
                     total / 1000, t.total * 1000))
        for (name, us, n) in rows.prefix(30) {
            print(String(format: "  %-34@ %8.1f µs  %5.1f%%  x%d", name as NSString, us, us / total * 100, n))
        }

    case "tsbench":
        // tsbench --manifest m.jsonl: what word timestamps cost. Each clip runs without and with them back to back, the
        // order alternating, so drift in the GPU's clocks or in other load falls on both alike.
        guard let manifest = option("--manifest", in: args) else { fail(usage) }
        let engine = try Engine(int4: int4)
        let clips = try String(contentsOfFile: manifest, encoding: .utf8).split(separator: "\n").compactMap {
            (try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any])?["wav"] as? String
        }
        _ = try engine.transcribe(try readAudio(clips[0]), mode: mode, timestamps: true)  // warm-up, and the heads made
        var off = 0.0, on = 0.0, align = 0.0, audioS = 0.0
        func timed(_ audio: [Float], _ ts: Bool) throws -> Double {
            let start = DispatchTime.now().uptimeNanoseconds
            let result = try engine.transcribe(audio, mode: mode, timestamps: ts)
            if ts { align += result.alignSeconds }
            return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
        }
        for (n, wav) in clips.enumerated() {
            let audio = try readAudio(wav)
            audioS += Double(audio.count) / 16000
            if n % 2 == 0 { off += try timed(audio, false); on += try timed(audio, true) }
            else { on += try timed(audio, true); off += try timed(audio, false) }
        }
        print(String(format: "%d clips, %.0f s of audio: without timestamps %.0fx real time (%.2f s), with %.0fx (%.2f s, of which "
                     + "%.2f s aligning on the CPU): %+.1f%% time", clips.count, audioS, audioS / off, off, audioS / on, on, align,
                     (on / off - 1) * 100))

    case "gemmbench":
        // Checks and times the sequence matrix multiply (encoder) for each tile and shape.
        // Pass "quick" for representative shapes, "q8" to benchmark native Metal 4 int8 encoder GEMM.
        let gpu = try GPU()
        if args.dropFirst().contains("residual") {
            // gemmbench residual: the tiles that add an output element twice under the residual epilogue on this GPU.
            // None of them may serve a residual multiply (GemmProbe.residualAddsOnce, Engine.gemmTile).
            for q8 in [false, true] {
                let tiles = q8 ? GemmProbe.q8Tiles : GemmProbe.tiles
                let bad = try tiles.filter { try !GemmProbe.residualAddsOnce(gpu: gpu, tile: $0, q8: q8) }
                print("\(gpu.device.name), \(q8 ? "int8" : "fp16") weights: "
                      + (bad.isEmpty ? "every tile adds once" : "add twice: " + bad.map { "\($0.0)x\($0.1)/\($0.2)" }.joined(separator: " ")))
            }
            break
        }
        let quick = args.dropFirst().contains("quick")
        let q8 = args.dropFirst().contains("q8")
        if !q8 {
            let m256 = quick ? [608, 4600] : [608, 1200, 4600]
            for M in m256 {
                try GemmProbe.run(gpu: gpu, M: M, N: 256, K: 256, epi: 3)
            }
        }
        let mEnc = quick ? [38, 75, 269] : [38, 65, 75, 138, 269, 397]
        let shapes: [(Int, Int, Int32)] = q8
            ? [(2304, 768, 1), (768, 2304, 4), (2304, 768, 0), (768, 768, 2), (768, 768, 4), (768, 768, 5)]
            : quick
                ? [(768, 4096, 5), (2304, 768, 1), (768, 2304, 4), (2304, 768, 0), (768, 768, 2), (768, 768, 4), (8192, 768, 0)]
                : [(768, 4096, 5), (2304, 768, 1), (768, 2304, 4), (2304, 768, 0), (768, 768, 2), (768, 768, 4), (768, 768, 5), (2048, 768, 0), (8192, 768, 0)]
        for M in mEnc {
            for (N, K, epi) in shapes {
                try GemmProbe.run(gpu: gpu, M: M, N: N, K: K, epi: epi, q8: q8)
            }
        }

    case "gemvbench":
        // Times the int8 matrix-vector kernel (decoder) for each rows-per-simdgroup.
        let gpu = try GPU()
        for (N, K, paired) in [(1024, 1024, false), (2048, 1024, false), (3072, 1024, true), (1024, 3072, false), (16384, 1024, false), (32768, 1024, false), (98304, 1024, false)] {
            try GemvProbe.run(gpu: gpu, N: N, K: K, paired: paired)
        }

    case "stepbench":
        // stepbench [config...]: GPU time per decoder step. Each config is "<int4 roles, all or none>/<role=rows,...>";
        // rounds are interleaved and the best kept.
        let configs = args.count > 1 ? Array(args.dropFirst()) : ["none/", "all/"]
        let engines = try configs.map { c -> Engine in
            let parts = c.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
            let four: Set<Engine.Role> = parts[0] == "all" ? Set(Engine.Role.allCases)
                : Set(parts[0].split(separator: ",").compactMap { Engine.Role(rawValue: String($0)) })
            var rows: [Engine.Role: Int] = [:]
            for kv in (parts.count > 1 ? parts[1] : "").split(separator: ",") {
                let p = kv.split(separator: "=")
                if p.count == 2, let r = Engine.Role(rawValue: String(p[0])), let n = Int(p[1]) { rows[r] = n }
            }
            return try Engine(int4: four, rows: rows)
        }
        var best = [Double](repeating: .infinity, count: engines.count), idle = best
        for _ in 0..<8 {
            for (i, e) in engines.enumerated() {
                best[i] = min(best[i], try e.stepCost(steps: 60, S: 138, idle: false))
                idle[i] = min(idle[i], try e.stepCost(steps: 60, S: 138, idle: true))
            }
        }
        for (i, c) in configs.enumerated() {
            print(String(format: "%-40@ step %.1f µs (idle %.1f µs)", c as NSString, best[i] * 1000, idle[i] * 1000))
        }

    case "idlebench":
        // idlebench <audio> [gap s] [n]: one run after each idle gap. The GPU lowers its clocks after a few idle seconds,
        // so the first run after a pause is slower. COHERE_HEARTBEAT=<ms> calls keepWarm() (the model on 1 s of silence)
        // that often during the gap, which keeps the clocks up (see README, "Latency after idle").
        guard args.count > 1 else { fail(usage) }
        let engine = try loadedEngine().engine
        let audio = try readAudio(args[1])
        let gap = args.count > 2 ? Double(args[2]) ?? 5 : 5
        let n = args.count > 3 ? Int(args[3]) ?? 6 : 6
        _ = try engine.transcribe(audio)
        let beat = Double(ProcessInfo.processInfo.environment["COHERE_HEARTBEAT"] ?? "0")! / 1000
        for _ in 0..<n {
            if beat > 0 {
                let until = Date().addingTimeInterval(gap)
                while Date() < until {
                    try engine.keepWarm()
                    Thread.sleep(forTimeInterval: beat)
                }
            } else {
                Thread.sleep(forTimeInterval: gap)
            }
            let start = DispatchTime.now().uptimeNanoseconds
            let (_, t) = try engine.transcribe(audio)
            let wall = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
            print(String(format: "after %.1f s idle: wall %.1f ms (encoder %.1f, decoder %.1f)", gap, wall * 1000,
                         t.encoder * 1000, t.decoder * 1000))
        }

    case "calibrate":
        guard let manifest = option("--manifest", in: args), let outDir = option("--out", in: args) else { fail(usage) }
        let limit = Int(option("--limit", in: args) ?? "160") ?? 160
        let engine = try loadedEngine().engine
        let lines = try String(contentsOfFile: manifest, encoding: .utf8).split(separator: "\n")
        let step = max(1, lines.count / limit)
        var clips: [[Float]] = []
        for idx in stride(from: 0, to: lines.count, by: step) {
            if clips.count >= limit { break }
            if let obj = try JSONSerialization.jsonObject(with: Data(lines[idx].utf8)) as? [String: Any],
               let wav = obj["wav"] as? String {
                clips.append(try readAudio(wav))
            }
        }
        let t0 = Date()
        try engine.collectEncoderHessians(clips, outDir: URL(fileURLWithPath: outDir, isDirectory: true))
        print(String(format: "Calibration complete in %.1f s", Date().timeIntervalSince(t0)))

    case "live", "livebench":
        // Plays each clip as if it were being spoken: sound arrives 10 ms at a time, the words are read again every
        // 0.1 s of sound, and the clock runs at speaking speed plus however long each read takes.
        let typingMode: LiveTyping.Mode = args.contains("--append") ? .appendOnly : .fix
        let engine = try loadedEngine().engine
        _ = try engine.transcribe([Float](repeating: 0.01, count: 16000))
        func play(_ audio: [Float], each: (Double, [LiveTyping.Edit], [String]) throws -> Void) throws -> String {
            let live = try LiveTranscription(engine: engine, mode: mode, language: language, typing: typingMode)
            var at = 0, free = 0.0  // when the last read ended, on the speaking clock
            while at < audio.count {
                let n = min(160, audio.count - at)
                live.append(Array(audio[at..<(at + n)]))
                at += n
                if at % 1600 == 0 || at == audio.count {
                    let t0 = Date()
                    let edits = try live.update()
                    // A read starts once its sound has arrived and the last read is done.
                    free = max(free, Double(at) / 16000) + Date().timeIntervalSince(t0)
                    if !edits.isEmpty { try each(free, edits, edits.indices.map { $0 < live.pieceEdits ? "pause" : "live" }) }
                }
            }
            let t0 = Date()
            let (edits, text) = try live.finish()
            if !edits.isEmpty { try each(max(free, Double(audio.count) / 16000) + Date().timeIntervalSince(t0), edits, edits.map { _ in "end" }) }
            return text
        }
        if args.first == "live" {
            guard let path = args.dropFirst().last(where: { !$0.hasPrefix("-") }) else { fail(usage) }
            let audio = try readAudio(path)
            let json = args.contains("--json")
            var shown = ""
            let text = try play(audio) { t, es, _ in
                if json {
                    for e in es {
                        let row: [String: Any] = ["t": (t * 1000).rounded() / 1000, "offset": e.offset, "delete": e.delete, "insert": e.insert]
                        print(String(data: try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]), encoding: .utf8)!)
                    }
                } else {
                    for e in es { shown = e.applied(to: shown) }
                    print(String(format: "%6.2f s  ", t) + shown)
                }
            }
            if json { print(String(data: try JSONSerialization.data(withJSONObject: ["text": text]), encoding: .utf8)!) }
            break
        }
        guard let manifest = option("--manifest", in: args), let outPath = option("--out", in: args) else { fail(usage) }
        let clips = try String(contentsOfFile: manifest, encoding: .utf8).split(separator: "\n").compactMap {
            try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]
        }
        FileManager.default.createFile(atPath: outPath, contents: nil)
        let out = try FileHandle(forWritingTo: URL(fileURLWithPath: outPath))
        for (i, clip) in clips.enumerated() {
            let audio = try readAudio(clip["wav"] as? String ?? "")
            var edits: [[Any]] = []
            let text = try play(audio) { t, es, kinds in for (e, k) in zip(es, kinds) { edits.append([t, e.offset, e.delete, e.insert, k]) } }
            // The whole clip read at once, with each word's time, to say how long after its end each word was typed.
            let whole = try engine.transcribe(audio, mode: mode, language: language, timestamps: true)
            let row: [String: Any] = ["id": clip["id"] ?? "", "dur": Double(audio.count) / 16000, "edits": edits, "text": text,
                                      "whole": whole.text, "words": whole.words.map { [$0.text, $0.start, $0.end] }]
            out.write(try JSONSerialization.data(withJSONObject: row))
            out.write("\n".data(using: .utf8)!)
            if (i + 1) % 50 == 0 || i + 1 == clips.count { print("\(i + 1)/\(clips.count) done") }
        }
        try out.close()

    case "membench":
        func memStats() -> (physMB: Double, rssMB: Double) {
            var info = task_vm_info_data_t()
            var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride)
            let kr = withUnsafeMutablePointer(to: &info) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                    task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
                }
            }
            if kr != KERN_SUCCESS { return (-1, -1) }
            return (Double(info.phys_footprint) / 1048576.0, Double(info.resident_size) / 1048576.0)
        }
        let m0 = memStats()
        if let compactDir = option("--compact", in: args) ?? ProcessInfo.processInfo.environment["COHERE_METAL_COMPACT"] {
            if timestamps { fail("--timestamps needs the standard Nano bundle; leave out --compact") }
            let t0 = Date()
            let ce = try CompactEngine(folder: URL(fileURLWithPath: compactDir, isDirectory: true))
            let loadS = Date().timeIntervalSince(t0)
            let m1 = memStats()
            let wav = args.count > 1 && !args[1].hasPrefix("-") ? args[1] : "bench/data/long.wav"
            let audio = try readAudio(wav)
            let (_, t) = try ce.transcribe(audio, mode: mode, language: language)
            let m2 = memStats()
            let gpuMB = Double(ce.device.currentAllocatedSize) / 1048576.0
            print(String(format: "membench [compact %.2f MiB]: load=%.3fs | pre: phys=%.1f MiB rss=%.1f MiB | post-load: phys=%.1f MiB rss=%.1f MiB | post-long: phys=%.1f MiB rss=%.1f MiB | Metal GPU=%.1f MiB | wall=%.1f ms",
                         Double(ce.weightsBytes) / 1048576.0, loadS,
                         m0.physMB, m0.rssMB, m1.physMB, m1.rssMB, m2.physMB, m2.rssMB, gpuMB, t.total * 1000))
            break
        }
        let (engine, loadS, _) = try loadedEngine()
        let m1 = memStats()
        let wav = args.count > 1 ? args[1] : "bench/data/long.wav"
        let audio = try readAudio(wav)
        let result = try engine.transcribe(audio, mode: mode, language: language, timestamps: timestamps)
        let m2 = memStats()
        let gpuMB = Double(engine.device.currentAllocatedSize) / 1048576.0
        print(String(format: "membench: load=%.2fs | pre: phys=%.1f MB rss=%.1f MB | post-load: phys=%.1f MB rss=%.1f MB | post-long: phys=%.1f MB rss=%.1f MB | Metal GPU=%.1f MB | wall=%.1f ms",
                     loadS, m0.physMB, m0.rssMB, m1.physMB, m1.rssMB, m2.physMB, m2.rssMB, gpuMB,
                     (result.timing.total + result.alignSeconds) * 1000))

    default:
        print(usage)
    }
} catch {
    fail("error: \(error.localizedDescription)")
}

func fail0(_ message: String) {
    FileHandle.standardError.write((message + "\n").data(using: .utf8)!)
}

/// Subtitles from word times: a cue ends at the end of a sentence, before a line passes 42 characters or 6 seconds,
/// or at a pause of over a second.
enum Subtitles {
    static func render(_ words: [Engine.Word], format: String) -> String {
        var cues: [[Engine.Word]] = []
        for word in words {
            if let cue = cues.last, let last = cue.last {
                let length = cue.reduce(0) { $0 + $1.text.count + 1 } + word.text.count
                let ended = last.text.last.map { ".?!".contains($0) } ?? false
                if !ended && length <= 42 && word.end - cue[0].start <= 6 && word.start - last.end <= 1 {
                    cues[cues.count - 1].append(word)
                    continue
                }
            }
            cues.append([word])
        }
        func stamp(_ t: Double) -> String {
            let ms = Int((t * 1000).rounded())
            return String(format: "%02d:%02d:%02d%@%03d", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60,
                          format == "srt" ? "," : ".", ms % 1000)
        }
        var out = format == "vtt" ? "WEBVTT\n\n" : ""
        for (i, cue) in cues.enumerated() {
            if format == "srt" { out += "\(i + 1)\n" }
            out += "\(stamp(cue[0].start)) --> \(stamp(cue.last!.end))\n"
            out += cue.map(\.text).joined(separator: " ") + "\n\n"
        }
        return out
    }
}
