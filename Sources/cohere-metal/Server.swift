import CohereMetal
import Darwin
import Foundation

/// Minimal zero-dependency HTTP/1.1 transcription server (`cohere-metal serve`).
/// Keeps one model loaded on the GPU so each request skips the model load. Requests are handled one at a time.
enum HTTPServer {
    static let maxBodyBytes = 256 * 1024 * 1024  // 256 MiB: about 70 minutes of float samples, 140 of 16-bit ones
    static let requestSeconds = 60.0             // to receive one whole request, headers and body
    static let headerSeconds = 5.0               // to receive its headers: a silent connection holds up every other

    static func run(engine: any SpeechModel, host: String, port: UInt16, defaultLanguage: String, defaultMode: Engine.Mode) throws -> Never {
        signal(SIGPIPE, SIG_IGN)
        signal(SIGINT) { _ in _exit(0) }
        signal(SIGTERM) { _ in _exit(0) }

        let listenFD = socket(AF_INET, SOCK_STREAM, 0)
        guard listenFD >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno), userInfo: [NSLocalizedDescriptionKey: "socket() failed"])
        }
        var reuse: Int32 = 1
        setsockopt(listenFD, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        let bindHost = host == "localhost" ? "127.0.0.1" : host
        guard inet_pton(AF_INET, bindHost, &addr.sin_addr) == 1 else {
            close(listenFD)
            throw NSError(domain: "cohere-metal", code: 2, userInfo: [NSLocalizedDescriptionKey: "invalid IPv4 host '\(host)' (use e.g. 127.0.0.1 or 0.0.0.0)"])
        }

        let bindRes = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                bind(listenFD, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindRes == 0 else {
            let err = errno
            close(listenFD)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err),
                          userInfo: [NSLocalizedDescriptionKey: "bind(\(bindHost):\(port)) failed: \(String(cString: strerror(err)))"])
        }
        guard listen(listenFD, 32) == 0 else {
            let err = errno
            close(listenFD)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err),
                          userInfo: [NSLocalizedDescriptionKey: "listen() failed: \(String(cString: strerror(err)))"])
        }

        print("cohere-metal serving \(engine.config.model) on http://\(bindHost):\(port) [profile=\(engine.gpuProfile.rawValue), device=\(engine.device.name)]")
        fflush(stdout)

        while true {
            var clientAddr = sockaddr_in()
            var clientLen = socklen_t(MemoryLayout<sockaddr_in>.size)
            let fd = withUnsafeMutablePointer(to: &clientAddr) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    accept(listenFD, $0, &clientLen)
                }
            }
            if fd < 0 {
                if errno == EINTR { continue }
                continue
            }
            var tv = timeval(tv_sec: 30, tv_usec: 0)
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
            handleConnection(fd: fd, loopback: bindHost.hasPrefix("127."), engine: engine, defaultLanguage: defaultLanguage, defaultMode: defaultMode)
            close(fd)
        }
    }

    // MARK: - Connection & HTTP parsing

    private struct Request {
        let method: String
        let path: String
        let query: [String: String]
        let headers: [String: String]
        let body: Data
    }

    private static func handleConnection(fd: Int32, loopback: Bool, engine: any SpeechModel, defaultLanguage: String, defaultMode: Engine.Mode) {
        guard let req = readRequest(fd: fd, loopback: loopback) else { return }
        switch (req.method, req.path) {
        case ("GET", "/health"):
            sendJSON(fd: fd, status: 200, object: [
                "status": "ok",
                "model": engine.config.model,
                "gpu_profile": engine.gpuProfile.rawValue,
                "device": engine.device.name,
            ])

        case ("POST", "/v1/warmup"):
            do {
                let t0 = DispatchTime.now().uptimeNanoseconds
                try engine.keepWarm()
                let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                sendJSON(fd: fd, status: 200, object: [
                    "ok": true,
                    "warmup_ms": (ms * 100).rounded() / 100,
                ])
            } catch {
                sendError(fd: fd, status: 500, message: error.localizedDescription)
            }

        case ("POST", "/v1/audio/transcriptions"):
            handleTranscribe(fd: fd, req: req, engine: engine, defaultLanguage: defaultLanguage, defaultMode: defaultMode)

        case ("POST", "/v1/audio/align"):
            handleAlign(fd: fd, req: req, engine: engine, defaultLanguage: defaultLanguage)

        default:
            if req.path == "/health" || req.path == "/v1/warmup" || req.path == "/v1/audio/transcriptions" || req.path == "/v1/audio/align" {
                sendError(fd: fd, status: 405, message: "method \(req.method) not allowed for \(req.path)")
            } else {
                sendError(fd: fd, status: 404, message: "unknown endpoint \(req.path)")
            }
        }
    }

    /// Why a request looks like a web page's, or nil. Any site open in a browser on this Mac can reach a local port, and
    /// there is no password to stop it. A page's POST always carries Origin. A page whose own domain is pointed at this
    /// Mac (DNS rebinding) counts as same-origin, but still sends its domain as Host; that is checked only on a loopback
    /// address, since on a network the server may be reached by name.
    private static func webPageRefusal(_ headers: [String: String], loopback: Bool) -> String? {
        if headers["origin"] != nil { return "requests from web pages are not accepted" }
        guard loopback, let host = headers["host"]?.split(separator: ":").first?.lowercased() else { return nil }
        return host == "localhost" || host.hasPrefix("127.") && inet_addr(host) != INADDR_NONE ? nil : "unknown host '\(host)'"
    }

    private static func handleTranscribe(fd: Int32, req: Request, engine: any SpeechModel, defaultLanguage: String, defaultMode: Engine.Mode) {
        do {
            var lang = nonBlank(req.query["language"])?.lowercased() ?? defaultLanguage
            var modeText = nonBlank(req.query["mode"])
            var wantTimestamps = parseBool(req.query["timestamps"])
            var wantConfidence = parseBool(req.query["confidence"])
            let formatHint = req.query["format"]?.lowercased()
            var audioBytes = req.body
            var filename: String?

            let ct = req.headers["content-type"] ?? ""
            if ct.lowercased().hasPrefix("multipart/form-data") {
                guard let boundary = extractBoundary(from: ct) else {
                    sendError(fd: fd, status: 400, message: "missing multipart boundary")
                    return
                }
                let parts = parseMultipart(body: req.body, boundary: boundary)
                guard let filePart = parts.first(where: { $0.name == "file" || $0.name == "audio" }) else {
                    sendError(fd: fd, status: 400, message: "multipart form missing 'file' field")
                    return
                }
                audioBytes = filePart.data
                filename = filePart.filename
                if let p = parts.first(where: { $0.name == "language" }), let v = String(data: p.data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines), !v.isEmpty {
                    lang = v.lowercased()
                }
                if let p = parts.first(where: { $0.name == "mode" }), let v = nonBlank(String(data: p.data, encoding: .utf8)) {
                    modeText = v
                }
                if let p = parts.first(where: { $0.name == "timestamps" }), let v = String(data: p.data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) {
                    wantTimestamps = parseBool(v)
                }
                if let p = parts.first(where: { $0.name == "confidence" }), let v = nonBlank(String(data: p.data, encoding: .utf8)) {
                    wantConfidence = parseBool(v)
                }
            }

            var mode = defaultMode
            if let modeText {
                guard let m = Engine.Mode(rawValue: modeText.lowercased()) else {
                    sendError(fd: fd, status: 400, message: "unknown mode '\(modeText)' (use clean or verbatim)")
                    return
                }
                mode = m
            }
            guard !audioBytes.isEmpty else {
                sendError(fd: fd, status: 400, message: "empty audio payload")
                return
            }

            guard let samples = decodedAudio(fd: fd, audioBytes, contentType: ct, filename: filename, formatHint: formatHint) else { return }
            let result = try engine.transcribe(samples, mode: mode, language: lang, timestamps: wantTimestamps, confidence: wantConfidence)
            var payload: [String: Any] = [
                "text": result.text,
                "language": lang,
                "mode": mode.rawValue,
                "duration_s": (Double(samples.count) / 16000.0 * 1000).rounded() / 1000,
                "timing_ms": [
                    "total": ((result.timing.total + result.alignSeconds) * 1000 * 100).rounded() / 100,
                    "encoder": (result.timing.encoder * 1000 * 100).rounded() / 100,
                    "decoder": (result.timing.decoder * 1000 * 100).rounded() / 100,
                    "align": (result.alignSeconds * 1000 * 100).rounded() / 100,
                ],
                "tokens": result.timing.tokens,
            ]
            if wantTimestamps {
                payload["words"] = result.words.map { w -> [String: Any] in
                    var d: [String: Any] = ["text": w.text, "start": w.start, "end": w.end]
                    if let c = w.confidence { d["confidence"] = rounded(c) }
                    return d
                }
                if let err = result.alignmentError { payload["alignment_error"] = err }
            }
            if wantConfidence {
                if let mean = result.meanConfidence { payload["mean_confidence"] = rounded(mean) }
                payload["word_confidences"] = result.wordConfidences.map { ["text": $0.text, "confidence": rounded($0.confidence)] }
            }
            sendJSON(fd: fd, status: 200, object: payload)
        } catch {
            sendEngineError(fd: fd, error)
        }
    }

    private static func rounded(_ confidence: Double) -> Double { (confidence * 10000).rounded() / 10000 }

    private static func handleAlign(fd: Int32, req: Request, engine: any SpeechModel, defaultLanguage: String) {
        do {
            var lang = nonBlank(req.query["language"])?.lowercased() ?? defaultLanguage
            var text = req.query["text"] ?? ""
            let formatHint = req.query["format"]?.lowercased()
            var audioBytes = req.body
            var filename: String?

            let ct = req.headers["content-type"] ?? ""
            if ct.lowercased().hasPrefix("multipart/form-data") {
                guard let boundary = extractBoundary(from: ct) else {
                    sendError(fd: fd, status: 400, message: "missing multipart boundary")
                    return
                }
                let parts = parseMultipart(body: req.body, boundary: boundary)
                guard let filePart = parts.first(where: { $0.name == "file" || $0.name == "audio" }) else {
                    sendError(fd: fd, status: 400, message: "multipart form missing 'file' field")
                    return
                }
                audioBytes = filePart.data
                filename = filePart.filename
                if let p = parts.first(where: { $0.name == "text" }), let v = String(data: p.data, encoding: .utf8) {
                    text = v
                }
                if let p = parts.first(where: { $0.name == "language" }), let v = String(data: p.data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines), !v.isEmpty {
                    lang = v.lowercased()
                }
            }

            guard !audioBytes.isEmpty else {
                sendError(fd: fd, status: 400, message: "empty audio payload")
                return
            }
            guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                sendError(fd: fd, status: 400, message: "missing 'text' parameter for alignment")
                return
            }

            guard let samples = decodedAudio(fd: fd, audioBytes, contentType: ct, filename: filename, formatHint: formatHint) else { return }
            let aligned = try engine.align(samples, text: text, language: lang)
            var payload: [String: Any] = [
                "text": text,
                "language": lang,
                "duration_s": (Double(samples.count) / 16000.0 * 1000).rounded() / 1000,
                "words": aligned.words.map { ["text": $0.text, "start": $0.start, "end": $0.end] },
                "timing_ms": [
                    "total": ((aligned.timing.total + aligned.alignSeconds) * 1000 * 100).rounded() / 100,
                    "encoder": (aligned.timing.encoder * 1000 * 100).rounded() / 100,
                    "align": (aligned.alignSeconds * 1000 * 100).rounded() / 100,
                ],
            ]
            if let err = aligned.alignmentError { payload["alignment_error"] = err }
            sendJSON(fd: fd, status: 200, object: payload)
        } catch {
            sendEngineError(fd: fd, error)
        }
    }

    /// Saving an upload to a temporary file failed: the server's problem, not the audio's.
    private struct StorageError: Error { let underlying: Error }

    /// The request's audio as samples, or nil after answering: 400 when the bytes cannot be decoded as audio, 500 when
    /// the server could not store them to decode.
    private static func decodedAudio(fd: Int32, _ data: Data, contentType: String, filename: String?, formatHint: String?) -> [Float]? {
        do {
            let samples = try decodeAudioBytes(data, contentType: contentType, filename: filename, formatHint: formatHint)
            guard samples.allSatisfy(\.isFinite) else {
                sendError(fd: fd, status: 400, message: "could not read the audio: it has samples that aren't numbers")
                return nil
            }
            return samples
        } catch let error as StorageError {
            sendError(fd: fd, status: 500, message: "could not save the upload to decode it: \(error.underlying.localizedDescription)")
            return nil
        } catch {
            sendError(fd: fd, status: 400, message: "could not read the audio: \(error.localizedDescription)")
            return nil
        }
    }

    /// Answers a request the engine threw on. 422 when the engine works but refuses the job as asked
    /// (`EngineError.unsupported`: a language the bundle was not exported with, a clip too long to align, a bundle
    /// without timestamp heads); 500 for anything else, which is the engine, its install, or the GPU failing. 400 is
    /// kept for requests that are malformed or whose audio cannot be decoded, so a client can tell "send something
    /// else" from "the server is broken".
    private static func sendEngineError(fd: Int32, _ error: Error) {
        var status = 500
        if let engineError = error as? EngineError, case .unsupported = engineError { status = 422 }
        sendError(fd: fd, status: status, message: error.localizedDescription)
    }

    private static func decodeAudioBytes(_ data: Data, contentType: String, filename: String?, formatHint: String?) throws -> [Float] {
        let ct = contentType.lowercased(), name = filename?.lowercased() ?? ""
        // Raw samples don't say what they are, so what the caller says comes before what the type or name suggests.
        if formatHint == "pcm16" { return AudioLoader.fromPCM16(data) }
        if formatHint == "pcmf32" || ct.contains("audio/pcm-f32") || name.hasSuffix(".f32") { return AudioLoader.fromPCMFloat32(data) }
        if ct.contains("audio/pcm") || name.hasSuffix(".pcm") { return AudioLoader.fromPCM16(data) }
        let ext = guessExtension(data: data, contentType: ct, filename: filename, formatHint: formatHint)
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("cohere-metal-\(UUID().uuidString).\(ext)")
        do { try data.write(to: tmp) } catch { throw StorageError(underlying: error) }
        defer { try? FileManager.default.removeItem(at: tmp) }
        return try AudioLoader.load16kMono(url: tmp)
    }

    private static func guessExtension(data: Data, contentType: String, filename: String?, formatHint: String?) -> String {
        // It names a temporary file, so nothing that could be read as a path.
        if let hint = formatHint, !hint.isEmpty, hint.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber) }) { return hint }
        if let filename {
            let ext = URL(fileURLWithPath: filename).pathExtension.lowercased()
            if !ext.isEmpty { return ext }
        }
        if contentType.contains("wav") { return "wav" }
        if contentType.contains("mp4") || contentType.contains("m4a") || contentType.contains("aac") { return "m4a" }
        if contentType.contains("flac") { return "flac" }
        if contentType.contains("mpeg") || contentType.contains("mp3") { return "mp3" }
        if contentType.contains("aiff") { return "aiff" }
        if contentType.contains("caf") { return "caf" }
        // Sniff magic bytes when Content-Type is generic (e.g. application/octet-stream)
        if data.count >= 12 {
            let head4 = String(data: data.prefix(4), encoding: .ascii)
            let mid4 = String(data: data.subdata(in: 4..<8), encoding: .ascii)
            if head4 == "RIFF" { return "wav" }
            if head4 == "fLaC" { return "flac" }
            if head4 == "caff" { return "caf" }
            if head4 == "FORM" { return "aiff" }
            if mid4 == "ftyp" { return "m4a" }
            if head4?.hasPrefix("ID3") == true { return "mp3" }
        }
        return "wav"
    }

    /// `recv` that waits no later than `deadline`, so a client sending a byte at a time can't hold the server, which
    /// answers one request at a time. Returns nil once the deadline has passed.
    private static func receive(_ fd: Int32, _ chunk: inout [UInt8], _ count: Int, before deadline: Date) -> Int? {
        let left = deadline.timeIntervalSinceNow
        guard left > 0 else { return nil }
        let whole = left.rounded(.down)
        var tv = timeval(tv_sec: Int(whole), tv_usec: max(1, Int32((left - whole) * 1e6)))  // 0 would mean "no limit"
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
        let n = recv(fd, &chunk, count, 0)
        return n <= 0 && deadline.timeIntervalSinceNow <= 0 ? nil : n
    }

    private static func readRequest(fd: Int32, loopback: Bool) -> Request? {
        var buf = Data()
        let sep = Data("\r\n\r\n".utf8)
        var chunk = [UInt8](repeating: 0, count: 16384)
        var headerEnd: Range<Data.Index>?
        let deadline = Date(timeIntervalSinceNow: requestSeconds), headerDeadline = Date(timeIntervalSinceNow: headerSeconds)
        while headerEnd == nil {
            guard let n = receive(fd, &chunk, chunk.count, before: headerDeadline) else {
                sendError(fd: fd, status: 408, message: "the request headers took longer than \(Int(headerSeconds)) s to arrive")
                return nil
            }
            if n <= 0 {
                // The client stopped sending before the blank line that ends the headers. Nothing to say to a
                // connection that sent nothing (a port probe); anything else is a broken request.
                if !buf.isEmpty { sendError(fd: fd, status: 400, message: "incomplete request headers") }
                return nil
            }
            buf.append(chunk, count: n)
            headerEnd = buf.range(of: sep)
            if buf.count > 65536 && headerEnd == nil {
                sendError(fd: fd, status: 431, message: "request headers too large")
                return nil
            }
        }
        guard let end = headerEnd,
              let headerText = String(data: buf[..<end.lowerBound], encoding: .utf8) else {
            sendError(fd: fd, status: 400, message: "malformed request headers")
            return nil
        }
        let lines = headerText.components(separatedBy: "\r\n")
        let parts = (lines.first ?? "").split(separator: " ")
        guard parts.count >= 2 else {
            sendError(fd: fd, status: 400, message: "malformed request line")
            return nil
        }
        let method = String(parts[0]).uppercased()
        let rawTarget = String(parts[1])

        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            if let colon = line.firstIndex(of: ":") {
                let k = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
                let v = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                headers[k] = v
            }
        }

        // Before the body, so that a page can't make the server hold one.
        if let refusal = webPageRefusal(headers, loopback: loopback) {
            sendError(fd: fd, status: 403, message: refusal)
            return nil
        }

        if headers["expect"]?.lowercased().contains("100-continue") == true {
            let cont = Data("HTTP/1.1 100 Continue\r\n\r\n".utf8)
            sendAll(fd: fd, data: cont)
        }

        if headers["transfer-encoding"]?.lowercased().contains("chunked") == true {
            sendError(fd: fd, status: 411, message: "chunked transfer encoding is not supported; send Content-Length")
            return nil
        }

        var body = Data(buf[end.upperBound...])
        if let clStr = headers["content-length"] {
            guard let contentLength = Int(clStr), contentLength >= 0 else {
                sendError(fd: fd, status: 400, message: "invalid Content-Length")
                return nil
            }
            if contentLength > maxBodyBytes {
                sendError(fd: fd, status: 413, message: "request body exceeds \(maxBodyBytes) bytes")
                return nil
            }
            while body.count < contentLength {
                let toRead = min(chunk.count, contentLength - body.count)
                guard let n = receive(fd, &chunk, toRead, before: deadline) else {
                    sendError(fd: fd, status: 408, message: "the request took longer than \(Int(requestSeconds)) s to arrive")
                    return nil
                }
                if n <= 0 {
                    sendError(fd: fd, status: 400, message: "request body shorter than its Content-Length")
                    return nil
                }
                body.append(chunk, count: n)
            }
            if body.count > contentLength { body = body.prefix(contentLength) }
        }

        let (path, query) = splitTarget(rawTarget)
        return Request(method: method, path: path, query: query, headers: headers, body: body)
    }

    private static func splitTarget(_ target: String) -> (String, [String: String]) {
        guard let q = target.firstIndex(of: "?") else { return (target, [:]) }
        let path = String(target[..<q])
        let qs = target[target.index(after: q)...]
        var params: [String: String] = [:]
        for pair in qs.split(separator: "&") {
            // omittingEmptySubsequences: false keeps "=v" as ["", "v"], so a pair is never empty
            let kv = pair.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            let k = String(kv[0]).removingPercentEncoding ?? String(kv[0])
            guard !k.isEmpty else { continue }
            let rawV = kv.count > 1 ? String(kv[1]).replacingOccurrences(of: "+", with: " ") : ""
            params[k] = rawV.removingPercentEncoding ?? rawV
        }
        return (path, params)
    }

    // MARK: - Multipart parsing

    private struct MultipartPart {
        let name: String
        let filename: String?
        let data: Data
    }

    private static func extractBoundary(from contentType: String) -> String? {
        for segment in contentType.split(separator: ";") {
            let s = segment.trimmingCharacters(in: .whitespaces)
            if s.lowercased().hasPrefix("boundary=") {
                return s.dropFirst("boundary=".count).trimmingCharacters(in: CharacterSet(charactersIn: "\""))
            }
        }
        return nil
    }

    /// The parts of a multipart/form-data body. A delimiter counts only at the start of the body or of a line, and only
    /// when followed by CRLF (another part) or "--" (the end); a match anywhere else is audio that happens to contain the
    /// boundary's bytes, and treating it as a delimiter would cut the file short.
    private static func parseMultipart(body: Data, boundary: String) -> [MultipartPart] {
        let dash = Data("--\(boundary)".utf8), lineDash = Data("\r\n--\(boundary)".utf8)
        let headerSep = Data("\r\n\r\n".utf8)

        func delimiter(from start: Data.Index) -> (start: Data.Index, after: Data.Index, last: Bool)? {
            var from = start
            while from < body.endIndex {
                let match: Range<Data.Index>
                if from == body.startIndex && body.starts(with: dash) {
                    match = from..<(from + dash.count)
                } else if let m = body.range(of: lineDash, in: from..<body.endIndex) {
                    match = m
                } else {
                    return nil
                }
                var j = match.upperBound
                if j + 1 < body.endIndex && body[j] == 45 && body[j + 1] == 45 { return (match.lowerBound, j + 2, true) }
                while j < body.endIndex && (body[j] == 32 || body[j] == 9) { j += 1 }  // transport padding
                if j + 1 < body.endIndex && body[j] == 13 && body[j + 1] == 10 { return (match.lowerBound, j + 2, false) }
                from = match.lowerBound + 1  // inside the payload: keep looking
            }
            return nil
        }

        var parts: [MultipartPart] = []
        guard var current = delimiter(from: body.startIndex) else { return [] }
        while !current.last, let next = delimiter(from: current.after) {
            let partStart = current.after, partEnd = next.start
            if let hEnd = body.range(of: headerSep, in: partStart..<partEnd),
               let hStr = String(data: body[partStart..<hEnd.lowerBound], encoding: .utf8) {
                var name = ""
                var filename: String?
                for line in hStr.components(separatedBy: "\r\n") where line.lowercased().hasPrefix("content-disposition:") {
                    for item in line.split(separator: ";") {
                        let t = item.trimmingCharacters(in: .whitespaces)
                        if t.hasPrefix("name=") {
                            name = t.dropFirst("name=".count).trimmingCharacters(in: CharacterSet(charactersIn: "\""))
                        } else if t.hasPrefix("filename=") {
                            filename = t.dropFirst("filename=".count).trimmingCharacters(in: CharacterSet(charactersIn: "\""))
                        }
                    }
                }
                if !name.isEmpty {
                    parts.append(MultipartPart(name: name, filename: filename, data: Data(body[hEnd.upperBound..<partEnd])))
                }
            }
            current = next
        }
        return parts
    }

    /// The value with surrounding whitespace removed, or nil when it is missing or blank (a blank field means "use the default").
    private static func nonBlank(_ s: String?) -> String? {
        guard let v = s?.trimmingCharacters(in: .whitespacesAndNewlines), !v.isEmpty else { return nil }
        return v
    }

    private static func parseBool(_ s: String?) -> Bool {
        guard let v = s?.lowercased() else { return false }
        return v == "1" || v == "true" || v == "yes"
    }

    // MARK: - HTTP responses

    private static func reasonPhrase(_ status: Int) -> String {
        switch status {
        case 200: "OK"
        case 400: "Bad Request"
        case 403: "Forbidden"
        case 404: "Not Found"
        case 405: "Method Not Allowed"
        case 411: "Length Required"
        case 408: "Request Timeout"
        case 413: "Payload Too Large"
        case 422: "Unprocessable Content"
        case 431: "Request Header Fields Too Large"
        default: "Internal Server Error"
        }
    }

    private static func sendError(fd: Int32, status: Int, message: String) {
        sendJSON(fd: fd, status: status, object: ["error": message])
    }

    private static func sendJSON(fd: Int32, status: Int, object: [String: Any]) {
        let body = (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])) ?? Data("{}".utf8)
        let head = "HTTP/1.1 \(status) \(reasonPhrase(status))\r\n"
            + "Content-Type: application/json; charset=utf-8\r\n"
            + "Content-Length: \(body.count)\r\n"
            + "Connection: close\r\n\r\n"
        var packet = Data(head.utf8)
        packet.append(body)
        sendAll(fd: fd, data: packet)
    }

    private static func sendAll(fd: Int32, data: Data) {
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var sent = 0
            while sent < raw.count {
                let n = send(fd, base.advanced(by: sent), raw.count - sent, 0)
                if n <= 0 { break }
                sent += n
            }
        }
    }
}
