import Foundation

/// Thread-safe Swift Concurrency wrapper around any of the models, designed for live dictation apps.
///
/// Serializes GPU work automatically, supports periodic GPU clock warming (`startKeepingWarm`) while the user is
/// speaking so post-idle latency stays low, and lets apps release/reload GPU weights under memory pressure.
public actor CohereTranscriber {
    public let folder: URL
    public let int4: Set<Engine.Role>
    public let encoder: Engine.EncoderBackend

    private var engine: (any SpeechModel)?
    private var keepWarmTask: Task<Void, Never>?

    public init(folder: URL = Model.defaultFolder,
                int4: Set<Engine.Role> = Set(Engine.Role.allCases),
                encoder: Engine.EncoderBackend = .gpu,
                preload: Bool = true) throws {
        self.folder = folder
        self.int4 = int4
        self.encoder = encoder
        if preload {
            self.engine = try SpeechModels.open(folder, int4: int4, encoder: encoder)
        }
    }

    deinit {
        keepWarmTask?.cancel()
    }

    /// True when weights and GPU pipelines are currently resident.
    public var isLoaded: Bool { engine != nil }

    /// Loads the model if not already loaded.
    public func load() throws {
        if engine == nil {
            engine = try SpeechModels.open(folder, int4: int4, encoder: encoder)
        }
    }

    /// Stops any active keep-warm loop and releases GPU buffers and memory-mapped weights.
    public func unload() {
        stopKeepingWarm()
        engine = nil
    }

    /// Releases and loads the model again.
    public func reload() throws {
        unload()
        try load()
    }

    /// Runs a single warm-up pass on silence to raise Apple Silicon GPU clocks before speech finishes.
    public func keepWarm() throws {
        let eng = try ensureEngine()
        try eng.keepWarm()
    }

    /// Starts a periodic keep-warm loop while the user is actively dictating.
    /// Call `stopKeepingWarm()` when recording ends (or let `unload()` cancel it automatically).
    public func startKeepingWarm(interval: Duration = .milliseconds(200)) {
        keepWarmTask?.cancel()
        keepWarmTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                try? await self.keepWarmIfLoaded()
                try? await Task.sleep(for: interval)
            }
        }
    }

    /// Stops the periodic keep-warm loop.
    public func stopKeepingWarm() {
        keepWarmTask?.cancel()
        keepWarmTask = nil
    }

    /// Transcribes 16 kHz mono Float samples in [-1, 1). Loads the engine on demand if unloaded.
    public func transcribe(_ audio: [Float], mode: Engine.Mode = .clean, language: String = "en",
                           timestamps: Bool = false) throws -> Engine.Transcript {
        let eng = try ensureEngine()
        return try eng.transcribe(audio, mode: mode, language: language, timestamps: timestamps)
    }

    /// Force-aligns an existing transcript to a single audio clip (<= 35 s) without running the decoder.
    public func align(_ audio: [Float], text: String, language: String = "en") throws
        -> (words: [Engine.Word], timing: Engine.Timing, alignSeconds: Double, alignmentError: String?) {
        let eng = try ensureEngine()
        return try eng.align(audio, text: text, language: language)
    }

    private func ensureEngine() throws -> any SpeechModel {
        if let engine { return engine }
        let created = try SpeechModels.open(folder, int4: int4, encoder: encoder)
        engine = created
        return created
    }

    private func keepWarmIfLoaded() throws {
        try engine?.keepWarm()
    }
}
