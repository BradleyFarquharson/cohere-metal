import Foundation
import Metal

/// A loaded model, whichever engine runs it: `Engine` (standard Nano, its 8-bit version, the 2.15B model) or
/// `CompactEngine` (the 200 MB and 132 MB models). Anything that only needs text from sound should ask for one of these
/// rather than an engine, so that it works with every model. Not thread-safe; one transcription at a time.
public protocol SpeechModel: AnyObject {
    var folder: URL { get }
    var config: Model.Config { get }
    var device: MTLDevice { get }
    var gpuProfile: GPUProfile { get }

    /// Transcribes 16 kHz mono samples in [-1, 1).
    func transcribe(_ audio: [Float], mode: Engine.Mode, language: String) throws -> (text: String, timing: Engine.Timing)
    /// The same, with each word's times when `timestamps` is set. A model that can't time words throws
    /// `EngineError.unsupported`, here and in `align`.
    func transcribe(_ audio: [Float], mode: Engine.Mode, language: String, timestamps: Bool) throws -> Engine.Transcript
    /// Times the words of a transcript you already have.
    func align(_ audio: [Float], text: String, language: String) throws
        -> (words: [Engine.Word], timing: Engine.Timing, alignSeconds: Double, alignmentError: String?)
    /// Takes a second look at uncertain words. See `Engine.transcribeBeam` for the settings.
    func transcribeBeam(_ audio: [Float], mode: Engine.Mode, language: String, beamWidth: Int, marginTau: Float, lengthAlpha: Double,
                        maxBeamTokens: Int?, isCancelled: () -> Bool) throws -> Engine.BeamResult
    /// Makes what the first `transcribeBeam` call would make otherwise.
    func prepareBeamSearch() throws
    /// Keeps the GPU's clocks up while someone is speaking. See `Engine.keepWarm`.
    func keepWarm() throws
}

public enum SpeechModels {
    /// Loads the model in `folder`, on the engine that runs it. `int4` and `encoder` are as in `Engine.init`; the small
    /// models have their own 4-bit decoder, and an encoder that only runs on the GPU.
    public static func open(_ folder: URL = Model.defaultFolder, int4: Set<Engine.Role> = Set(Engine.Role.allCases),
                            encoder: Engine.EncoderBackend = .gpu) throws -> any SpeechModel {
        guard isCompact(folder) else { return try Engine(folder: folder, int4: int4, encoder: encoder) }
        guard encoder == .gpu else { throw EngineError.unsupported("the small models can't use the Neural Engine encoder") }
        return try CompactEngine(folder: folder)
    }

    /// Whether `folder` holds one of the small models, which only `CompactEngine` runs.
    public static func isCompact(_ folder: URL) -> Bool {
        FileManager.default.fileExists(atPath: folder.appendingPathComponent("compact.json").path)
    }
}
