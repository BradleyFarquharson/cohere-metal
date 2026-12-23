import AVFoundation
import Foundation

/// Decodes audio files or raw PCM buffers into the 16 kHz mono float samples `Engine` expects.
public enum AudioLoader {
    /// Reads any audio file AVFoundation can decode (wav, m4a, mp3, flac, caf, aiff, ...) as 16 kHz mono float samples in [-1, 1).
    public static func load16kMono(url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
        guard let converter = AVAudioConverter(from: file.processingFormat, to: target) else {
            throw NSError(domain: "CohereMetal.AudioLoader", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "cannot convert \(url.lastPathComponent) to 16 kHz mono"])
        }
        converter.downmix = true  // mix every channel into the mono output; the default keeps only the first
        let inCapacity: AVAudioFrameCount = 1 << 16
        let input = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: inCapacity)!
        var samples: [Float] = []
        samples.reserveCapacity(Int(Double(file.length) * 16000 / file.processingFormat.sampleRate) + 16)
        var finished = false
        var readError: Error?
        while true {
            let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: inCapacity)!
            var error: NSError?
            let status = converter.convert(to: out, error: &error) { _, outStatus in
                if finished { outStatus.pointee = .endOfStream; return nil }
                do {
                    try file.read(into: input, frameCount: inCapacity)
                } catch {
                    // AVAudioFile reports the end of the file by throwing, and which error it throws varies by OS version
                    // (kAudioFileEndOfFileError, or a bare nil-error on macOS 27). An error before the last frame is a
                    // real read or decode failure; one at the end is just the end.
                    if file.framePosition < file.length { readError = error }
                    finished = true; outStatus.pointee = .endOfStream; return nil
                }
                if input.frameLength == 0 { finished = true; outStatus.pointee = .endOfStream; return nil }
                outStatus.pointee = .haveData
                return input
            }
            if let readError { throw readError }
            if let error { throw error }
            if out.frameLength > 0 {
                samples.append(contentsOf: UnsafeBufferPointer(start: out.floatChannelData![0], count: Int(out.frameLength)))
            }
            if status == .endOfStream || status == .error { break }
        }
        return samples
    }

    /// Reads an audio file at `path` as 16 kHz mono float samples in [-1, 1).
    public static func load16kMono(path: String) throws -> [Float] {
        try load16kMono(url: URL(fileURLWithPath: path))
    }

    /// Converts signed 16-bit little-endian 16 kHz mono PCM bytes into normalized float samples in [-1, 1).
    /// The bytes may start at any address (a slice of a larger buffer, say); a trailing odd byte is ignored.
    public static func fromPCM16(_ data: Data) -> [Float] {
        let count = data.count / MemoryLayout<Int16>.size
        guard count > 0 else { return [] }
        var out = [Float](repeating: 0, count: count)
        let scale: Float = 1.0 / 32768.0
        data.withUnsafeBytes { raw in
            for i in 0..<count {
                out[i] = Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: i * 2, as: Int16.self))) * scale
            }
        }
        return out
    }

    /// The samples in 32-bit little-endian float 16 kHz mono PCM bytes. As in `fromPCM16`, they may start at any address,
    /// and up to three trailing bytes are ignored.
    public static func fromPCMFloat32(_ data: Data) -> [Float] {
        let count = data.count / MemoryLayout<UInt32>.size
        guard count > 0 else { return [] }
        var out = [Float](repeating: 0, count: count)
        data.withUnsafeBytes { raw in
            for i in 0..<count {
                let bits = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self))
                out[i] = Float(bitPattern: bits)
            }
        }
        return out
    }
}
