import Foundation
import Metal
import XCTest

@testable import CohereMetal

final class AlignmentHeadsTests: XCTestCase {
    private func values(_ n: Int, salt: Int = 0, scale: Float = 0.25) -> [Float] {
        (0..<n).map { Float(($0 * 37 + salt) % 251 - 125) / 128 * scale }
    }

    /// Builds a minimal valid `Model` bundle on disk for Nano (768) or 2.15B (1280).
    /// Non-alignment encoder/decoder entries overlap at offset 0 (zero-filled), while alignment tensors
    /// are written cleanly at distinct aligned offsets so `AlignmentHeads` runs end-to-end on GPU.
    private func makeSyntheticBundle(
        encoderLayers: Int, encoderDim: Int, encoderFFN: Int, decoderLayers: Int,
        boundaryLayer: Int, includeAlignment: Bool, classes: Int = 128
    ) throws -> (folder: URL, weights: [String: [Float]]) {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("cohere-align-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let D = encoderDim, F = encoderFFN, L = encoderLayers, DL = decoderLayers
        let DD = 1024, H = 128, FD = 3072, V = 16384
        let qkvDec = (8 + 2 * 4) * H

        // All required non-alignment tensors overlap at offset 0 in a zero region sized to the largest tensor.
        // Largest is `dec.embed` [16384, 1024] f16 = 32 MiB.
        var tensors: [String: [String: Any]] = [:]
        func dummy(_ name: String, _ shape: [Int], _ dtype: String) {
            tensors[name] = ["offset": 0, "shape": shape, "dtype": dtype]
        }
        dummy("mel.filters", [128, 257], "f32")
        dummy("mel.window", [400], "f32")
        dummy("sub.conv0.w", [256, 9], "f32"); dummy("sub.conv0.b", [256], "f32")
        dummy("sub.dw1.w", [256, 9], "f32"); dummy("sub.dw1.b", [256], "f32")
        dummy("sub.dw2.w", [256, 9], "f32"); dummy("sub.dw2.b", [256], "f32")
        dummy("sub.pw1.w", [256, 256], "f16"); dummy("sub.pw1.b", [256], "f32")
        dummy("sub.pw2.w", [256, 256], "f16"); dummy("sub.pw2.b", [256], "f32")
        dummy("sub.out.w", [D, 4096], "f16"); dummy("sub.out.b", [D], "f32")
        for i in 0..<L {
            let p = "enc.\(i)."
            for n in ["norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"] { dummy(p + n, [D], "f32") }
            for ff in ["ff1", "ff2"] {
                dummy(p + "\(ff).gu.w", [2 * F, D], "i8"); dummy(p + "\(ff).gu.w.s", [2 * F], "f32"); dummy(p + "\(ff).gu.b", [2 * F], "f32")
                dummy(p + "\(ff).down.w", [D, F], "i8"); dummy(p + "\(ff).down.w.s", [D], "f32"); dummy(p + "\(ff).down.b", [D], "f32")
            }
            dummy(p + "attn.qkv.w", [3 * D, D], "i8"); dummy(p + "attn.qkv.w.s", [3 * D], "f32")
            dummy(p + "attn.o.w", [D, D], "i8"); dummy(p + "attn.o.w.s", [D], "f32"); dummy(p + "attn.o.b", [D], "f32")
            dummy(p + "attn.qn", [D / 8], "f32"); dummy(p + "attn.kn", [D / 8], "f32")
            dummy(p + "conv.pw1.w", [2 * D, D], "i8"); dummy(p + "conv.pw1.w.s", [2 * D], "f32"); dummy(p + "conv.pw1.b", [2 * D], "f32")
            dummy(p + "conv.dw.w", [D, 9], "f32"); dummy(p + "conv.dw.b", [D], "f32")
            dummy(p + "conv.pw2.w", [D, D], "i8"); dummy(p + "conv.pw2.w.s", [D], "f32"); dummy(p + "conv.pw2.b", [D], "f32")
        }
        dummy("enc.out_norm", [D], "f32")
        dummy("dec.embed", [V, DD], "f16"); dummy("dec.norm", [DD], "f32")
        for i in 0..<DL {
            let p = "dec.\(i)."
            for n in ["input_layernorm", "post_attention_layernorm", "final_layernorm"] { dummy(p + n, [DD], "f32") }
            dummy(p + "self.qkv.w", [qkvDec, DD], "f16"); dummy(p + "self.o.w", [DD, DD], "f16")
            dummy(p + "self.qn", [H], "f32"); dummy(p + "self.kn", [H], "f32")
            dummy(p + "cross.q.w", [DD, DD], "f16"); dummy(p + "cross.o.w", [DD, DD], "f16")
            dummy(p + "cross.kv.w", [2 * 8 * H, D], "f16")
            dummy(p + "cross.qn", [H], "f32"); dummy(p + "cross.kn", [H], "f32")
            dummy(p + "mlp.gu.w", [2 * FD, DD], "f16"); dummy(p + "mlp.down.w", [DD, FD], "f16")
        }

        let page = Int(getpagesize())
        var offset = ((V * DD * 2) + page - 1) & ~(page - 1)
        var tail = Data()
        var recorded: [String: [Float]] = [:]

        func put(_ name: String, _ shape: [Int], _ dtype: String, _ vals: [Float]) {
            let pad = (256 - (offset % 256)) % 256
            if pad > 0 { tail.append(Data(count: pad)); offset += pad }
            tensors[name] = ["offset": offset, "shape": shape, "dtype": dtype]
            recorded[name] = vals
            if dtype == "f16" {
                let h = vals.map(Float16.init)
                recorded[name] = h.map(Float.init)
                h.withUnsafeBytes { tail.append($0.bindMemory(to: UInt8.self)) }
                offset += h.count * 2
            } else {
                vals.withUnsafeBytes { tail.append($0.bindMemory(to: UInt8.self)) }
                offset += vals.count * 4
            }
        }

        if includeAlignment {
            put("align.ctc.w", [classes, D], "f16", values(classes * D, salt: 3, scale: 0.1))
            put("align.ctc.b", [classes], "f32", values(classes, salt: 5, scale: 0.2))
            put("align.proj.enc.w", [256, D], "f16", values(256 * D, salt: 7, scale: 0.1))
            put("align.proj.enc.b", [256], "f32", values(256, salt: 11, scale: 0.2))
            put("align.proj.sub", [8, 256], "f32", values(8 * 256, salt: 13, scale: 0.2))
            put("align.proj.mel.w", [256, 640], "f16", values(256 * 640, salt: 17, scale: 0.1))
            put("align.proj.mel.b", [256], "f32", values(256, salt: 19, scale: 0.2))
            for b in 0..<4 {
                let o = "align.wb.\(b)."
                put(o + "norm.w", [256], "f32", values(256, salt: 23 + b, scale: 0.2).map { $0 + 1.0 })
                put(o + "norm.b", [256], "f32", values(256, salt: 29 + b, scale: 0.1))
                put(o + "conv.w", [256, 1280], "f16", values(256 * 1280, salt: 31 + b, scale: 0.05))
                put(o + "conv.b", [256], "f32", values(256, salt: 37 + b, scale: 0.1))
                put(o + "pw.w", [256, 256], "f16", values(256 * 256, salt: 41 + b, scale: 0.05))
                put(o + "pw.b", [256], "f32", values(256, salt: 43 + b, scale: 0.1))
            }
            put("align.cls.w", [2, 256], "f32", values(2 * 256, salt: 47, scale: 0.2))
            put("align.cls.b", [2], "f32", [0.1, -0.2])
        }

        let endPad = (page - (offset % page)) % page
        if endPad > 0 { tail.append(Data(count: endPad)); offset += endPad }

        let weightsURL = dir.appendingPathComponent("weights.bin")
        FileManager.default.createFile(atPath: weightsURL.path, contents: nil)
        let fh = try FileHandle(forWritingTo: weightsURL)
        let baseLen = ((V * DD * 2) + page - 1) & ~(page - 1)
        try fh.truncate(atOffset: UInt64(baseLen))
        try fh.seek(toOffset: UInt64(baseLen))
        try fh.write(contentsOf: tail)
        try fh.close()

        var config: [String: Any] = [
            "model": D == 768 ? "CohereLabs/cohere-transcribe-2.0-nano" : "CohereLabs/cohere-transcribe-2.0",
            "mel": [
                "n_fft": 512, "hop": 160, "win": 400, "bins": 128,
                "preemphasis": 0.97, "log_guard": pow(2.0, -24.0), "norm_eps": 1e-5,
                "max_clip_s": 35.0, "overlap_s": 0.0, "min_energy_window": 1600,
            ],
            "encoder": [
                "layers": L, "dim": D, "heads": 8, "ffn": F, "conv_kernel": 9,
                "eps": 2.44140625e-10, "rope_theta": 10000.0,
            ],
            "decoder": [
                "layers": DL, "dim": DD, "heads": 8, "kv_heads": 4, "head_dim": H, "ffn": FD,
                "vocab": V, "eps": 2.44140625e-10, "rope_theta": 10000.0, "max_positions": 4096,
            ],
            "eos": 3,
            "max_length": 352,
            "prompts": ["en": ["clean": [13764, 7, 4, 5]]],
        ]
        if includeAlignment {
            config["align"] = [
                "ctc_layer": 8, "boundary_layer": boundaryLayer,
                "classes": classes, "blank": classes - 1,
                "hidden": 256, "kernel": 5, "subsampling": 8,
                "dilations": [1, 2, 4, 8], "window": 48, "min_duration": 6,
                "penalty": 0.05, "norm_eps": 1e-5,
            ]
        }
        let indexData = try JSONSerialization.data(withJSONObject: ["config": config, "tensors": tensors])
        try indexData.write(to: dir.appendingPathComponent("index.json"))
        return (dir, recorded)
    }

    func testAlignmentHeadsRunOn2BAndMatchCTCReference() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device required") }
        let gpu = try GPU()

        for spec in [
            (layers: 24, dim: 768, ffn: 2304, dec: 4, boundary: 18),
            (layers: 48, dim: 1280, ffn: 3840, dec: 8, boundary: 24),
        ] {
            let classes = 128
            let (folder, weights) = try makeSyntheticBundle(
                encoderLayers: spec.layers, encoderDim: spec.dim, encoderFFN: spec.ffn,
                decoderLayers: spec.dec, boundaryLayer: spec.boundary, includeAlignment: true, classes: classes)
            defer { try? FileManager.default.removeItem(at: folder) }

            let model = try Model(device: gpu.device, folder: folder)
            let heads = try AlignmentHeads(gpu: gpu, model: model)

            let T = 24
            let T3 = (T + 7) / 8
            let x8 = values(T3 * spec.dim, salt: 101, scale: 0.5)
            let xB = values(T3 * spec.dim, salt: 211, scale: 0.5)
            let mel = values(T * 128, salt: 307, scale: 1.0)
            let stats = (0..<128).map { _ in SIMD2<Float>(0.0, 1.0) }

            let x8Buf = x8.withUnsafeBytes { gpu.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
            let xBBuf = xB.withUnsafeBytes { gpu.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
            let melBuf = mel.withUnsafeBytes { gpu.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
            let statsBuf = stats.withUnsafeBytes { gpu.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }

            let cb = gpu.queue.makeCommandBuffer()!
            let pass = Pass(cb, profiler: nil)
            heads.capture(pass, layer: 8, x: x8Buf, rows: T3)
            heads.capture(pass, layer: spec.boundary, x: xBBuf, rows: T3)
            heads.encode(pass, T: T, T3: T3, mel: melBuf, melStats: statsBuf)
            pass.end()
            cb.commit()
            cb.waitUntilCompleted()
            if let err = cb.error { throw err }
            XCTAssertEqual(cb.status, .completed)

            // Verify CTC logits and LSE against CPU fp32 reference on fp16-rounded inputs/weights.
            let ctcW = weights["align.ctc.w"]!
            let ctcB = weights["align.ctc.b"]!
            let x8h = x8.map { Float(Float16($0)) }
            let gotLogits = heads.logits.contents().assumingMemoryBound(to: Float.self)
            let gotLSE = heads.lse.contents().assumingMemoryBound(to: Float.self)
            var maxLogitErr: Float = 0
            for t in 0..<T3 {
                var rowMax: Float = -.infinity
                var expectedRow = [Float](repeating: 0, count: classes)
                for c in 0..<classes {
                    var acc = ctcB[c]
                    for k in 0..<spec.dim { acc += x8h[t * spec.dim + k] * ctcW[c * spec.dim + k] }
                    expectedRow[c] = acc
                    rowMax = max(rowMax, acc)
                    maxLogitErr = max(maxLogitErr, abs(gotLogits[t * classes + c] - acc))
                }
                let expectedLSE = rowMax + log(expectedRow.reduce(Float(0)) { $0 + exp($1 - rowMax) })
                XCTAssertEqual(gotLSE[t], expectedLSE, accuracy: 0.02, "LSE D=\(spec.dim) t=\(t)")
            }
            XCTAssertLessThan(maxLogitErr, 0.02, "CTC logits D=\(spec.dim)")

            // Verify boundary logits are finite, non-trivial, and respond to the captured boundary-layer input.
            let gotBounds = heads.bounds.contents().assumingMemoryBound(to: Float.self)
            var firstBounds = [Float](repeating: 0, count: T * 2)
            for i in 0..<(T * 2) {
                XCTAssertTrue(gotBounds[i].isFinite, "boundary logit finite D=\(spec.dim) i=\(i)")
                firstBounds[i] = gotBounds[i]
            }

            let xB2 = values(T3 * spec.dim, salt: 509, scale: 0.5)
            let xB2Buf = xB2.withUnsafeBytes { gpu.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
            let cb2 = gpu.queue.makeCommandBuffer()!
            let pass2 = Pass(cb2, profiler: nil)
            heads.capture(pass2, layer: 8, x: x8Buf, rows: T3)
            heads.capture(pass2, layer: spec.boundary, x: xB2Buf, rows: T3)
            heads.encode(pass2, T: T, T3: T3, mel: melBuf, melStats: statsBuf)
            pass2.end()
            cb2.commit()
            cb2.waitUntilCompleted()
            if let err = cb2.error { throw err }

            var maxDelta: Float = 0
            for i in 0..<(T * 2) {
                XCTAssertTrue(gotBounds[i].isFinite, "second-pass boundary logit finite D=\(spec.dim) i=\(i)")
                maxDelta = max(maxDelta, abs(gotBounds[i] - firstBounds[i]))
            }
            XCTAssertGreaterThan(maxDelta, 1e-3, "boundary logits should depend on captured layer-\(spec.boundary) input (D=\(spec.dim))")
        }
    }

    func testMissing2BAlignmentHeadsGivesExportHint() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device required") }
        let gpu = try GPU()
        let (folder, _) = try makeSyntheticBundle(
            encoderLayers: 48, encoderDim: 1280, encoderFFN: 3840, decoderLayers: 8,
            boundaryLayer: 24, includeAlignment: false)
        defer { try? FileManager.default.removeItem(at: folder) }

        let model = try Model(device: gpu.device, folder: folder)
        XCTAssertThrowsError(try AlignmentHeads(gpu: gpu, model: model)) { error in
            let msg = "\(error)"
            XCTAssertTrue(msg.contains("--encoder-quant q8"), "expected 2.15B export hint, got: \(msg)")
        }
    }
}
