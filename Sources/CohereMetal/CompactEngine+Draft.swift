import Foundation
import Metal

/// Checks a guessed transcript many tokens at a time (Draft.metal), with the weights the one-token steps already use.
final class DraftChecker {
    /// A guess shorter than this isn't worth a round.
    static let shortest = 4
    /// Rows of one round: the last settled token, then guessed ones. A multiple of 16.
    let rows: Int
    private struct Mat {
        let m: CompactEngine.PackedDecMat
        let n, k, simdgroups: Int
        let paired: Bool
        let pipe: MTLComputePipelineState
    }
    private struct Layer { let qkv, selfO, crossQ, crossO, gateUp, down: Mat }
    private let layers: [Layer]
    private let head: Mat
    private let normed, plain, choose, start, accept: MTLComputePipelineState
    private let x, input, sums, wide, attn, scores, choices: MTLBuffer
    let guess, round: MTLBuffer
    /// Threadgroup counts of a round's dispatches, which the GPU zeroes when there's nothing left to check.
    private let grids: MTLBuffer
    private let gridSizes: [MTLSize]

    static func compileKernels(_ device: MTLDevice) throws -> MTLLibrary {
        guard let url = Bundle.module.url(forResource: "Draft", withExtension: "metal") else { throw EngineError.missingKernels }
        return try device.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: GPU.metal4Options())
    }

    init(_ engine: CompactEngine, rows: Int = 32) throws {
        precondition(rows % 16 == 0)
        self.rows = rows
        let dev = engine.gpu.device, dc = engine.cfg.decoder
        let lib = try Self.compileKernels(dev)
        func pipeline(_ name: String, epi: Engine.Epi = .store, normed: Bool = false) throws -> MTLComputePipelineState {
            let constants = MTLFunctionConstantValues()
            var e = epi.rawValue, n = normed
            constants.setConstantValue(&e, type: .int, index: 0)
            constants.setConstantValue(&n, type: .bool, index: 1)
            return try dev.makeComputePipelineState(function: lib.makeFunction(name: name, constantValues: constants))
        }
        func mat(_ m: CompactEngine.PackedDecMat, _ n: Int, _ k: Int, _ epi: Engine.Epi) throws -> Mat {
            // Narrow matrices make few tiles, so more simdgroups share each one.
            let sgs = n <= 1024 ? 8 : 4
            return try Mat(m: m, n: n, k: k, simdgroups: sgs, paired: epi == .swiglu, pipe: pipeline("draft_gemm_\(sgs)", epi: epi))
        }
        let d = dc.dim
        layers = try engine.decLayers.map { l in
            try Layer(qkv: mat(l.qkv, 2 * d, d, .store), selfO: mat(l.selfO, d, d, .residual),
                      crossQ: mat(l.crossQ, d, d, .store), crossO: mat(l.crossO, d, d, .residual),
                      gateUp: mat(l.gateUp, dc.ffn, d, .swiglu), down: mat(l.down, d, dc.ffn, .residual))
        }
        head = try mat(engine.decHead, dc.vocab, d, .float)
        normed = try pipeline("draft_input", normed: true)
        plain = try pipeline("draft_input")
        choose = try pipeline("draft_choices")
        start = try pipeline("draft_start")
        accept = try pipeline("draft_accept")
        func b(_ bytes: Int, _ o: MTLResourceOptions = .storageModePrivate) -> MTLBuffer { dev.makeBuffer(length: bytes, options: o)! }
        x = b(rows * d * 4)
        input = b(rows * dc.ffn * 2)
        sums = b(rows * dc.ffn / 32 * 4)
        wide = b(rows * dc.ffn * 2)
        attn = b(rows * d * 2)
        scores = b(rows * dc.vocab * 4)
        choices = b(rows * 8)
        guess = b(engine.maxLen * 4, .storageModeShared)
        round = b(64, .storageModeShared)
        gridSizes = [MTLSize(width: rows, height: 1, depth: 1), MTLSize(width: dc.heads, height: rows, depth: 1),
                     MTLSize(width: dc.heads + dc.kv_heads, height: rows, depth: 1)]
            + [d, 2 * d, dc.ffn, dc.vocab].map { MTLSize(width: $0 / 32, height: rows / 16, depth: 1) }
        grids = b(gridSizes.count * 12, .storageModeShared)
    }

    private func dispatch(_ e: MTLComputeCommandEncoder, _ width: Int, _ height: Int = 1, threads: Int) {
        let slot = gridSizes.firstIndex { $0.width == width && $0.height == height }!
        e.dispatchThreadgroups(indirectBuffer: grids, indirectBufferOffset: slot * 12, threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    /// Call before `encodeStart`, with the decoder state set for the prompt.
    func prepare(guess tokens: [Int], prompt: Int, maxSteps: Int) {
        let g = guess.contents().assumingMemoryBound(to: Int32.self)
        let n = min(tokens.count, guess.length / 4)
        for i in 0..<n { g[i] = Int32(tokens[i]) }
        let r = round.contents().assumingMemoryBound(to: Int32.self)
        for i in 0..<16 { r[i] = 0 }
        r[0] = Int32(rows); r[1] = Int32(prompt - 1); r[3] = Int32(n); r[4] = Int32(prompt + maxSteps - 1)
        let g3 = grids.contents().assumingMemoryBound(to: UInt32.self)
        for (i, size) in gridSizes.enumerated() {
            g3[3 * i] = UInt32(size.width); g3[3 * i + 1] = UInt32(size.height); g3[3 * i + 2] = 1
        }
        round.contents().storeBytes(of: Float.infinity, toByteOffset: 36, as: Float.self)
    }
    var rounds: Int { Int(round.contents().load(fromByteOffset: 28, as: Int32.self)) }
    var accepted: Int { Int(round.contents().load(fromByteOffset: 32, as: Int32.self)) }

    func encodeStart(_ engine: CompactEngine, _ pass: Pass) {
        let e = pass.begin("draft start")
        e.setComputePipelineState(start)
        e.setBuffer(round, offset: 0, index: 0); e.setBuffer(engine.state, offset: 0, index: 1)
        e.setBuffer(engine.tokens, offset: 0, index: 2); e.setBuffer(guess, offset: 0, index: 3)
        let one = MTLSize(width: 1, height: 1, depth: 1)
        e.dispatchThreads(one, threadsPerThreadgroup: one)
    }

    /// The embeddings of the last `rows` tokens up to the decoder's position.
    func encodeEmbedding(_ engine: CompactEngine, _ pass: Pass, rows: Int, into out: MTLBuffer) {
        var m = Int32(rows)
        let e = pass.begin("draft embed")
        e.setComputePipelineState(engine.decEmbedPipe)
        e.setBuffer(engine.decHead.buffer, offset: engine.decHead.codesOff, index: 0)
        e.setBuffer(engine.decHead.buffer, offset: engine.decHead.scalesOff, index: 1)
        e.setBuffer(engine.tokens, offset: 0, index: 2); e.setBuffer(out, offset: 0, index: 3)
        e.setBuffer(engine.state, offset: 0, index: 4); e.setBytes(&m, length: 4, index: 5)
        e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encodeRound(_ engine: CompactEngine, _ pass: Pass, frames: Int) {
        let dc = engine.cfg.decoder, d = dc.dim
        var m = Int32(rows), eps = Float(dc.eps), s = Int32(frames), stride = Int32(engine.maxT3)

        /// Y = X W^T. X is the residual stream, normalised by the weights at `norm`, or else fp16 activations.
        func multiply(_ w: Mat, _ from: MTLBuffer, norm: Int? = nil, to: MTLBuffer) {
            var e = pass.begin("draft input")
            var k = Int32(w.k), dims = (Int32(w.n), Int32(w.k))
            e.setComputePipelineState(norm == nil ? plain : normed)
            e.setBuffer(from, offset: 0, index: 0); e.setBuffer(engine.buffer, offset: norm ?? 0, index: 1)
            e.setBuffer(input, offset: 0, index: 2); e.setBuffer(sums, offset: 0, index: 3)
            e.setBytes(&k, length: 4, index: 4); e.setBytes(&eps, length: 4, index: 5); e.setBuffer(engine.state, offset: 0, index: 6)
            dispatch(e, rows, threads: 128)
            e = pass.begin("draft gemm")
            e.setComputePipelineState(w.pipe)
            e.setBuffer(input, offset: 0, index: 0); e.setBuffer(w.m.buffer, offset: w.m.codesOff, index: 1)
            e.setBuffer(w.m.buffer, offset: w.m.scalesOff, index: 2); e.setBuffer(sums, offset: 0, index: 3)
            e.setBuffer(to, offset: 0, index: 4); e.setBytes(&dims, length: 8, index: 5); e.setBuffer(engine.state, offset: 0, index: 6)
            e.setThreadgroupMemoryLength((w.simdgroups - 1) * 16 * 32 * 4 * (w.paired ? 2 : 1), index: 0)
            dispatch(e, w.n / 32, rows / 16, threads: 32 * w.simdgroups)
        }

        encodeEmbedding(engine, pass, rows: rows, into: x)
        var e: MTLComputeCommandEncoder
        for (l, w) in zip(engine.decLayers, layers) {
            multiply(w.qkv, x, norm: l.inputNorm, to: wide)
            e = pass.begin("draft prep")
            e.setComputePipelineState(engine.decPrep)
            e.setBuffer(wide, offset: 0, index: 0); e.setBuffer(engine.buffer, offset: l.qNorm, index: 1)
            e.setBuffer(engine.buffer, offset: l.kNorm, index: 2); e.setBuffer(engine.decCosSin, offset: 0, index: 3)
            e.setBuffer(engine.cacheK, offset: l.cache, index: 4); e.setBuffer(engine.cacheV, offset: l.cache, index: 5)
            e.setBuffer(engine.state, offset: 0, index: 6); e.setBytes(&eps, length: 4, index: 7); e.setBytes(&m, length: 4, index: 8)
            dispatch(e, dc.heads + dc.kv_heads, rows, threads: 32)
            e = pass.begin("draft self attention")
            e.setComputePipelineState(engine.decSelfAttn)
            e.setBuffer(wide, offset: 0, index: 0); e.setBuffer(engine.cacheK, offset: l.cache, index: 1)
            e.setBuffer(engine.cacheV, offset: l.cache, index: 2); e.setBuffer(attn, offset: 0, index: 3)
            e.setBuffer(engine.state, offset: 0, index: 4); e.setBytes(&m, length: 4, index: 5)
            dispatch(e, dc.heads, rows, threads: 128)
            multiply(w.selfO, attn, to: x)
            multiply(w.crossQ, x, norm: l.crossNorm, to: wide)
            e = pass.begin("draft cross attention")
            e.setComputePipelineState(engine.decCrossAttn)
            e.setBuffer(wide, offset: 0, index: 0); e.setBuffer(engine.buffer, offset: l.crossQNorm, index: 1)
            e.setBuffer(engine.crossKV, offset: l.crossKV, index: 2); e.setBuffer(attn, offset: 0, index: 3)
            e.setBuffer(engine.state, offset: 0, index: 4); e.setBytes(&s, length: 4, index: 5)
            e.setBytes(&eps, length: 4, index: 6); e.setBytes(&stride, length: 4, index: 7)
            dispatch(e, dc.heads, rows, threads: 256)
            multiply(w.crossO, attn, to: x)
            multiply(w.gateUp, x, norm: l.mlpNorm, to: wide)
            multiply(w.down, wide, to: x)
        }
        multiply(head, x, norm: engine.decFinalNorm, to: scores)
        e = pass.begin("draft choices")
        var vocab = Int32(dc.vocab)
        e.setComputePipelineState(choose)
        e.setBuffer(scores, offset: 0, index: 0); e.setBuffer(choices, offset: 0, index: 1)
        e.setBytes(&vocab, length: 4, index: 2); e.setBuffer(engine.state, offset: 0, index: 3)
        dispatch(e, rows, threads: 256)
        e = pass.begin("draft accept")
        e.setComputePipelineState(accept)
        e.setBuffer(round, offset: 0, index: 0); e.setBuffer(engine.state, offset: 0, index: 1)
        e.setBuffer(engine.tokens, offset: 0, index: 2); e.setBuffer(guess, offset: 0, index: 3)
        e.setBuffer(choices, offset: 0, index: 4); e.setBuffer(grids, offset: 0, index: 5)
        let one = MTLSize(width: 1, height: 1, depth: 1)
        e.dispatchThreads(one, threadsPerThreadgroup: one)
    }
}

extension CompactEngine {
    /// Made on first use. Nil when the decoder isn't in the 4-bit layout (some of the experimental models).
    func checker() throws -> DraftChecker? {
        if let draftChecker { return draftChecker }
        let ready = entries.allSatisfy { name, e in
            !(name.hasPrefix("dec.") && name.hasSuffix(".w") && !name.contains(".cross.kv")) && name != "dec.embed"
                || e.dtype == "q4_g32" || e.dtype.hasPrefix("tr")
        }
        guard ready else { return nil }
        draftChecker = try DraftChecker(self)
        return draftChecker
    }

    public func prepareGuesses() throws { _ = try checker() }

    public func transcribe(_ audio: [Float], mode: Engine.Mode, language: String, guess: [Int]) throws
        -> (text: String, tokens: [Int], timing: Engine.Timing) {
        let chunks = chunks(audio)
        // A guess is for one chunk.
        guard chunks.count == 1, Engine.peakAmplitude(audio[...]) >= Engine.silencePeakThreshold else {
            let r = try transcribeChunks(chunks, mode: mode, language: language)
            return (r.text, [], r.timing)
        }
        let r = try decodeChunk(chunks[0], mode: mode, language: language, guess: guess)
        let text = detok.decode(r.ids)
        if needsRecovery(chunks[0], text: text, hitCap: r.hitCap, depth: 0) {
            let halves = try recover(chunks[0], mode: mode, language: language, depth: 0, spent: r.timing)
            return (halves.0, [], halves.1)
        }
        return (text, r.ids.last == cfg.eos ? r.ids.dropLast() : r.ids, r.timing)
    }
}
