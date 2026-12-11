import Foundation
import Metal

final class CompactBeamState {
    static let maxBeams = 4
    static let numSlots = 8
    let headFloat: CompactEngine.PackedDecMat
    let decNextMarginQ4: MTLComputePipelineState
    let copyKVBeam: MTLComputePipelineState
    let logitsShared: MTLBuffer
    let marginsBuf: MTLBuffer
    let isWordBuf: MTLBuffer
    let beamK: [MTLBuffer]
    let beamV: [MTLBuffer]
    let beamLogits: [MTLBuffer]
    let beamTokens: [MTLBuffer]
    let beamState: [MTLBuffer]

    init(engine: CompactEngine) throws {
        let gpu = engine.gpu
        let dc = engine.cfg.decoder
        let K = dc.dim
        let pipe = try gpu.pipeline("gemv_q4_r2", ints: [0: Engine.Epi.float.rawValue, 7: Int32(K / 32)],
                                    bools: [2: true, 4: true, 5: true, 6: false])
        let tgBytes = (16 * (K / 32 + 1) + K / 32 + 8) * 4
        headFloat = CompactEngine.PackedDecMat(codesOff: engine.decHead.codesOff, scalesOff: engine.decHead.scalesOff,
                                               pipe: pipe, perGroup: 16, threads: 256, tgBytes: tgBytes,
                                               multiPipe: engine.decHead.multiPipe, multiPerGroup: 8, multiThreads: 256)
        decNextMarginQ4 = try gpu.device.makeComputePipelineState(function: engine.compactLib.makeFunction(name: "dec_next_margin_q4")!)
        copyKVBeam = try gpu.pipeline("copy_kv_beam")

        var isWord = [UInt8](repeating: 1, count: dc.vocab)
        let vocabURL = engine.folder.appendingPathComponent("vocab.json")
        if let data = try? Data(contentsOf: vocabURL),
           let pieces = try? JSONDecoder().decode([String].self, from: data) {
            for (i, s) in pieces.enumerated() where i < dc.vocab {
                if i == engine.cfg.eos { isWord[i] = 1; continue }
                let hasAlnum = s.unicodeScalars.contains { CharacterSet.alphanumerics.contains($0) }
                isWord[i] = hasAlnum ? 1 : 0
            }
        }
        let dev = gpu.device
        isWordBuf = dev.makeBuffer(bytes: isWord, length: dc.vocab, options: .storageModeShared)!
        logitsShared = dev.makeBuffer(length: dc.vocab * 4, options: .storageModeShared)!
        marginsBuf = dev.makeBuffer(length: engine.maxLen * 4, options: .storageModeShared)!
        let kvBytes = dc.layers * dc.kv_heads * engine.maxLen * dc.head_dim * 2
        beamK = (0..<Self.numSlots).map { _ in dev.makeBuffer(length: kvBytes, options: .storageModePrivate)! }
        beamV = (0..<Self.numSlots).map { _ in dev.makeBuffer(length: kvBytes, options: .storageModePrivate)! }
        beamLogits = (0..<Self.maxBeams).map { _ in dev.makeBuffer(length: dc.vocab * 4, options: .storageModeShared)! }
        beamTokens = (0..<Self.maxBeams).map { _ in dev.makeBuffer(length: engine.maxLen * 4, options: .storageModeShared)! }
        beamState = (0..<Self.maxBeams).map { _ in dev.makeBuffer(length: 32, options: .storageModeShared)! }
    }
}

extension CompactEngine {
    /// Builds the beam search's pipelines and buffers, which the first `transcribeBeam` call builds otherwise.
    public func prepareBeamSearch() throws {
        if beamState == nil { beamState = try CompactBeamState(engine: self) }
    }

    /// Word-only uncertainty-gated length-normalized micro-beam search on CompactEngine (requires q4_g32 decoder).
    /// `maxBeamTokens` and `isCancelled` work as in `Engine.transcribeBeam`.
    public func transcribeBeam(_ audio: [Float], mode: Engine.Mode = .clean, language: String = "en",
                               beamWidth: Int = 4, marginTau: Float = 0.5, lengthAlpha: Double = 0.8,
                               maxBeamTokens: Int? = nil, isCancelled: () -> Bool = { false }) throws -> Engine.BeamResult {
        try prepareBeamSearch()
        let limit = Int((cfg.mel.max_clip_s - cfg.mel.overlap_s) * 16000)
        let chunks = audio.count <= limit ? [audio[...]] : Engine.split(audio, config: cfg.mel)
        var texts: [String] = [], greedyTexts: [String] = []
        var minMargin: Float = 1e9, anyBeam = false
        var totalTiming = Engine.Timing()
        var tokens = 0
        var reachedEnd = true
        for chunk in chunks {
            guard Engine.peakAmplitude(chunk) >= Engine.silencePeakThreshold else { continue }
            if isCancelled() { throw CancellationError() }
            let r = try transcribeChunkBeam(chunk, mode: mode, language: language, beamWidth: beamWidth, marginTau: marginTau,
                                            lengthAlpha: lengthAlpha, maxBeamTokens: maxBeamTokens, isCancelled: isCancelled)
            totalTiming.add(r.timing)
            tokens += r.tokens
            reachedEnd = reachedEnd && r.reachedEnd
            if !r.text.isEmpty { texts.append(r.text) }
            if !r.greedyText.isEmpty { greedyTexts.append(r.greedyText) }
            if r.minMargin < minMargin { minMargin = r.minMargin }
            if r.didBeam { anyBeam = true }
        }
        let sep = Engine.separator(language)
        return Engine.BeamResult(text: texts.joined(separator: sep), greedyText: greedyTexts.joined(separator: sep),
                                 minMargin: minMargin, didBeam: anyBeam, timing: totalTiming, tokens: tokens, reachedEnd: reachedEnd)
    }

    private func encodeGreedyMarginSteps(_ sp: Pass, bs: CompactBeamState, count: Int, S: Int, firstRows: Int) {
        let dc = cfg.decoder, DD = dc.dim
        let qkvN = (dc.heads + 2 * dc.kv_heads) * dc.head_dim
        var sBytes = Int32(S), dEps = Float(dc.eps), maxT3B = Int32(maxT3)
        var vocabBytes = Int32(dc.vocab), numIndirect = Int32(10)
        for s in 0..<count {
            let rows = s == 0 ? firstRows : 1
            var M = Int32(rows)
            let heads = MTLSize(width: dc.heads, height: rows, depth: 1)
            for l in decLayers {
                gemvNF(sp, l.qkv, x: xd, out: dqkv, N: qkvN, K: DD, rows: rows, norm: l.inputNorm, indirectSlot: 0)
                if rows == 1 {
                    let e = sp.begin("self_attn_one")
                    e.setComputePipelineState(decSelfAttnOne)
                    e.setBuffer(dqkv, offset: 0, index: 0); e.setBuffer(buffer, offset: l.qNorm, index: 1)
                    e.setBuffer(buffer, offset: l.kNorm, index: 2); e.setBuffer(decCosSin, offset: 0, index: 3)
                    e.setBuffer(cacheK, offset: l.cache, index: 4); e.setBuffer(cacheV, offset: l.cache, index: 5)
                    e.setBuffer(state, offset: 0, index: 6); e.setBytes(&dEps, length: 4, index: 7); e.setBuffer(dah, offset: 0, index: 8)
                    e.dispatchThreadgroups(indirectBuffer: indirectArgs, indirectBufferOffset: 1 * 12, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                } else {
                    var e = sp.begin("dec_prep")
                    e.setComputePipelineState(decPrep)
                    e.setBuffer(dqkv, offset: 0, index: 0); e.setBuffer(buffer, offset: l.qNorm, index: 1)
                    e.setBuffer(buffer, offset: l.kNorm, index: 2); e.setBuffer(decCosSin, offset: 0, index: 3)
                    e.setBuffer(cacheK, offset: l.cache, index: 4); e.setBuffer(cacheV, offset: l.cache, index: 5)
                    e.setBuffer(state, offset: 0, index: 6); e.setBytes(&dEps, length: 4, index: 7); e.setBytes(&M, length: 4, index: 8)
                    e.dispatchThreadgroups(MTLSize(width: dc.heads + dc.kv_heads, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    e = sp.begin("dec_self_attn")
                    e.setComputePipelineState(decSelfAttn)
                    e.setBuffer(dqkv, offset: 0, index: 0); e.setBuffer(cacheK, offset: l.cache, index: 1)
                    e.setBuffer(cacheV, offset: l.cache, index: 2); e.setBuffer(dah, offset: 0, index: 3)
                    e.setBuffer(state, offset: 0, index: 4); e.setBytes(&M, length: 4, index: 5)
                    e.dispatchThreadgroups(heads, threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                gemvNF(sp, l.selfO, x: dah, out: xd, N: DD, K: DD, rows: rows, indirectSlot: 2)
                gemvNF(sp, l.crossQ, x: xd, out: dq, N: DD, K: DD, rows: rows, norm: l.crossNorm, indirectSlot: 3)
                let ec = sp.begin("dec_cross_attn")
                ec.setComputePipelineState(decCrossAttn)
                ec.setBuffer(dq, offset: 0, index: 0); ec.setBuffer(buffer, offset: l.crossQNorm, index: 1)
                ec.setBuffer(crossKV, offset: l.crossKV, index: 2); ec.setBuffer(dah, offset: 0, index: 3)
                ec.setBuffer(state, offset: 0, index: 4); ec.setBytes(&sBytes, length: 4, index: 5)
                ec.setBytes(&dEps, length: 4, index: 6); ec.setBytes(&maxT3B, length: 4, index: 7)
                if rows == 1 {
                    ec.dispatchThreadgroups(indirectBuffer: indirectArgs, indirectBufferOffset: 4 * 12, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                } else {
                    ec.dispatchThreadgroups(heads, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
                gemvNF(sp, l.crossO, x: dah, out: xd, N: DD, K: DD, rows: rows, indirectSlot: 5)
                gemvNF(sp, l.gateUp, x: xd, out: dh, N: dc.ffn, K: DD, rows: rows, norm: l.mlpNorm, indirectSlot: 6)
                gemvNF(sp, l.down, x: dh, out: xd, N: DD, K: dc.ffn, rows: rows, indirectSlot: 7)
            }
            gemvNF(sp, bs.headFloat, x: xd, xOff: (rows - 1) * DD * 4, out: bs.logitsShared,
                   N: dc.vocab, K: DD, rows: 1, norm: decFinalNorm, indirectSlot: (rows == 1 ? 8 : -1))
            let en = sp.begin("dec_next_margin_q4")
            en.setComputePipelineState(bs.decNextMarginQ4)
            en.setBuffer(bs.logitsShared, offset: 0, index: 0); en.setBuffer(tokens, offset: 0, index: 1)
            en.setBuffer(state, offset: 0, index: 2); en.setBytes(&vocabBytes, length: 4, index: 3)
            en.setBuffer(buffer, offset: decHead.codesOff, index: 4); en.setBuffer(buffer, offset: decHead.scalesOff, index: 5)
            en.setBuffer(xd, offset: 0, index: 6); en.setBuffer(indirectArgs, offset: 0, index: 7)
            en.setBytes(&numIndirect, length: 4, index: 8); en.setBuffer(bs.marginsBuf, offset: 0, index: 9)
            en.setBuffer(bs.isWordBuf, offset: 0, index: 10)
            if rows == 1 {
                en.dispatchThreadgroups(indirectBuffer: indirectArgs, indirectBufferOffset: 9 * 12, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            } else {
                en.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
        }
    }

    private func encodeOneBeamForward(_ pass: Pass, bs: CompactBeamState, kvSlot: Int, beamIdx: Int, S: Int, rows: Int) {
        let dc = cfg.decoder, DD = dc.dim
        let qkvN = (dc.heads + 2 * dc.kv_heads) * dc.head_dim
        var sBytes = Int32(S), eps = Float(dc.eps), maxT3B = Int32(maxT3), M = Int32(rows)
        let stBuf = bs.beamState[beamIdx], tokBuf = bs.beamTokens[beamIdx]
        let ckBuf = bs.beamK[kvSlot], cvBuf = bs.beamV[kvSlot], outLogits = bs.beamLogits[beamIdx]

        let ee = pass.begin("b_embed")
        ee.setComputePipelineState(decEmbedPipe)
        ee.setBuffer(buffer, offset: decHead.codesOff, index: 0); ee.setBuffer(buffer, offset: decHead.scalesOff, index: 1)
        ee.setBuffer(tokBuf, offset: 0, index: 2); ee.setBuffer(xd, offset: 0, index: 3)
        ee.setBuffer(stBuf, offset: 0, index: 4); ee.setBytes(&M, length: 4, index: 5)
        ee.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        let heads = MTLSize(width: dc.heads, height: rows, depth: 1)
        for l in decLayers {
            gemvNF(pass, l.qkv, x: xd, out: dqkv, N: qkvN, K: DD, rows: rows, norm: l.inputNorm, stateBuf: stBuf)
            if rows == 1 {
                let e = pass.begin("b_self_one"); e.setComputePipelineState(decSelfAttnOne)
                e.setBuffer(dqkv, offset: 0, index: 0); e.setBuffer(buffer, offset: l.qNorm, index: 1)
                e.setBuffer(buffer, offset: l.kNorm, index: 2); e.setBuffer(decCosSin, offset: 0, index: 3)
                e.setBuffer(ckBuf, offset: l.cache, index: 4); e.setBuffer(cvBuf, offset: l.cache, index: 5)
                e.setBuffer(stBuf, offset: 0, index: 6); e.setBytes(&eps, length: 4, index: 7); e.setBuffer(dah, offset: 0, index: 8)
                e.dispatchThreadgroups(MTLSize(width: dc.heads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            } else {
                var e = pass.begin("b_prep"); e.setComputePipelineState(decPrep)
                e.setBuffer(dqkv, offset: 0, index: 0); e.setBuffer(buffer, offset: l.qNorm, index: 1)
                e.setBuffer(buffer, offset: l.kNorm, index: 2); e.setBuffer(decCosSin, offset: 0, index: 3)
                e.setBuffer(ckBuf, offset: l.cache, index: 4); e.setBuffer(cvBuf, offset: l.cache, index: 5)
                e.setBuffer(stBuf, offset: 0, index: 6); e.setBytes(&eps, length: 4, index: 7); e.setBytes(&M, length: 4, index: 8)
                e.dispatchThreadgroups(MTLSize(width: dc.heads + dc.kv_heads, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                e = pass.begin("b_self"); e.setComputePipelineState(decSelfAttn)
                e.setBuffer(dqkv, offset: 0, index: 0); e.setBuffer(ckBuf, offset: l.cache, index: 1)
                e.setBuffer(cvBuf, offset: l.cache, index: 2); e.setBuffer(dah, offset: 0, index: 3)
                e.setBuffer(stBuf, offset: 0, index: 4); e.setBytes(&M, length: 4, index: 5)
                e.dispatchThreadgroups(heads, threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            }
            gemvNF(pass, l.selfO, x: dah, out: xd, N: DD, K: DD, rows: rows, stateBuf: stBuf)
            gemvNF(pass, l.crossQ, x: xd, out: dq, N: DD, K: DD, rows: rows, norm: l.crossNorm, stateBuf: stBuf)
            let ec = pass.begin("b_cross"); ec.setComputePipelineState(decCrossAttn)
            ec.setBuffer(dq, offset: 0, index: 0); ec.setBuffer(buffer, offset: l.crossQNorm, index: 1)
            ec.setBuffer(crossKV, offset: l.crossKV, index: 2); ec.setBuffer(dah, offset: 0, index: 3)
            ec.setBuffer(stBuf, offset: 0, index: 4); ec.setBytes(&sBytes, length: 4, index: 5)
            ec.setBytes(&eps, length: 4, index: 6); ec.setBytes(&maxT3B, length: 4, index: 7)
            ec.dispatchThreadgroups(heads, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            gemvNF(pass, l.crossO, x: dah, out: xd, N: DD, K: DD, rows: rows, stateBuf: stBuf)
            gemvNF(pass, l.gateUp, x: xd, out: dh, N: dc.ffn, K: DD, rows: rows, norm: l.mlpNorm, stateBuf: stBuf)
            gemvNF(pass, l.down, x: dh, out: xd, N: DD, K: dc.ffn, rows: rows, stateBuf: stBuf)
        }
        gemvNF(pass, bs.headFloat, x: xd, xOff: (rows - 1) * DD * 4, out: outLogits,
               N: dc.vocab, K: DD, rows: 1, norm: decFinalNorm, stateBuf: stBuf)
    }

    private func topKLogProbs(from buf: MTLBuffer, vocab: Int, k: Int) -> [(id: Int, logp: Double)] {
        let p = buf.contents().assumingMemoryBound(to: Float.self)
        var maxV: Float = -.infinity
        for i in 0..<vocab { if p[i] > maxV { maxV = p[i] } }
        var sumExp: Double = 0
        var topVals = [Float](repeating: -.infinity, count: k)
        var topIds = [Int](repeating: 0, count: k)
        for i in 0..<vocab {
            let v = p[i]
            sumExp += exp(Double(v - maxV))
            if v > topVals[k - 1] {
                var j = k - 1
                while j > 0 && v > topVals[j - 1] {
                    topVals[j] = topVals[j - 1]; topIds[j] = topIds[j - 1]; j -= 1
                }
                topVals[j] = v; topIds[j] = i
            }
        }
        let lse = Double(maxV) + log(sumExp)
        return (0..<k).map { (topIds[$0], Double(topVals[$0]) - lse) }
    }

    private func transcribeChunkBeam(_ audio: ArraySlice<Float>, mode: Engine.Mode, language: String, beamWidth: Int, marginTau: Float,
                                     lengthAlpha: Double, maxBeamTokens: Int?, isCancelled: () -> Bool) throws -> Engine.BeamResult {
        var timing = Engine.Timing()
        let T = audio.count / cfg.mel.hop
        guard T >= 2 else {
            return Engine.BeamResult(text: "", greedyText: "", minMargin: 1e9, didBeam: false, timing: timing, tokens: 0, reachedEnd: true)
        }
        guard let prompt = cfg.prompts[language]?[mode.rawValue] else { throw EngineError.badModel("unsupported lang \(language)") }
        let bs = beamState!
        let B = min(max(beamWidth, 1), CompactBeamState.maxBeams)

        let t1 = Date()
        let (cb, T3, melTime) = encodeChunkToCrossKV(audio, prompt: prompt)
        timing.mel = melTime
        let tok = tokens.contents().assumingMemoryBound(to: Int32.self)
        let st = state.contents().assumingMemoryBound(to: Int32.self)
        let mPtr = bs.marginsBuf.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<maxLen { mPtr[i] = 1e9 }

        let maxSteps = min(maxLen - prompt.count, Engine.tokenCap(encoderFrames: T3))
        initIndirect()
        var encodedSteps = 0
        var inflight: [MTLCommandBuffer] = [cb]
        var cancelled = false
        while encodedSteps < maxSteps && st[1] == 0 {
            while inflight.count >= 2 { inflight.removeFirst().waitUntilCompleted() }
            if st[1] != 0 { break }
            if isCancelled() { cancelled = true; break }
            let n = min(8, maxSteps - encodedSteps)
            let cbStep = gpu.queue.makeCommandBuffer()!
            let sp = Pass(cbStep, profiler: nil)
            encodeGreedyMarginSteps(sp, bs: bs, count: n, S: T3, firstRows: encodedSteps == 0 ? prompt.count : 1)
            sp.end()
            cbStep.commit()
            inflight.append(cbStep)
            encodedSteps += n
        }
        for c in inflight { c.waitUntilCompleted() }
        if let err = cb.error ?? inflight.compactMap(\.error).first { throw err }
        if cancelled { throw CancellationError() }

        let count = Int(st[0]) + 2
        let endIdx = min(count, maxLen)
        let greedyIds = (prompt.count..<endIdx).map { Int(tok[$0]) }
        let greedyText = detok.decode(greedyIds)
        var minMargin: Float = 1e9
        for i in prompt.count..<endIdx { if mPtr[i] < minMargin { minMargin = mPtr[i] } }
        timing.encoder = cb.gpuEndTime - cb.gpuStartTime
        timing.tokens = greedyIds.count
        timing.steps = encodedSteps

        if minMargin >= marginTau || B <= 1 {
            timing.decoder = Date().timeIntervalSince(t1) - timing.encoder
            return Engine.BeamResult(text: greedyText, greedyText: greedyText, minMargin: minMargin, didBeam: false, timing: timing,
                                     tokens: greedyIds.count, reachedEnd: greedyIds.last == cfg.eos)
        }

        // Uncertain word detected -> Beam-B directly over already-computed crossKV!
        struct ActiveBeam { var tokens: [Int]; var logP: Double; var slot: Int }
        var finished: [(tokens: [Int], logP: Double)] = []
        let bt0 = bs.beamTokens[0].contents().assumingMemoryBound(to: Int32.self)
        for (i, id) in prompt.enumerated() { bt0[i] = Int32(id) }
        let bs0 = bs.beamState[0].contents().assumingMemoryBound(to: Int32.self)
        bs0[0] = Int32(prompt.count - 1); bs0[1] = 0; bs0[2] = Int32(prompt.count); bs0[3] = Int32(maxLen); bs0[4] = Int32(cfg.eos)

        let cb0 = gpu.queue.makeCommandBuffer()!
        let pass0 = Pass(cb0, profiler: nil)
        encodeOneBeamForward(pass0, bs: bs, kvSlot: 0, beamIdx: 0, S: T3, rows: prompt.count)
        pass0.end()
        cb0.commit(); cb0.waitUntilCompleted()
        if let err = cb0.error { throw err }

        let top0 = topKLogProbs(from: bs.beamLogits[0], vocab: cfg.decoder.vocab, k: B)
        var active: [ActiveBeam] = []
        var usedSlots = Set<Int>([0])
        var pendingCopies: [(src: Int, dst: Int, nPos: Int)] = []
        for (idx, item) in top0.enumerated() {
            if item.id == cfg.eos {
                finished.append(([item.id], item.logp))
            } else {
                let slot: Int
                if idx == 0 { slot = 0 }
                else {
                    slot = (0..<CompactBeamState.numSlots).first(where: { !usedSlots.contains($0) })!
                    usedSlots.insert(slot)
                    pendingCopies.append((0, slot, prompt.count))
                }
                active.append(ActiveBeam(tokens: [item.id], logP: item.logp, slot: slot))
            }
        }

        // Each step adds one token to a beam that holds one after the first expansion.
        let maxBeamSteps = min(maxSteps, maxBeamTokens.map { max($0 - 1, 0) } ?? max(greedyIds.count + 24, 32))
        var step = 0
        let dc = cfg.decoder
        while !active.isEmpty && step < maxBeamSteps {
            if isCancelled() { throw CancellationError() }
            let pos = prompt.count + step
            let cbB = gpu.queue.makeCommandBuffer()!
            let passB = Pass(cbB, profiler: nil)
            if !pendingCopies.isEmpty {
                var maxLenI32 = Int32(maxLen)
                let totalHeads = dc.layers * dc.kv_heads
                for cp in pendingCopies {
                    let e = passB.begin("copy_kv_beam")
                    e.setComputePipelineState(bs.copyKVBeam)
                    e.setBuffer(bs.beamK[cp.src], offset: 0, index: 0); e.setBuffer(bs.beamV[cp.src], offset: 0, index: 1)
                    e.setBuffer(bs.beamK[cp.dst], offset: 0, index: 2); e.setBuffer(bs.beamV[cp.dst], offset: 0, index: 3)
                    e.setBytes(&maxLenI32, length: 4, index: 4)
                    e.dispatchThreadgroups(MTLSize(width: cp.nPos, height: totalHeads, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                }
                pendingCopies.removeAll(keepingCapacity: true)
            }
            for (bi, bm) in active.enumerated() {
                let btok = bs.beamTokens[bi].contents().assumingMemoryBound(to: Int32.self)
                btok[pos] = Int32(bm.tokens.last!)
                let bst = bs.beamState[bi].contents().assumingMemoryBound(to: Int32.self)
                bst[0] = Int32(pos); bst[1] = 0; bst[2] = Int32(pos + 1); bst[3] = Int32(maxLen); bst[4] = Int32(cfg.eos)
                encodeOneBeamForward(passB, bs: bs, kvSlot: bm.slot, beamIdx: bi, S: T3, rows: 1)
            }
            passB.end()
            cbB.commit(); cbB.waitUntilCompleted()
            if let err = cbB.error { throw err }

            struct Cand { let tokens: [Int]; let logP: Double; let parentSlot: Int; let isEos: Bool }
            var cands: [Cand] = []
            for (bi, bm) in active.enumerated() {
                for item in topKLogProbs(from: bs.beamLogits[bi], vocab: dc.vocab, k: B) {
                    cands.append(Cand(tokens: bm.tokens + [item.id], logP: bm.logP + item.logp, parentSlot: bm.slot, isEos: item.id == cfg.eos))
                }
            }
            cands.sort { $0.logP > $1.logP }

            var survivors: [Cand] = []
            for c in cands.prefix(B * 2) {
                if c.isEos { finished.append((c.tokens, c.logP)) }
                else if survivors.count < B { survivors.append(c) }
            }
            if finished.count >= B {
                finished.sort { $0.logP > $1.logP }
                if let bestSurv = survivors.first, bestSurv.logP <= finished[B - 1].logP { break }
            }
            let srcSlots = Set(survivors.map(\.parentSlot))
            var busySlots = srcSlots
            var assignedReuse = Set<Int>()
            var nextActive: [ActiveBeam] = []
            for c in survivors {
                if !assignedReuse.contains(c.parentSlot) {
                    assignedReuse.insert(c.parentSlot)
                    nextActive.append(ActiveBeam(tokens: c.tokens, logP: c.logP, slot: c.parentSlot))
                } else {
                    let freeSlot = (0..<CompactBeamState.numSlots).first(where: { !busySlots.contains($0) })!
                    busySlots.insert(freeSlot)
                    pendingCopies.append((c.parentSlot, freeSlot, pos + 1))
                    nextActive.append(ActiveBeam(tokens: c.tokens, logP: c.logP, slot: freeSlot))
                }
            }
            active = nextActive
            step += 1
        }

        for bm in active { finished.append((bm.tokens, bm.logP)) }
        func finalScore(_ f: (tokens: [Int], logP: Double)) -> Double {
            f.logP / pow(Double(max(f.tokens.count, 1)), lengthAlpha)
        }
        // A text that reached the end token wins over one that the budget or the early stop cut short.
        let ended = finished.filter { $0.tokens.last == cfg.eos }
        let best = (ended.isEmpty ? finished : ended).max(by: { finalScore($0) < finalScore($1) })
        let bestText = best.map { detok.decode($0.tokens) } ?? greedyText
        timing.decoder = Date().timeIntervalSince(t1) - timing.encoder
        return Engine.BeamResult(text: bestText, greedyText: greedyText, minMargin: minMargin, didBeam: true, timing: timing,
                                 tokens: best?.tokens.count ?? greedyIds.count, reachedEnd: (best?.tokens ?? greedyIds).last == cfg.eos)
    }
}
