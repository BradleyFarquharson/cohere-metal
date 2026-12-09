import Accelerate
import Foundation
import Metal

extension Engine {
    /// Accumulates exact activation Hessians H = X^T X for all 192 encoder linear matrices
    /// (8 per layer x 24 layers) using Apple AMX-accelerated BLAS `cblas_ssyrk` on unlabeled calibration clips.
    /// Also saves layer residual snapshots x_0..x_24 for the first `saveStitchClips` clips for closed-form stitching.
    public func collectEncoderHessians(_ clips: [[Float]], outDir: URL, saveStitchClips: Int = 40) throws {
        guard cfg.encoder.dim == 768 else { throw EngineError.badModel("compact-model calibration supports Nano only") }
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let c = cfg.encoder, D = c.dim, F = c.ffn, L = c.layers
        // Staging buffers for the 8 inputs of one layer: 6 x [maxT3, 768] f16 + 2 x [maxT3, 2304] f16 + x [maxT3, 768] f32
        let dev = gpu.device
        let stage768 = (0..<6).map { _ in dev.makeBuffer(length: maxT3 * D * 2, options: .storageModeShared)! }
        let stage2304 = (0..<2).map { _ in dev.makeBuffer(length: maxT3 * F * 2, options: .storageModeShared)! }
        let stageX = dev.makeBuffer(length: maxT3 * D * 4, options: .storageModeShared)!

        // Names of the 8 matrices per layer, matching stage buffers
        let matNames768 = ["ff1.gu.w", "attn.qkv.w", "attn.o.w", "conv.pw1.w", "conv.pw2.w", "ff2.gu.w"]
        let matNames2304 = ["ff1.down.w", "ff2.down.w"]

        // Allocate Hessians: 24 x 6 x (768x768) f32 = 340 MB; 24 x 2 x (2304x2304) f32 = 1.02 GB -> process in 2 passes or allocate directly!
        // To keep peak RAM tiny (< 400 MB), run in 4 layer groups of 6 layers each (or save per-layer group)!
        // Wait: 6 layers -> 6*6*2.36 + 6*2*21.2 = 339 MB total, super fast and stays tiny in RAM!
        var totalFrames = 0
        var stitchData: [[Float16]] = Array(repeating: [], count: L + 1)
        var stitchFrames = 0

        let groupSize = 6
        for gStart in stride(from: 0, to: L, by: groupSize) {
            let gEnd = min(gStart + groupSize, L)
            let gLen = gEnd - gStart
            var H768 = (0..<gLen).map { _ in (0..<6).map { _ in [Float](repeating: 0, count: D * D) } }
            var H2304 = (0..<gLen).map { _ in (0..<2).map { _ in [Float](repeating: 0, count: F * F) } }
            var tmpF32 = [Float](repeating: 0, count: maxT3 * F)
            var gFrames = 0

            for (ci, audio) in clips.enumerated() {
                let limit = Int((cfg.mel.max_clip_s - cfg.mel.overlap_s) * 16000)
                let chunk = audio.count <= limit ? audio[...] : audio[0..<limit]
                let (T, T1, T2, T3) = frames(chunk.count)
                guard T >= 2 else { continue }
                chunk.withUnsafeBytes { _ = memcpy(audioBuf.contents(), $0.baseAddress!, $0.count) }

                // Run subsampler + layers 0 ..< gStart in one CB
                let cbPre = gpu.queue.makeCommandBuffer()!
                let passPre = Pass(cbPre, profiler: nil)
                encodeMel(passPre, samples: chunk.count, T: T, audio: audioBuf, mel: melBuf, stats: melStats)
                encodeSubsamplerOnly(passPre, T: T, T1: T1, T2: T2, T3: T3)
                for i in 0..<gStart {
                    encodeSingleEncLayer(passPre, l: encRefs.layers[i], T3: T3, D: D, F: F)
                }
                passPre.end()
                if gStart == 0 && ci < saveStitchClips {
                    let blit = cbPre.makeBlitCommandEncoder()!
                    blit.copy(from: x, sourceOffset: 0, to: stageX, destinationOffset: 0, size: T3 * D * 4)
                    blit.endEncoding()
                }
                cbPre.commit()
                cbPre.waitUntilCompleted()
                if let err = cbPre.error { throw err }
                if gStart == 0 && ci < saveStitchClips {
                    let ptr = stageX.contents().assumingMemoryBound(to: Float.self)
                    stitchData[0].reserveCapacity(stitchData[0].count + T3 * D)
                    for k in 0..<(T3 * D) { stitchData[0].append(Float16(ptr[k])) }
                    stitchFrames += T3
                }

                // Now run layers gStart ..< gEnd one at a time, capturing all 8 inputs!
                var tBytes = Int32(T3)
                for i in gStart..<gEnd {
                    let li = i - gStart
                    let l = encRefs.layers[i]
                    let cbL = gpu.queue.makeCommandBuffer()!

                    // 1. FF1: norm -> stage768[0], gu -> stage2304[0], down
                    var pass = Pass(cbL, profiler: nil)
                    rmsnorm(pass, x: x, wOff: l.normFF1, y: xn, rows: T3, D: D, eps: c.eps)
                    pass.end()
                    var blit = cbL.makeBlitCommandEncoder()!
                    blit.copy(from: xn, sourceOffset: 0, to: stage768[0], destinationOffset: 0, size: T3 * D * 2)
                    blit.endEncoding()

                    pass = Pass(cbL, profiler: nil)
                    gemm(pass, "ff1 gu", x: (xn, 0), mat: l.ff1Gu, out: (h, 0), M: T3, N: F, K: D)
                    pass.end()
                    blit = cbL.makeBlitCommandEncoder()!
                    blit.copy(from: h, sourceOffset: 0, to: stage2304[0], destinationOffset: 0, size: T3 * F * 2)
                    blit.endEncoding()

                    // 2. Self-Attention: ff1.down + norm -> stage768[1], qkv+rope+attn -> stage768[2], attn.o
                    pass = Pass(cbL, profiler: nil)
                    gemm(pass, "ff1 down", x: (h, 0), mat: l.ff1Down, out: (x, 0), M: T3, N: D, K: F, scale: 0.5)
                    rmsnorm(pass, x: x, wOff: l.normSelfAtt, y: xn, rows: T3, D: D, eps: c.eps)
                    pass.end()
                    blit = cbL.makeBlitCommandEncoder()!
                    blit.copy(from: xn, sourceOffset: 0, to: stage768[1], destinationOffset: 0, size: T3 * D * 2)
                    blit.endEncoding()

                    pass = Pass(cbL, profiler: nil)
                    gemm(pass, "qkv", x: (xn, 0), mat: l.attnQkv, out: (qkv, 0), M: T3, N: 3 * D, K: D)
                    normRope(pass, buf: (qkv, 0), rows: T3, rowStride: 3 * D, qHeads: c.heads, kHeads: c.heads,
                               qOff: 0, kOff: D, qwOff: l.attnQn, kwOff: l.attnKn, rope: true, eps: c.eps)
                    var e = pass.begin("attn_enc")
                    e.setComputePipelineState(encRefs.attnEnc)
                    e.setBuffer(qkv, offset: 0, index: 0)
                    e.setBuffer(ah, offset: 0, index: 1)
                    e.setBytes(&tBytes, length: 4, index: 2)
                    e.dispatchThreadgroups(MTLSize(width: (T3 + 31) / 32, height: c.heads, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    pass.end()
                    blit = cbL.makeBlitCommandEncoder()!
                    blit.copy(from: ah, sourceOffset: 0, to: stage768[2], destinationOffset: 0, size: T3 * D * 2)
                    blit.endEncoding()

                    // 3. Conv: attn.o + norm -> stage768[3], pw1+dwconv -> stage768[4], pw2
                    pass = Pass(cbL, profiler: nil)
                    gemm(pass, "attn o", x: (ah, 0), mat: l.attnO, out: (x, 0), M: T3, N: D, K: D)
                    rmsnorm(pass, x: x, wOff: l.normConv, y: xn, rows: T3, D: D, eps: c.eps)
                    pass.end()
                    blit = cbL.makeBlitCommandEncoder()!
                    blit.copy(from: xn, sourceOffset: 0, to: stage768[3], destinationOffset: 0, size: T3 * D * 2)
                    blit.endEncoding()

                    pass = Pass(cbL, profiler: nil)
                    gemm(pass, "pw1", x: (xn, 0), mat: l.convPw1, out: (g, 0), M: T3, N: D, K: D)
                    e = pass.begin("dwconv_silu")
                    e.setComputePipelineState(encRefs.dwconvSilu)
                    e.setBuffer(g, offset: 0, index: 0)
                    e.setBuffer(convW, offset: l.convDwW, index: 1)
                    e.setBuffer(model.buffer, offset: l.convDwB, index: 2)
                    e.setBuffer(g2, offset: 0, index: 3)
                    e.setBytes(&tBytes, length: 4, index: 4)
                    e.dispatchThreadgroups(MTLSize(width: D / 256, height: (T3 + 3) / 4, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    pass.end()
                    blit = cbL.makeBlitCommandEncoder()!
                    blit.copy(from: g2, sourceOffset: 0, to: stage768[4], destinationOffset: 0, size: T3 * D * 2)
                    blit.endEncoding()

                    // 4. FF2: pw2 + norm -> stage768[5], gu -> stage2304[1], down -> stageX
                    pass = Pass(cbL, profiler: nil)
                    gemm(pass, "pw2", x: (g2, 0), mat: l.convPw2, out: (x, 0), M: T3, N: D, K: D)
                    rmsnorm(pass, x: x, wOff: l.normFF2, y: xn, rows: T3, D: D, eps: c.eps)
                    pass.end()
                    blit = cbL.makeBlitCommandEncoder()!
                    blit.copy(from: xn, sourceOffset: 0, to: stage768[5], destinationOffset: 0, size: T3 * D * 2)
                    blit.endEncoding()

                    pass = Pass(cbL, profiler: nil)
                    gemm(pass, "ff2 gu", x: (xn, 0), mat: l.ff2Gu, out: (h, 0), M: T3, N: F, K: D)
                    pass.end()
                    blit = cbL.makeBlitCommandEncoder()!
                    blit.copy(from: h, sourceOffset: 0, to: stage2304[1], destinationOffset: 0, size: T3 * F * 2)
                    blit.endEncoding()

                    pass = Pass(cbL, profiler: nil)
                    gemm(pass, "ff2 down", x: (h, 0), mat: l.ff2Down, out: (x, 0), M: T3, N: D, K: F, scale: 0.5)
                    pass.end()
                    if ci < saveStitchClips {
                        blit = cbL.makeBlitCommandEncoder()!
                        blit.copy(from: x, sourceOffset: 0, to: stageX, destinationOffset: 0, size: T3 * D * 4)
                        blit.endEncoding()
                    }

                    cbL.commit()
                    cbL.waitUntilCompleted()
                    if let err = cbL.error { throw err }

                    // Accumulate H += X^T X via Accelerate cblas_ssyrk (Upper triangle, RowMajor)
                    func accumSYRK(_ srcBuf: MTLBuffer, K: Int, into H: inout [Float]) {
                        let nElem = T3 * K
                        let p16 = srcBuf.contents().assumingMemoryBound(to: Float16.self)
                        for k in 0..<nElem { tmpF32[k] = Float(p16[k]) }
                        tmpF32.withUnsafeBufferPointer { xp in
                            H.withUnsafeMutableBufferPointer { hp in
                                cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans,
                                            Int32(K), Int32(T3), 1.0, xp.baseAddress!, Int32(K),
                                            1.0, hp.baseAddress!, Int32(K))
                            }
                        }
                    }
                    for s in 0..<6 { accumSYRK(stage768[s], K: D, into: &H768[li][s]) }
                    for s in 0..<2 { accumSYRK(stage2304[s], K: F, into: &H2304[li][s]) }

                    if ci < saveStitchClips {
                        let ptr = stageX.contents().assumingMemoryBound(to: Float.self)
                        stitchData[i + 1].reserveCapacity(stitchData[i + 1].count + T3 * D)
                        for k in 0..<(T3 * D) { stitchData[i + 1].append(Float16(ptr[k])) }
                    }
                }
                gFrames += T3
            }

            // Symmetrize & normalize by gFrames, then write binary f32 files to outDir
            func saveH(_ name: String, K: Int, _ H: inout [Float]) throws {
                let inv = 1.0 / Float(gFrames)
                for r in 0..<K {
                    H[r * K + r] *= inv
                    for col in (r + 1)..<K {
                        let v = H[r * K + col] * inv
                        H[r * K + col] = v
                        H[col * K + r] = v
                    }
                }
                let url = outDir.appendingPathComponent("H_\(name).f32")
                try H.withUnsafeBytes { try Data($0).write(to: url) }
            }
            for i in gStart..<gEnd {
                let li = i - gStart
                for s in 0..<6 { try saveH("enc.\(i).\(matNames768[s])", K: D, &H768[li][s]) }
                for s in 0..<2 { try saveH("enc.\(i).\(matNames2304[s])", K: F, &H2304[li][s]) }
            }
            totalFrames = gFrames
            print("Saved Hessians for layers \(gStart)..<\(gEnd) (\(gFrames) frames)")
        }

        // Save stitch residual trajectories x_0..x_24 (fp16 [stitchFrames, 768])
        if stitchFrames > 0 {
            let stitchDir = outDir.appendingPathComponent("stitch", isDirectory: true)
            try FileManager.default.createDirectory(at: stitchDir, withIntermediateDirectories: true)
            for l in 0...L {
                let url = stitchDir.appendingPathComponent("x_\(l).f16")
                try stitchData[l].withUnsafeBytes { try Data($0).write(to: url) }
            }
            print("Saved stitch residual trajectories x_0..x_\(L) (\(stitchFrames) frames x \(D) f16)")
        }
        let meta: [String: Any] = ["clips": clips.count, "frames": totalFrames, "stitch_frames": stitchFrames, "dim": D, "ffn": F]
        try JSONSerialization.data(withJSONObject: meta, options: .prettyPrinted).write(to: outDir.appendingPathComponent("meta.json"))
    }

    private func encodeSubsamplerOnly(_ pass: Pass, T: Int, T1: Int, T2: Int, T3: Int) {
        let D = cfg.encoder.dim
        var e = pass.begin("sub_conv0")
        e.setComputePipelineState(encRefs.subConv0)
        e.setBuffer(melBuf, offset: 0, index: 0)
        e.setBuffer(convW, offset: encRefs.subConv0W, index: 1)
        e.setBuffer(model.buffer, offset: encRefs.subConv0B, index: 2)
        e.setBuffer(sub0, offset: 0, index: 3)
        var d2 = SIMD2<Int32>(Int32(T), Int32(T1))
        e.setBytes(&d2, length: 8, index: 4)
        e.setBuffer(melStats, offset: 0, index: 5)
        e.dispatchThreadgroups(MTLSize(width: 1, height: 16, depth: T1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        func dw(_ input: MTLBuffer, _ output: MTLBuffer, Ti: Int, To: Int, Fi: Int, wOff: Int, bOff: Int) {
            e = pass.begin("sub_dw")
            e.setComputePipelineState(encRefs.subDw)
            e.setBuffer(input, offset: 0, index: 0)
            e.setBuffer(convW, offset: wOff, index: 1)
            e.setBuffer(model.buffer, offset: bOff, index: 2)
            e.setBuffer(output, offset: 0, index: 3)
            var d3 = SIMD3<Int32>(Int32(Ti), Int32(To), Int32(Fi))
            e.setBytes(&d3, length: 16, index: 4)
            e.dispatchThreadgroups(MTLSize(width: 1, height: (Fi / 2) / 4, depth: To), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        dw(sub0, sub1, Ti: T1, To: T2, Fi: 64, wOff: encRefs.subDw1W, bOff: encRefs.subDw1B)
        gemm(pass, "sub pw1", x: (sub1, 0), mat: encRefs.subPw1, out: (sub1p, 0), M: T2 * 32, N: 256, K: 256)
        dw(sub1p, sub2, Ti: T2, To: T3, Fi: 32, wOff: encRefs.subDw2W, bOff: encRefs.subDw2B)
        gemm(pass, "sub pw2", x: (sub2, 0), mat: encRefs.subPw2, out: (sub2p, 0), M: T3 * 16, N: 256, K: 256)
        gemm(pass, "sub out", x: (sub2p, 0), mat: encRefs.subOut, out: (x, 0), M: T3, N: D, K: 4096)
    }

    private func encodeSingleEncLayer(_ pass: Pass, l: EncoderRefs.Layer, T3: Int, D: Int, F: Int) {
        let c = cfg.encoder
        var tBytes = Int32(T3)
        rmsnorm(pass, x: x, wOff: l.normFF1, y: xn, rows: T3, D: D, eps: c.eps)
        gemm(pass, "ff1 gu", x: (xn, 0), mat: l.ff1Gu, out: (h, 0), M: T3, N: F, K: D)
        gemm(pass, "ff1 down", x: (h, 0), mat: l.ff1Down, out: (x, 0), M: T3, N: D, K: F, scale: 0.5)
        rmsnorm(pass, x: x, wOff: l.normSelfAtt, y: xn, rows: T3, D: D, eps: c.eps)
        gemm(pass, "attn qkv", x: (xn, 0), mat: l.attnQkv, out: (qkv, 0), M: T3, N: 3 * D, K: D)
        normRope(pass, buf: (qkv, 0), rows: T3, rowStride: 3 * D, qHeads: c.heads, kHeads: c.heads,
                   qOff: 0, kOff: D, qwOff: l.attnQn, kwOff: l.attnKn, rope: true, eps: c.eps)
        var e = pass.begin("attn_enc")
        e.setComputePipelineState(encRefs.attnEnc)
        e.setBuffer(qkv, offset: 0, index: 0)
        e.setBuffer(ah, offset: 0, index: 1)
        e.setBytes(&tBytes, length: 4, index: 2)
        e.dispatchThreadgroups(MTLSize(width: (T3 + 31) / 32, height: c.heads, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        gemm(pass, "attn o", x: (ah, 0), mat: l.attnO, out: (x, 0), M: T3, N: D, K: D)
        rmsnorm(pass, x: x, wOff: l.normConv, y: xn, rows: T3, D: D, eps: c.eps)
        gemm(pass, "conv pw1", x: (xn, 0), mat: l.convPw1, out: (g, 0), M: T3, N: D, K: D)
        e = pass.begin("dwconv_silu")
        e.setComputePipelineState(encRefs.dwconvSilu)
        e.setBuffer(g, offset: 0, index: 0)
        e.setBuffer(convW, offset: l.convDwW, index: 1)
        e.setBuffer(model.buffer, offset: l.convDwB, index: 2)
        e.setBuffer(g2, offset: 0, index: 3)
        e.setBytes(&tBytes, length: 4, index: 4)
        e.dispatchThreadgroups(MTLSize(width: D / 256, height: (T3 + 3) / 4, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        gemm(pass, "conv pw2", x: (g2, 0), mat: l.convPw2, out: (x, 0), M: T3, N: D, K: D)
        rmsnorm(pass, x: x, wOff: l.normFF2, y: xn, rows: T3, D: D, eps: c.eps)
        gemm(pass, "ff2 gu", x: (xn, 0), mat: l.ff2Gu, out: (h, 0), M: T3, N: F, K: D)
        gemm(pass, "ff2 down", x: (h, 0), mat: l.ff2Down, out: (x, 0), M: T3, N: D, K: F, scale: 0.5)
    }
}
