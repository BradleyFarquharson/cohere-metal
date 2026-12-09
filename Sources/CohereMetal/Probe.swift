import Accelerate
import Foundation
import Metal

/// Checks the sequence matrix multiply against the CPU for each tile, and times it with weights streamed from memory
/// (a pool of copies larger than the GPU's caches, as in a real encoder pass). Development only.
public enum GemmProbe {
    public static let tiles = [(8, 32, 1), (8, 32, 2), (8, 64, 2), (8, 64, 4), (8, 128, 4),
                               (16, 32, 1), (16, 64, 2), (32, 32, 1), (32, 64, 2), (16, 128, 4),
                               (64, 32, 4), (32, 32, 4), (32, 64, 4), (64, 64, 4), (128, 64, 4), (16, 32, 4), (32, 16, 4), (16, 64, 4),
                               (32, 32, 2), (64, 32, 2), (16, 32, 2), (32, 128, 4), (64, 128, 4), (128, 32, 4), (64, 64, 8),
                               (128, 64, 8), (128, 128, 8)]

    public static let splitKTiles = [(8, 32, 2), (8, 64, 2), (16, 32, 1), (16, 32, 2), (16, 64, 2), (16, 64, 4), (32, 32, 2)]

    /// Whether a tile adds each output element exactly once under the residual epilogue (`out += y`), checked on this
    /// GPU. matmul2d hands some tiles' output elements to two simdgroups. A store hides that, since both write the same
    /// value; the residual epilogue adds twice and the two adds race, so the result changes from run to run. Such a
    /// tile must never serve a residual multiply (Engine.gemmTile).
    public static func residualAddsOnce(gpu: GPU, tile: (Int, Int, Int), q8: Bool) throws -> Bool {
        let M = 64, N = 256, K = 64
        var rng = SystemRandomNumberGenerator()
        // Small whole-number weights, so fp16 and int8 hold the same values and an int8 scale of 1 per row is exact.
        let x = (0..<M * K).map { _ in Float16(Float.random(in: -1...1, using: &rng)) }
        let w = (0..<N * K).map { _ in Int8.random(in: -8...8, using: &rng) }
        let xr = x.map { Float($0) }, wr = w.map { Float($0) }
        var wt = [Float](repeating: 0, count: K * N), ref = [Float](repeating: 0, count: M * N)
        vDSP_mtrans(wr, 1, &wt, 1, vDSP_Length(K), vDSP_Length(N))
        vDSP_mmul(xr, 1, wt, 1, &ref, 1, vDSP_Length(M), vDSP_Length(N), vDSP_Length(K))

        let bx = gpu.device.makeBuffer(bytes: x, length: x.count * 2, options: .storageModeShared)!
        let bw = q8 ? gpu.device.makeBuffer(bytes: w, length: w.count, options: .storageModeShared)!
            : gpu.device.makeBuffer(bytes: w.map { Float16($0) }, length: w.count * 2, options: .storageModeShared)!
        let bs = gpu.device.makeBuffer(bytes: [Float](repeating: 1, count: N), length: N * 4, options: .storageModeShared)!
        let bb = gpu.buffer(bytes: N * 4), by = gpu.buffer(bytes: M * N * 4)
        let (tm, tn, g) = tile
        let pipe = try gpu.pipeline("\(q8 ? "gemm_q8" : "gemm")_\(tm)x\(tn)_\(g)", ints: [0: 4], bools: [1: false])
        var params = (Int32(M), Int32(N), Int32(K), Float(1))
        for _ in 0..<4 {  // a race does not lose every time
            memset(by.contents(), 0, M * N * 4)
            let cb = gpu.queue.makeCommandBuffer()!
            let e = cb.makeComputeCommandEncoder()!
            e.setComputePipelineState(pipe)
            e.setBuffer(bx, offset: 0, index: 0)
            e.setBuffer(bw, offset: 0, index: 1)
            e.setBuffer(bb, offset: 0, index: 2)
            e.setBuffer(by, offset: 0, index: 3)
            e.setBytes(&params, length: 16, index: 4)
            if q8 { e.setBuffer(bs, offset: 0, index: 5) }
            e.dispatchThreadgroups(MTLSize(width: (N + tn - 1) / tn, height: (M + tm - 1) / tm, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 32 * g, height: 1, depth: 1))
            e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            if let error = cb.error { throw error }
            let got = UnsafeBufferPointer(start: by.contents().assumingMemoryBound(to: Float.self), count: M * N)
            for i in 0..<(M * N) where abs(got[i] - ref[i]) > 0.5 { return false }
        }
        return true
    }

    public static func run(gpu: GPU, M: Int, N: Int, K: Int, epi: Int32 = 5, iterations: Int = 48, q8: Bool = false) throws {
        let paired = epi == 1 || epi == 2
        let rows = paired ? 2 * N : N
        var x = [Float](repeating: 0, count: M * K), w = [Float](repeating: 0, count: rows * K)
        var rng = SystemRandomNumberGenerator()
        for i in x.indices { x[i] = Float.random(in: -1...1, using: &rng) }
        for i in w.indices { w[i] = Float.random(in: -0.05...0.05, using: &rng) }
        let xh = x.map { Float16($0) }, wh = w.map { Float16($0) }
        let bx = gpu.device.makeBuffer(bytes: xh, length: xh.count * 2, options: .storageModeShared)!
        var scales = [Float](repeating: 1, count: rows)
        var wq = [Int8]()
        let pool: [MTLBuffer]
        let wr: [Float]
        if q8 {
            wq = [Int8](repeating: 0, count: rows * K)
            var deq = [Float](repeating: 0, count: rows * K)
            for r in 0..<rows {
                var mx: Float = 0
                for k in 0..<K { mx = max(mx, abs(w[r * K + k])) }
                let s = mx > 0 ? mx / 127.0 : 0.0
                let inv = mx > 0 ? 127.0 / mx : 0.0
                scales[r] = s
                for k in 0..<K {
                    let q = Int8(max(-127, min(127, Int((w[r * K + k] * inv).rounded()))))
                    wq[r * K + k] = q
                    deq[r * K + k] = Float(q) * s
                }
            }
            let copies = max(2, 160_000_000 / max(wq.count, 1))
            pool = (0..<copies).map { _ in gpu.device.makeBuffer(bytes: wq, length: wq.count, options: .storageModeShared)! }
            wr = deq
        } else {
            let copies = max(2, 160_000_000 / (wh.count * 2))
            pool = (0..<copies).map { _ in gpu.device.makeBuffer(bytes: wh, length: wh.count * 2, options: .storageModeShared)! }
            wr = wh.map { Float($0) }
        }
        let copies = pool.count
        let bs = gpu.device.makeBuffer(bytes: scales, length: scales.count * 4, options: .storageModeShared)!
        let bb = gpu.buffer(bytes: rows * 4)
        let by = gpu.buffer(bytes: M * N * 4)
        var params = (Int32(M), Int32(N), Int32(K), Float(1))
        let xr = xh.map { Float($0) }
        var ref = [Float](repeating: 0, count: M * N)
        var ref2 = [Float](repeating: 0, count: paired ? M * N : 0)
        if epi == 4 || epi == 5 || paired {
            var wt = [Float](repeating: 0, count: K * N)
            vDSP_mtrans(wr, 1, &wt, 1, vDSP_Length(K), vDSP_Length(N))
            vDSP_mmul(xr, 1, wt, 1, &ref, 1, vDSP_Length(M), vDSP_Length(N), vDSP_Length(K))
            if paired {
                wr.withUnsafeBufferPointer { buf in
                    vDSP_mtrans(buf.baseAddress! + N * K, 1, &wt, 1, vDSP_Length(K), vDSP_Length(N))
                }
                vDSP_mmul(xr, 1, wt, 1, &ref2, 1, vDSP_Length(M), vDSP_Length(N), vDSP_Length(K))
                for i in 0..<(M * N) {
                    let a = ref[i], b = ref2[i]
                    ref[i] = epi == 1 ? (a / (1 + exp(-a))) * b : a * (1 / (1 + exp(-b)))
                }
            }
        }
        var line = String(format: "%@M=%4d N=%4d K=%4d %@:", q8 ? "[Q8] " : "", M, N, K, paired ? "paired" : "")
        let prefix = q8 ? "gemm_q8" : "gemm"
        var results: [(String, Double)] = []
        for (tm, tn, g) in tiles {
            let pipe = try gpu.pipeline("\(prefix)_\(tm)x\(tn)_\(g)", ints: [0: epi], bools: [1: false])
            func encode(_ enc: MTLComputeCommandEncoder, _ wb: MTLBuffer) {
                enc.setComputePipelineState(pipe)
                enc.setBuffer(bx, offset: 0, index: 0)
                enc.setBuffer(wb, offset: 0, index: 1)
                enc.setBuffer(bb, offset: 0, index: 2)
                enc.setBuffer(by, offset: 0, index: 3)
                enc.setBytes(&params, length: 16, index: 4)
                if q8 { enc.setBuffer(bs, offset: 0, index: 5) }
                enc.dispatchThreadgroups(MTLSize(width: (N + tn - 1) / tn, height: (M + tm - 1) / tm, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 32 * g, height: 1, depth: 1))
            }
            if epi == 5 || paired {
                let cb = gpu.queue.makeCommandBuffer()!
                let e = cb.makeComputeCommandEncoder()!
                encode(e, pool[0])
                e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                var maxErr: Float = 0
                if epi == 5 {
                    let got = UnsafeBufferPointer(start: by.contents().assumingMemoryBound(to: Float.self), count: M * N)
                    for i in 0..<(M * N) { maxErr = max(maxErr, abs(got[i] - ref[i])) }
                } else {
                    let got = UnsafeBufferPointer(start: by.contents().assumingMemoryBound(to: Float16.self), count: M * N)
                    for i in 0..<(M * N) { maxErr = max(maxErr, abs(Float(got[i]) - ref[i])) }
                }
                if maxErr > 0.05 { line += " [\(tm)x\(tn)/\(g) err \(String(format: "%.3f", maxErr))]" }
            }
            if epi == 4 || epi == 5 {
                // With the residual epilogue (out += y) into zeros: a tile whose output elements are held by more
                // than one simdgroup adds them twice and the adds race, which a plain store (the same value written
                // twice) hides. Such a tile must never serve a residual multiply, so it is left out of the ranking
                // of a residual shape (epi 4) as well.
                let check = try gpu.pipeline("\(prefix)_\(tm)x\(tn)_\(g)", ints: [0: 4], bools: [1: false])
                memset(by.contents(), 0, M * N * 4)
                let cb = gpu.queue.makeCommandBuffer()!
                let e = cb.makeComputeCommandEncoder()!
                e.setComputePipelineState(check)
                e.setBuffer(bx, offset: 0, index: 0)
                e.setBuffer(pool[0], offset: 0, index: 1)
                e.setBuffer(bb, offset: 0, index: 2)
                e.setBuffer(by, offset: 0, index: 3)
                e.setBytes(&params, length: 16, index: 4)
                if q8 { e.setBuffer(bs, offset: 0, index: 5) }
                e.dispatchThreadgroups(MTLSize(width: (N + tn - 1) / tn, height: (M + tm - 1) / tm, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 32 * g, height: 1, depth: 1))
                e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                let got = UnsafeBufferPointer(start: by.contents().assumingMemoryBound(to: Float.self), count: M * N)
                var maxErr: Float = 0
                for i in 0..<(M * N) { maxErr = max(maxErr, abs(got[i] - ref[i])) }
                if maxErr > 0.05 {
                    line += " [\(tm)x\(tn)/\(g) residual WRONG \(String(format: "%.3f", maxErr))]"
                    continue
                }
            }
            var best = Double.infinity
            for _ in 0..<3 {
                let cb = gpu.queue.makeCommandBuffer()!
                let e = cb.makeComputeCommandEncoder()!
                for i in 0..<iterations { encode(e, pool[i % copies]) }
                e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                best = min(best, (cb.gpuEndTime - cb.gpuStartTime) / Double(iterations))
            }
            results.append(("\(tm)x\(tn)/\(g)", best * 1e6))
        }
        results.sort { $0.1 < $1.1 }
        for (name, us) in results.prefix(5) { line += String(format: " %@ %.1f", name, us) }

        if K >= 768 && (epi == 0 || epi == 1 || epi == 2 || epi == 4 || epi == 5) {
            let bPart = gpu.buffer(bytes: 4 * M * rows * 4)
            for sk in [2, 4] {
                var skBest = Double.infinity, skName = ""
                let pRed = try gpu.pipeline("gemm_splitk\(sk)_reduce", ints: [0: epi], bools: [1: false, 8: q8])
                for (tm, tn, g) in splitKTiles {
                    if sk == 4 && tm == 32 { continue }
                    guard let pSplit = try? gpu.pipeline("\(prefix)_splitk\(sk)_\(tm)x\(tn)_\(g)", ints: [0: epi], bools: [1: false]) else { continue }
                    func encodeSK(_ enc: MTLComputeCommandEncoder, _ wb: MTLBuffer) {
                        enc.setComputePipelineState(pSplit)
                        enc.setBuffer(bx, offset: 0, index: 0); enc.setBuffer(wb, offset: 0, index: 1)
                        enc.setBuffer(bPart, offset: 0, index: 2); enc.setBytes(&params, length: 16, index: 3)
                        enc.dispatchThreadgroups(MTLSize(width: (N + tn - 1) / tn, height: (M + tm - 1) / tm, depth: sk),
                                                 threadsPerThreadgroup: MTLSize(width: 32 * g, height: 1, depth: 1))
                        enc.setComputePipelineState(pRed)
                        enc.setBuffer(bPart, offset: 0, index: 0); enc.setBuffer(bb, offset: 0, index: 1)
                        enc.setBuffer(by, offset: 0, index: 2); enc.setBytes(&params, length: 16, index: 3)
                        enc.setBuffer(bs, offset: 0, index: 4)
                        enc.dispatchThreads(MTLSize(width: N / 4, height: M, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    }
                    if epi == 5 || paired {
                        let cb = gpu.queue.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
                        encodeSK(e, pool[0]); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                        var maxErr: Float = 0
                        if epi == 5 {
                            let got = UnsafeBufferPointer(start: by.contents().assumingMemoryBound(to: Float.self), count: M * N)
                            for i in 0..<(M * N) { maxErr = max(maxErr, abs(got[i] - ref[i])) }
                        } else {
                            let got = UnsafeBufferPointer(start: by.contents().assumingMemoryBound(to: Float16.self), count: M * N)
                            for i in 0..<(M * N) { maxErr = max(maxErr, abs(Float(got[i]) - ref[i])) }
                        }
                        if maxErr > 0.05 { line += " [sk\(sk)_\(tm)x\(tn)/\(g) err \(String(format: "%.3f", maxErr))]" }
                    }
                    var bestSK = Double.infinity
                    for _ in 0..<3 {
                        let cb = gpu.queue.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
                        for i in 0..<iterations { encodeSK(e, pool[i % copies]) }
                        e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                        bestSK = min(bestSK, (cb.gpuEndTime - cb.gpuStartTime) / Double(iterations))
                    }
                    if bestSK < skBest { skBest = bestSK; skName = "\(tm)x\(tn)/\(g)" }
                }
                line += String(format: "  [sk%d %@: %.1f µs]", sk, skName, skBest * 1e6)
            }
        }
        print(line)
    }
}

/// Times the int8 matrix-vector kernel on one shape for each rows-per-simdgroup and threadgroup size. Development only.
public enum GemvProbe {
    public static func run(gpu: GPU, N: Int, K: Int, paired: Bool, iterations: Int = 200) throws {
        let rows = paired ? 2 * N : N
        let bw = gpu.buffer(bytes: rows * K)
        let p8 = bw.contents().assumingMemoryBound(to: Int8.self)
        for i in 0..<rows * K { p8[i] = Int8.random(in: -100...100) }
        let bs = gpu.buffer(bytes: rows * 4), bx = gpu.buffer(bytes: K * 2), by = gpu.buffer(bytes: N * 4), st = gpu.buffer(bytes: 32)
        var line = "  \(N)x\(K)\(paired ? " paired" : "")  (\(rows * K / 1024) KiB):"
        for r in [1, 2, 4, 8] {
            for threads in [64, 128, 256] {
                let pipe = try gpu.pipeline("gemv_q8_r\(r)", ints: [0: paired ? 1 : 0], bools: [2: false, 4: false])
                var params = (Int32(N), Int32(K), Int32(1), Float(1), Float(0))
                let perGroup = threads / 32 * r
                func encode(_ e: MTLComputeCommandEncoder) {
                    e.setComputePipelineState(pipe)
                    e.setBuffer(bw, offset: 0, index: 0); e.setBuffer(bx, offset: 0, index: 1); e.setBuffer(bs, offset: 0, index: 2)
                    e.setBuffer(by, offset: 0, index: 3); e.setBytes(&params, length: 20, index: 4); e.setBuffer(st, offset: 0, index: 5)
                    e.setBuffer(bs, offset: 0, index: 6)
                    e.dispatchThreadgroups(MTLSize(width: (N + perGroup - 1) / perGroup, height: 1, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
                }
                var best = Double.infinity
                for _ in 0..<3 {
                    let cb = gpu.queue.makeCommandBuffer()!
                    let e = cb.makeComputeCommandEncoder()!
                    for _ in 0..<iterations { encode(e) }
                    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                    best = min(best, (cb.gpuEndTime - cb.gpuStartTime) / Double(iterations))
                }
                line += String(format: " r%d/%d %.1fµs", r, threads, best * 1e6)
            }
        }
        print(line)
    }
}
