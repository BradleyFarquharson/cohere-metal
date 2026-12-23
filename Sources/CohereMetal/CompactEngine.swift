import Accelerate
import Foundation
import Metal

/// Runs the smaller models that tools/build_compact.sh and tools/build_tiny.sh make: `weights.compact.bin` + `compact.json`.
/// Encoder matrices are unpacked just before each multiply. See "Smaller models" in the README for sizes and GPU memory.
/// Opt-in via `--compact <dir>` or `COHERE_METAL_COMPACT=<dir>`; never alters the default FP16 `Engine` path.
public final class CompactEngine {
    public struct Entry: Decodable {
        let offset: Int
        let scales_offset: Int?
        let book_offset: Int?  // trellis only
        let shape: [Int]
        let dtype: String
        let h32: Bool?

        /// The kernels read a trellis-coded matrix without looking at its shape or offsets, so a bad file must stop here.
        func checkTrellis(_ name: String, fileLength: Int) throws {
            func fail(_ why: String) -> EngineError { .badModel("compact.json: \(name) \(why)") }
            guard dtype == "tr2_g64" || dtype == "tr3_g64" else { throw fail("has an unknown format, \(dtype)") }
            guard h32 == true else { throw fail("isn't rotated, which this version can't read") }
            guard shape.count == 2, shape[0] > 0, shape[1] > 0, shape[1] % 64 == 0 else { throw fail("has a shape the kernels can't read") }
            guard let scales = scales_offset, let book = book_offset else { throw fail("has no scales or codebook") }
            let groups = shape[0] * shape[1] / 64
            for (at, size, align) in [(offset, groups * (dtype == "tr2_g64" ? 16 : 24), 4), (scales, groups, 1), (book, 512, 2)] {
                guard at >= 0, at % align == 0, at + size <= fileLength else { throw fail("points outside the weights file") }
            }
        }
    }
    private struct Manifest: Decodable {
        let format: String
        let config: Model.Config
        let tensors: [String: Entry]
    }
    struct GemmBucket {
        let pipe: MTLComputePipelineState
        let tm, tn, sgs: Int
    }
    struct PackedGemmMat {
        let codesOff: Int, scalesOff: Int, biasOff: Int
        let totalGroups: Int
        let deqTPG: Int  // threads per 64-weight group (1 for t158, 4 for nf/q3bp)
        let deqPipe: MTLComputePipelineState
        let groupsPerRow: Int
        let bookOff: Int?  // trellis only
        let opXS, opS, opM, opML, opL, opXL: GemmBucket
        func pick(_ M: Int) -> GemmBucket {
            if M <= 50 { return opXS }
            if M <= 110 { return opS }
            if M <= 190 { return opM }
            if M <= 250 { return opML }
            if M <= 2000 { return opL }
            return opXL
        }
    }
    /// Unpacks a whole matrix to fp16 into `dst`.
    func dequantize(_ mat: PackedGemmMat, into dst: MTLBuffer, at offset: Int = 0, _ e: MTLComputeCommandEncoder) {
        var dims = SIMD2<Int32>(Int32(mat.totalGroups), Int32(mat.groupsPerRow))
        e.setComputePipelineState(mat.deqPipe)
        e.setBuffer(buffer, offset: mat.codesOff, index: 0)
        e.setBuffer(buffer, offset: mat.scalesOff, index: 1)
        e.setBuffer(dst, offset: offset, index: 2)
        e.setBytes(&dims, length: 8, index: 3)
        if let book = mat.bookOff {
            e.setBuffer(buffer, offset: book, index: 4)
        }
        let threads = mat.totalGroups * mat.deqTPG
        e.dispatchThreadgroups(MTLSize(width: (threads + 255) / 256, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    /// Unpacks trellis-coded decoder matrices into the 4-bit layout `gemv_q4` reads, once at load. The decoder multiplies
    /// by all its weights for every token, and looking each one up in the codebook took 1.6 times as long as reading 4 bits.
    struct TrellisToQ4 {
        private let cb: MTLCommandBuffer, encoder: MTLComputeCommandEncoder
        private let unrotate, quantize: MTLComputePipelineState
        private let fp16: MTLBuffer  // one matrix at a time

        init(gpu: GPU, lib: MTLLibrary, largest: Int) throws {
            unrotate = try gpu.device.makeComputePipelineState(function: lib.makeFunction(name: "hadamard32_inplace")!)
            quantize = try gpu.pipeline("quantize_rows_q4")
            guard let scratch = gpu.device.makeBuffer(length: largest * 2, options: .storageModePrivate) else {
                throw EngineError.badModel("not enough GPU memory to unpack the decoder")
            }
            fp16 = scratch
            cb = gpu.queue.makeCommandBuffer()!
            encoder = cb.makeComputeCommandEncoder()!  // serial: each step waits for the one before
        }

        /// The matrix's codes from the start of the new buffer, and its scales from `scalesOff`.
        func add(_ e: Entry, from file: MTLBuffer, unpack: MTLComputePipelineState) throws -> (buffer: MTLBuffer, scalesOff: Int) {
            let N = e.shape[0], K = e.shape[1], n = N * K
            guard let out = file.device.makeBuffer(length: n / 2 + n / 8, options: .storageModePrivate) else {
                throw EngineError.badModel("not enough GPU memory to unpack the decoder")
            }
            let group = MTLSize(width: 256, height: 1, depth: 1)
            var dims = SIMD2<Int32>(Int32(n / 64), Int32(K / 64)), blocks = Int32(n / 32), k = Int32(K)
            encoder.setComputePipelineState(unpack)
            encoder.setBuffer(file, offset: e.offset, index: 0); encoder.setBuffer(file, offset: e.scales_offset!, index: 1)
            encoder.setBuffer(fp16, offset: 0, index: 2); encoder.setBytes(&dims, length: 8, index: 3)
            encoder.setBuffer(file, offset: e.book_offset!, index: 4)
            encoder.dispatchThreadgroups(MTLSize(width: (n / 16 + 255) / 256, height: 1, depth: 1), threadsPerThreadgroup: group)
            encoder.setComputePipelineState(unrotate)
            encoder.setBuffer(fp16, offset: 0, index: 0); encoder.setBytes(&blocks, length: 4, index: 1)
            encoder.dispatchThreadgroups(MTLSize(width: (n / 32 + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: group)
            encoder.setComputePipelineState(quantize)
            encoder.setBuffer(fp16, offset: 0, index: 0); encoder.setBuffer(out, offset: 0, index: 1)
            encoder.setBuffer(out, offset: n / 2, index: 2); encoder.setBytes(&k, length: 4, index: 3)
            encoder.dispatchThreads(MTLSize(width: K / 32, height: N, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
            return (out, n / 2)
        }

        func finish() throws {
            encoder.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let error = cb.error { throw error }
        }
    }
    struct PackedDecMat {
        let buffer: MTLBuffer  // the model file, or an unpacked copy
        let codesOff: Int, scalesOff: Int
        let pipe: MTLComputePipelineState
        let perGroup, threads, tgBytes: Int
        let multiPipe: MTLComputePipelineState
        let multiPerGroup, multiThreads: Int
    }
    struct DecLayer {
        let qkv, selfO, crossQ, crossO, gateUp, down: PackedDecMat
        let inputNorm, crossNorm, mlpNorm, qNorm, kNorm, crossQNorm: Int
        let cache, crossKV: Int
    }
    struct EncLayer {
        let normFF1, normSelfAtt, normConv, normFF2: Int
        let ff1Gu, ff1Down, attnQkv, attnO, convPw1, convPw2, ff2Gu, ff2Down: PackedGemmMat
        let attnQn, attnKn, convDwW, convDwB: Int
    }

    let gpu: GPU
    public var device: MTLDevice { gpu.device }
    public let cfg: Model.Config
    public let weightsBytes: Int
    let folder: URL
    let buffer: MTLBuffer
    let entries: [String: Entry]
    let detok: Detokenizer
    let compactLib: MTLLibrary

    let maxFrames, maxT1, maxT2, maxT3, maxLen: Int
    private static let subChunkT3 = 32  // tiled subsampler chunk size (93.3 MiB -> 10.1 MiB!)

    // Runtime buffers (~53 MiB total including ping-pong SLC-hot dequant buffers deqW0/deqW1, vs 177 MiB!)
    let audioBuf, melBuf, melStats, melTw, melBinRange, convW: MTLBuffer
    let sub0, sub1, sub1p, sub2, sub2p, deqW, deqW1: MTLBuffer
    let x, xn, h, qkv, ah, g, g2, enc: MTLBuffer
    let encCosSin, decCosSin: MTLBuffer
    let crossKV, xd, dqkv, dah, dq, dh, logits, cacheK, cacheV, tokens, state, indirectArgs: MTLBuffer

    // Pipelines (reusing proven Kernels.metal GEMM/Q4-GEMV/non-GEMM ops + Compact.metal micro-dequant + H32 ops)
    let melFrames, melStatsPipe, subConv0Tile, subDwTile, rmsnormH32Pipe, hadamardInplacePipe, qkNormRope96, attnEnc, dwconvSilu, crossKVNT: MTLComputePipelineState
    let decPrep, decSelfAttn, decSelfAttnOne, decCrossAttn, decEmbedPipe, decNextPipe: MTLComputePipelineState
    let melFiltersOff, melWindowOff, subConv0W, subConv0B, subDw1W, subDw1B, subDw2W, subDw2B, encOutNorm: Int
    let subPw1, subPw2, subOut: PackedGemmMat
    let crossKVParts: [PackedGemmMat]
    let crossKNOff: Int
    let encLayers: [EncLayer]
    let decLayers: [DecLayer]
    let decHead: PackedDecMat
    let decFinalNorm: Int
    var beamState: CompactBeamState?
    var draftChecker: DraftChecker?

    public var skipEncLayers: Set<Int> = []

    static func compileKernels(_ device: MTLDevice) throws -> MTLLibrary {
        guard let url = Bundle.module.url(forResource: "Compact", withExtension: "metal") else { throw EngineError.missingKernels }
        return try device.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: GPU.metal4Options())
    }

    public init(folder: URL) throws {
        gpu = try GPU()
        let dev = gpu.device
        let manifestURL = folder.appendingPathComponent("compact.json")
        let binURL = folder.appendingPathComponent("weights.compact.bin")
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
        let cfg = manifest.config
        let entriesMap = manifest.tensors
        self.cfg = cfg
        self.folder = folder
        self.entries = entriesMap
        detok = try Detokenizer(folder: folder)

        let fd = open(binURL.path, O_RDONLY)
        guard fd >= 0 else { throw EngineError.missingModel(binURL.path) }
        defer { close(fd) }
        var info = stat()
        guard fstat(fd, &info) == 0 else { throw EngineError.badModel("cannot stat weights.compact.bin") }
        let length = Int(info.st_size)
        weightsBytes = length
        guard let ptr = mmap(nil, length, PROT_READ, MAP_PRIVATE, fd, 0), ptr != MAP_FAILED else {
            throw EngineError.badModel("mmap failed on weights.compact.bin")
        }
        guard let buf = dev.makeBuffer(bytesNoCopy: ptr, length: length, options: .storageModeShared,
                                       deallocator: { p, l in munmap(p, l) }) else {
            munmap(ptr, length)
            throw EngineError.badModel("could not wrap weights.compact.bin")
        }
        buffer = buf
        for (name, e) in entriesMap where e.dtype.hasPrefix("tr") { try e.checkTrellis(name, fileLength: length) }

        let lib = try Self.compileKernels(dev)
        compactLib = lib

        func cPipe(_ name: String, epi: Int32 = 0, hasBias: Bool = false, norm: Bool = false, skipInv: Bool = false) throws -> MTLComputePipelineState {
            let cv = MTLFunctionConstantValues()
            var e = epi, hb = hasBias, nm = norm, si = skipInv
            cv.setConstantValue(&e, type: .int, index: 0)
            cv.setConstantValue(&hb, type: .bool, index: 1)
            cv.setConstantValue(&nm, type: .bool, index: 2)
            cv.setConstantValue(&si, type: .bool, index: 3)
            let fn = try lib.makeFunction(name: name, constantValues: cv)
            return try dev.makeComputePipelineState(function: fn)
        }
        func off(_ name: String) -> Int { entriesMap[name]!.offset }
        func floats(_ name: String) -> [Float] {
            let e = entriesMap[name]!
            let n = e.shape.reduce(1, *)
            let p = buf.contents().advanced(by: e.offset).assumingMemoryBound(to: Float.self)
            return Array(UnsafeBufferPointer(start: p, count: n))
        }
        let deqNF2 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "dequant_nf2_to_f16")!)
        let deqNF3 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "dequant_nf3_to_f16")!)
        let deqNF4 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "dequant_nf4_to_f16")!)
        let deqQ3BP = try dev.makeComputePipelineState(function: lib.makeFunction(name: "dequant_q3bp_to_f16")!)
        let deqTR2 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "dequant_tr2_to_f16")!)
        let deqTR3 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "dequant_tr3_to_f16")!)
        let deqT158 = try dev.makeComputePipelineState(function: lib.makeFunction(name: "dequant_t158_to_f16")!)
        let profile = GPUProfile.detect(device: dev).profile
        let gpuRef = gpu

        func bitsOf(_ dtype: String) -> Int {
            if dtype.hasPrefix("nf2") { return 2 }
            if dtype.hasPrefix("nf3") { return 3 }
            return 4
        }
        func gemmMat(_ wName: String, _ bName: String?, N: Int, K: Int, epi: Int32) throws -> PackedGemmMat {
            let e = entriesMap[wName]!
            let deqPipe: MTLComputePipelineState
            let deqTPG: Int
            if e.dtype.hasPrefix("t158") { deqPipe = deqT158; deqTPG = 1 }
            else if e.dtype == "tr2_g64" { deqPipe = deqTR2; deqTPG = 4 }
            else if e.dtype == "tr3_g64" { deqPipe = deqTR3; deqTPG = 4 }
            else if e.dtype.hasPrefix("q3bp") { deqPipe = deqQ3BP; deqTPG = 4 }
            else if e.dtype.hasPrefix("nf2") { deqPipe = deqNF2; deqTPG = 4 }
            else if e.dtype.hasPrefix("nf3") { deqPipe = deqNF3; deqTPG = 4 }
            else { deqPipe = deqNF4; deqTPG = 4 }
            let paired = (epi == 1 || epi == 2)
            let hasBias = bName != nil
            func makeBucket(_ M: Int) throws -> GemmBucket {
                let (tm, tn, sgs) = Engine.gemmTile(profile: profile, M: M, N: N, K: K, paired: paired)
                let p = try gpuRef.pipeline("gemm_\(tm)x\(tn)_\(sgs)", ints: [0: epi], bools: [1: hasBias])
                return GemmBucket(pipe: p, tm: tm, tn: tn, sgs: sgs)
            }
            let totalGroups = (e.shape[0] * e.shape[1]) / 64
            return PackedGemmMat(codesOff: e.offset, scalesOff: e.scales_offset!, biasOff: bName.map(off) ?? 0,
                                 totalGroups: totalGroups, deqTPG: deqTPG, deqPipe: deqPipe,
                                 groupsPerRow: e.shape[1] / 64, bookOff: e.book_offset,
                                 opXS: try makeBucket(38), opS: try makeBucket(75), opM: try makeBucket(138),
                                 opML: try makeBucket(213), opL: try makeBucket(400), opXL: try makeBucket(4600))
        }
        let decTrellis = entriesMap.filter { $0.key.hasPrefix("dec.") && $0.value.dtype.hasPrefix("tr") }.values
        let toQ4 = decTrellis.isEmpty ? nil
            : try TrellisToQ4(gpu: gpu, lib: lib, largest: decTrellis.map { $0.shape.reduce(1, *) }.max()!)
        func decMat(_ wName: String, role: String, epi: Int32, norm: Bool, skipInv: Bool = false, r: Int = 1, sgs: Int = 4) throws -> PackedDecMat {
            let e = entriesMap[wName]!
            let K = e.shape[1]
            if e.dtype == "q4_g32" || e.dtype.hasPrefix("tr") {
                let (lanes, qr, threads, tgCache): (Int, Int, Int, Bool) = switch role {
                case "qkv":    (8, 1, 128, true)
                case "selfO":  (32, 1, 64, false)
                case "crossQ": (32, 1, 256, true)
                case "crossO": (16, 1, 256, false)
                case "gateUp": (32, 1, 256, true)
                case "down":   (32, 1, 256, false)
                default:       (32, 2, 256, true) // head
                }
                let kName = lanes == 32 ? "gemv_q4_r\(qr)" : "gemv_q4_l\(lanes)_r\(qr)"
                let p = try gpuRef.pipeline(kName, ints: [0: epi, 7: Int32(K / 32)], bools: [2: true, 4: norm, 5: tgCache, 6: role == "head"])
                let mp = try gpuRef.pipeline("gemv_q4_r1_rows", ints: [0: epi, 7: Int32(K / 32)], bools: [2: true, 4: norm, 5: false, 6: false])
                let tgBytes = tgCache ? (16 * (K / 32 + 1) + K / 32 + 8) * 4 : 16
                let perGroup = (threads / 32) * (32 / lanes) * qr
                let (src, codesOff, scalesOff) = try e.dtype == "q4_g32" ? (buf, e.offset, e.scales_offset!) : {
                    let q = try toQ4!.add(e, from: buf, unpack: e.dtype == "tr2_g64" ? deqTR2 : deqTR3)
                    return (q.buffer, 0, q.scalesOff)
                }()
                return PackedDecMat(buffer: src, codesOff: codesOff, scalesOff: scalesOff, pipe: p, perGroup: perGroup,
                                    threads: threads, tgBytes: tgBytes, multiPipe: mp, multiPerGroup: 8, multiThreads: 256)
            }
            let b = bitsOf(e.dtype)
            let p = try cPipe("gemv_nf\(b)_r\(r)_s\(sgs)", epi: epi, hasBias: false, norm: norm, skipInv: skipInv)
            return PackedDecMat(buffer: buf, codesOff: e.offset, scalesOff: e.scales_offset!, pipe: p, perGroup: sgs * 2 * r,
                                threads: sgs * 32, tgBytes: max(K * 2, 16), multiPipe: p, multiPerGroup: sgs * 2 * r, multiThreads: sgs * 32)
        }

        maxFrames = Int(Engine.maxClipSeconds * 16000) / cfg.mel.hop + 1
        maxT1 = (maxFrames - 1) / 2 + 1
        maxT2 = (maxT1 - 1) / 2 + 1
        maxT3 = (maxT2 - 1) / 2 + 1
        maxLen = cfg.max_length
        let D = cfg.encoder.dim, F = cfg.encoder.ffn, DD = cfg.decoder.dim, L = cfg.decoder.layers
        func b(_ n: Int) -> MTLBuffer { dev.makeBuffer(length: max(n, 16), options: .storageModeShared)! }
        func bp(_ n: Int) -> MTLBuffer { dev.makeBuffer(length: max(n, 16), options: .storageModePrivate)! }

        audioBuf = b(Int(Engine.maxClipSeconds * 16000 + 16000) * 4)
        melBuf = b(maxFrames * 128 * 4)
        melStats = b(128 * 8)

        let nFft = cfg.mel.n_fft, nb = nFft / 2 + 1
        var tw = [SIMD2<Float>](repeating: .zero, count: nFft / 2)
        for k in 0..<(nFft / 2) {
            let a = -2.0 * Double.pi * Double(k) / Double(nFft)
            tw[k] = SIMD2<Float>(Float(cos(a)), Float(sin(a)))
        }
        melTw = dev.makeBuffer(bytes: tw, length: tw.count * 8)!
        let filters = floats("mel.filters")
        var binRanges = [SIMD2<Int32>](repeating: .zero, count: cfg.mel.bins)
        for bi in 0..<cfg.mel.bins {
            var lo = nb, hi = 0
            for k in 0..<nb where filters[bi * nb + k] != 0 {
                if k < lo { lo = k }
                hi = k + 1
            }
            binRanges[bi] = lo < hi ? SIMD2<Int32>(Int32(lo), Int32(hi)) : .zero
        }
        melBinRange = dev.makeBuffer(bytes: binRanges, length: binRanges.count * 8)!

        var convWeights: [Float] = []
        func appendTransposed(_ name: String, channels: Int) -> Int {
            let o = convWeights.count * 4
            let src = floats(name)
            for k in 0..<9 { for c in 0..<channels { convWeights.append(src[c * 9 + k]) } }
            return o
        }
        subConv0W = appendTransposed("sub.conv0.w", channels: 256)
        subDw1W = appendTransposed("sub.dw1.w", channels: 256)
        subDw2W = appendTransposed("sub.dw2.w", channels: 256)
        let encDwWOffs = (0..<cfg.encoder.layers).map { appendTransposed("enc.\($0).conv.dw.w", channels: D) }
        convW = dev.makeBuffer(bytes: convWeights, length: convWeights.count * 4)!

        // Tiled subsampler buffers (10.1 MiB instead of 93.3 MiB!)
        let maxChunkT2 = Self.subChunkT3 * 2 + 2  // 66
        let maxChunkT1 = maxChunkT2 * 2 + 2       // 134
        sub0 = bp(max(maxChunkT1 * 64 * 256 * 2, L * maxT3 * 2 * DD * 2))
        sub1 = bp(maxChunkT2 * 32 * 256 * 2)
        sub1p = bp(maxChunkT2 * 32 * 256 * 2)
        sub2 = bp((Self.subChunkT3 + 2) * 16 * 256 * 2)
        sub2p = bp((Self.subChunkT3 + 2) * 16 * 256 * 2)
        let maxDeqElems = max(2 * F * D, L * 2 * DD * D, 4096 * D)
        deqW = bp(maxDeqElems * 2)
        deqW1 = bp(max(2 * F * D, 3 * D * D) * 2)

        x = bp(maxT3 * D * 4)
        xn = bp(maxT3 * D * 2)
        h = bp(maxT3 * F * 2)
        qkv = bp((maxT3 + 32) * 3 * D * 2)
        ah = bp(maxT3 * D * 2)
        g = bp(maxT3 * D * 2)
        g2 = bp(maxT3 * D * 2)
        enc = bp(maxT3 * D * 2)
        crossKV = bp(L * maxT3 * 2 * DD * 2)

        let R = Engine.maxRows
        xd = bp(R * DD * 4)
        dqkv = bp(R * (cfg.decoder.heads + 2 * cfg.decoder.kv_heads) * cfg.decoder.head_dim * 2)
        dah = bp(R * DD * 2)
        dq = bp(R * DD * 2)
        dh = bp(R * cfg.decoder.ffn * 2)
        logits = bp(cfg.decoder.vocab * 4)
        cacheK = bp(L * cfg.decoder.kv_heads * maxLen * cfg.decoder.head_dim * 2)
        cacheV = bp(L * cfg.decoder.kv_heads * maxLen * cfg.decoder.head_dim * 2)
        tokens = b(maxLen * 4)
        state = b(32)
        indirectArgs = b(16 * 12)

        func ropeTable(_ positions: Int, _ headDim: Int, _ theta: Double) -> MTLBuffer {
            let half = headDim / 2
            var cs = [SIMD2<Float>](repeating: .zero, count: positions * half)
            for p in 0..<positions {
                for i in 0..<half {
                    let inv = 1.0 / pow(theta, Double(2 * i) / Double(headDim))
                    let a = Double(p) * Double(Float(inv))
                    cs[p * half + i] = SIMD2<Float>(Float(cos(Double(Float(a)))), Float(sin(Double(Float(a)))))
                }
            }
            return dev.makeBuffer(bytes: cs, length: cs.count * 8)!
        }
        encCosSin = ropeTable(maxT3 + 8, D / cfg.encoder.heads, cfg.encoder.rope_theta)
        decCosSin = ropeTable(maxLen + 8, cfg.decoder.head_dim, cfg.decoder.rope_theta)

        melFrames = try gpu.pipeline("mel_frames")
        melStatsPipe = try gpu.pipeline("mel_stats")
        rmsnormH32Pipe = try dev.makeComputePipelineState(function: lib.makeFunction(name: "rmsnorm_h32_rows")!)
        hadamardInplacePipe = try dev.makeComputePipelineState(function: lib.makeFunction(name: "hadamard32_inplace")!)
        qkNormRope96 = try gpu.pipeline("qk_norm_rope96")
        attnEnc = try gpu.pipeline("attn_enc")
        dwconvSilu = try gpu.pipeline("dwconv_silu")
        crossKVNT = try gpu.pipeline("cross_kv_norm_transpose")
        decPrep = try gpu.pipeline("dec_prep")
        decSelfAttn = try gpu.pipeline("dec_self_attn")
        decSelfAttnOne = try gpu.pipeline("dec_self_attn_one")
        decCrossAttn = try gpu.pipeline("dec_cross_attn")

        subConv0Tile = try dev.makeComputePipelineState(function: compactLib.makeFunction(name: "sub_conv0_tile")!)
        subDwTile = try dev.makeComputePipelineState(function: compactLib.makeFunction(name: "sub_dw_tile")!)
        let embDtype = entriesMap["dec.embed"]?.dtype ?? "nf4_g64"
        let embSfx = embDtype.hasPrefix("nf") ? String(embDtype.prefix(3)) : "q4"
        decEmbedPipe = try dev.makeComputePipelineState(function: compactLib.makeFunction(name: "dec_embed_\(embSfx)")!)
        decNextPipe = try dev.makeComputePipelineState(function: compactLib.makeFunction(name: "dec_next_\(embSfx)")!)

        melFiltersOff = off("mel.filters"); melWindowOff = off("mel.window")
        subConv0B = off("sub.conv0.b"); subDw1B = off("sub.dw1.b"); subDw2B = off("sub.dw2.b")
        encOutNorm = off("enc.out_norm")
        subPw1 = try gemmMat("sub.pw1.w", "sub.pw1.b", N: 256, K: 256, epi: 3) // silu
        subPw2 = try gemmMat("sub.pw2.w", "sub.pw2.b", N: 256, K: 256, epi: 3)
        subOut = try gemmMat("sub.out.w", "sub.out.b", N: D, K: 4096, epi: 5) // float
        crossKVParts = entriesMap["dec.cross.kv.all.w"] != nil
            ? [try gemmMat("dec.cross.kv.all.w", nil, N: L * 2 * DD, K: D, epi: 0)]
            : try (0..<L).map { try gemmMat("dec.\($0).cross.kv.w", nil, N: L * 2 * DD, K: D, epi: 0) }
        crossKNOff = off("dec.cross.kn.all")

        encLayers = try (0..<cfg.encoder.layers).map { i in
            let o = "enc.\(i)."
            let attnOB: String? = entriesMap[o + "attn.o.b"] != nil ? (o + "attn.o.b") : nil
            return EncLayer(
                normFF1: off(o + "norm_feed_forward1"), normSelfAtt: off(o + "norm_self_att"),
                normConv: off(o + "norm_conv"), normFF2: off(o + "norm_feed_forward2"),
                ff1Gu: try gemmMat(o + "ff1.gu.w", o + "ff1.gu.b", N: F, K: D, epi: 1),
                ff1Down: try gemmMat(o + "ff1.down.w", o + "ff1.down.b", N: D, K: F, epi: 4),
                attnQkv: try gemmMat(o + "attn.qkv.w", nil, N: 3 * D, K: D, epi: 0),
                attnO: try gemmMat(o + "attn.o.w", attnOB, N: D, K: D, epi: 4),
                convPw1: try gemmMat(o + "conv.pw1.w", o + "conv.pw1.b", N: D, K: D, epi: 2),
                convPw2: try gemmMat(o + "conv.pw2.w", o + "conv.pw2.b", N: D, K: D, epi: 4),
                ff2Gu: try gemmMat(o + "ff2.gu.w", o + "ff2.gu.b", N: F, K: D, epi: 1),
                ff2Down: try gemmMat(o + "ff2.down.w", o + "ff2.down.b", N: D, K: F, epi: 4),
                attnQn: off(o + "attn.qn"), attnKn: off(o + "attn.kn"),
                convDwW: encDwWOffs[i], convDwB: off(o + "conv.dw.b")
            )
        }

        let maxT3Loc = maxT3
        let maxLenLoc = maxLen
        let cacheStride = cfg.decoder.kv_heads * maxLenLoc * cfg.decoder.head_dim * 2
        decLayers = try (0..<L).map { i in
            let o = "dec.\(i)."
            return DecLayer(
                qkv: try decMat(o + "self.qkv.w", role: "qkv", epi: 0, norm: true, r: 1, sgs: 4),
                selfO: try decMat(o + "self.o.w", role: "selfO", epi: 4, norm: false, r: 1, sgs: 2),
                crossQ: try decMat(o + "cross.q.w", role: "crossQ", epi: 0, norm: true, r: 1, sgs: 2),
                crossO: try decMat(o + "cross.o.w", role: "crossO", epi: 4, norm: false, r: 1, sgs: 2),
                gateUp: try decMat(o + "mlp.gu.w", role: "gateUp", epi: 1, norm: true, r: 2, sgs: 8),
                down: try decMat(o + "mlp.down.w", role: "down", epi: 4, norm: false, r: 1, sgs: 4),
                inputNorm: off(o + "input_layernorm"), crossNorm: off(o + "post_attention_layernorm"),
                mlpNorm: off(o + "final_layernorm"),
                qNorm: off(o + "self.qn"), kNorm: off(o + "self.kn"), crossQNorm: off(o + "cross.qn"),
                cache: i * cacheStride, crossKV: i * maxT3Loc * 2 * DD * 2
            )
        }
        decHead = try decMat("dec.embed", role: "head", epi: 6, norm: true, skipInv: true, r: 4, sgs: 8)
        decFinalNorm = off("dec.norm")
        try toQ4?.finish()
    }

    public func transcribe(_ audio: [Float], mode: Engine.Mode = .clean, language: String = "en") throws -> (text: String, timing: Engine.Timing) {
        let limit = Int((cfg.mel.max_clip_s - cfg.mel.overlap_s) * 16000)
        let chunks = audio.count <= limit ? [audio[...]] : Engine.split(audio, config: cfg.mel)
        var timing = Engine.Timing()
        var texts: [String] = []
        for chunk in chunks {
            let (text, t) = try transcribeGuarded(chunk, mode: mode, language: language, depth: 0)
            timing.add(t)
            if !text.isEmpty { texts.append(text) }
        }
        return (texts.joined(separator: Engine.separator(language)), timing)
    }

    private func transcribeGuarded(_ chunk: ArraySlice<Float>, mode: Engine.Mode, language: String, depth: Int) throws -> (String, Engine.Timing) {
        guard Engine.peakAmplitude(chunk) >= Engine.silencePeakThreshold else { return ("", Engine.Timing()) }
        let (text, t, hitCap) = try transcribeChunk(chunk, mode: mode, language: language)
        if (hitCap || (!text.isEmpty && Engine.hasLoop(text))) && depth < 2 && chunk.count >= 8 * 16000 {
            let cut = Engine.quietMidpoint(chunk, win: cfg.mel.min_energy_window)
            let (lt, ltm) = try transcribeGuarded(chunk[chunk.startIndex..<cut], mode: mode, language: language, depth: depth + 1)
            let (rt, rtm) = try transcribeGuarded(chunk[cut..<chunk.endIndex], mode: mode, language: language, depth: depth + 1)
            var tot = t; tot.add(ltm); tot.add(rtm); tot.tokens = ltm.tokens + rtm.tokens
            return ([lt, rt].filter { !$0.isEmpty }.joined(separator: Engine.separator(language)), tot)
        }
        return (text, t)
    }

    private func gemmNF(_ pass: Pass, _ mat: PackedGemmMat, x: (MTLBuffer, Int), out: (MTLBuffer, Int), M: Int, N: Int, K: Int, scale: Float = 1) {
        // 1. Unpack into the reusable 12 MiB fp16 scratch buffer
        dequantize(mat, into: deqW, pass.begin("dequant"))

        // 2. Peak-throughput Metal 4 dynamic_extent matmul2d straight from SLC!
        let op = mat.pick(M)
        var params = (Int32(M), Int32(N), Int32(K), scale)
        let e = pass.begin("gemm_slc")
        e.setComputePipelineState(op.pipe)
        e.setBuffer(x.0, offset: x.1, index: 0)
        e.setBuffer(deqW, offset: 0, index: 1)
        e.setBuffer(buffer, offset: mat.biasOff, index: 2)
        e.setBuffer(out.0, offset: out.1, index: 3)
        e.setBytes(&params, length: 16, index: 4)
        e.dispatchThreadgroups(MTLSize(width: (N + op.tn - 1) / op.tn, height: (M + op.tm - 1) / op.tm, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32 * op.sgs, height: 1, depth: 1))
    }

    private func h32Inplace(_ pass: Pass, _ buf: MTLBuffer, elements: Int) {
        var blocks = Int32(elements / 32)
        let e = pass.begin("h32_inplace")
        e.setComputePipelineState(hadamardInplacePipe)
        e.setBuffer(buf, offset: 0, index: 0)
        e.setBytes(&blocks, length: 4, index: 1)
        e.dispatchThreadgroups(MTLSize(width: (Int(blocks) + 7) / 8, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func gemvNF(_ pass: Pass, _ mat: PackedDecMat, x: MTLBuffer, xOff: Int = 0, out: MTLBuffer,
                N: Int, K: Int, rows: Int, norm: Int = 0, indirectSlot: Int = -1, stateBuf: MTLBuffer? = nil) {
        let multi = rows > 1
        let e = pass.begin("gemv_dec")
        e.setComputePipelineState(multi ? mat.multiPipe : mat.pipe)
        e.setBuffer(mat.buffer, offset: mat.codesOff, index: 0)
        e.setBuffer(x, offset: xOff, index: 1)
        e.setBuffer(mat.buffer, offset: mat.scalesOff, index: 2)
        e.setBuffer(out, offset: 0, index: 3)
        var params = (Int32(N), Int32(K), Int32(rows), Float(1), Float(cfg.decoder.eps))
        e.setBytes(&params, length: 20, index: 4)
        e.setBuffer(stateBuf ?? state, offset: 0, index: 5)
        e.setBuffer(buffer, offset: norm, index: 6)
        e.setThreadgroupMemoryLength(multi ? max(K * 2, 16) : mat.tgBytes, index: 0)
        let th = multi ? mat.multiThreads : mat.threads
        if indirectSlot >= 0 && !multi {
            e.dispatchThreadgroups(indirectBuffer: indirectArgs, indirectBufferOffset: indirectSlot * 12,
                                   threadsPerThreadgroup: MTLSize(width: th, height: 1, depth: 1))
        } else {
            let pg = multi ? mat.multiPerGroup : mat.perGroup
            e.dispatchThreadgroups(MTLSize(width: (N + pg - 1) / pg, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: th, height: 1, depth: 1))
        }
    }

    func initIndirect() {
        let dc = cfg.decoder, DD = dc.dim
        let qkvN = (dc.heads + 2 * dc.kv_heads) * dc.head_dim
        let l0 = decLayers[0]
        func g(_ N: Int, _ pg: Int) -> UInt32 { UInt32((N + pg - 1) / pg) }
        let widths: [UInt32] = [g(qkvN, l0.qkv.perGroup), UInt32(dc.heads), g(DD, l0.selfO.perGroup), g(DD, l0.crossQ.perGroup),
                                UInt32(dc.heads), g(DD, l0.crossO.perGroup), g(dc.ffn, l0.gateUp.perGroup), g(DD, l0.down.perGroup),
                                g(dc.vocab, decHead.perGroup), 1]
        let p = indirectArgs.contents().assumingMemoryBound(to: UInt32.self)
        for (i, w) in widths.enumerated() { p[i * 3] = w; p[i * 3 + 1] = 1; p[i * 3 + 2] = 1 }
    }

    func encodeChunkToCrossKV(_ audio: ArraySlice<Float>, prompt: [Int]) -> (cb: MTLCommandBuffer, T3: Int, melTime: Double) {
        let T = audio.count / cfg.mel.hop
        let T1 = (T - 1) / 2 + 1, T2 = (T1 - 1) / 2 + 1, T3 = (T2 - 1) / 2 + 1
        let t0 = Date()
        audio.withUnsafeBytes { _ = memcpy(audioBuf.contents(), $0.baseAddress!, $0.count) }
        let melTime = Date().timeIntervalSince(t0)

        let tok = tokens.contents().assumingMemoryBound(to: Int32.self)
        for (i, id) in prompt.enumerated() { tok[i] = Int32(id) }
        let st = state.contents().assumingMemoryBound(to: Int32.self)
        st[0] = Int32(prompt.count - 1); st[1] = 0; st[2] = Int32(prompt.count); st[3] = Int32(maxLen); st[4] = Int32(cfg.eos)

        let cb = gpu.queue.makeCommandBuffer()!
        let pass = Pass(cb, profiler: nil)

        // 1. Mel
        var e = pass.begin("mel")
        e.setComputePipelineState(melFrames)
        e.setBuffer(audioBuf, offset: 0, index: 0); e.setBuffer(buffer, offset: melWindowOff, index: 1)
        e.setBuffer(melTw, offset: 0, index: 2); e.setBuffer(buffer, offset: melFiltersOff, index: 3)
        e.setBuffer(melBinRange, offset: 0, index: 4); e.setBuffer(melBuf, offset: 0, index: 5)
        var nt = SIMD2<Int32>(Int32(audio.count), Int32(T)), pg = SIMD2<Float>(Float(cfg.mel.preemphasis), Float(cfg.mel.log_guard))
        e.setBytes(&nt, length: 8, index: 6); e.setBytes(&pg, length: 8, index: 7)
        e.dispatchThreadgroups(MTLSize(width: (T + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        e = pass.begin("mel_stats")
        e.setComputePipelineState(melStatsPipe)
        e.setBuffer(melBuf, offset: 0, index: 0); e.setBuffer(melStats, offset: 0, index: 1)
        var tF = Int32(T), nEps = Float(cfg.mel.norm_eps)
        e.setBytes(&tF, length: 4, index: 2); e.setBytes(&nEps, length: 4, index: 3)
        e.dispatchThreadgroups(MTLSize(width: 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // 2. Tiled streaming 3-stage subsampler (bit-identical, 10.1 MiB instead of 93.3 MiB!)
        let D = cfg.encoder.dim, F = cfg.encoder.ffn
        for t3_0 in stride(from: 0, to: T3, by: Self.subChunkT3) {
            let t3_len = min(Self.subChunkT3, T3 - t3_0)
            let t3_1 = t3_0 + t3_len
            let t2_0 = max(0, 2 * t3_0 - 1)
            let t2_1 = min(T2, 2 * (t3_1 - 1) + 2)
            let t2_len = t2_1 - t2_0
            let t1_0 = max(0, 2 * t2_0 - 1)
            let t1_1 = min(T1, 2 * (t2_1 - 1) + 2)
            let t1_len = t1_1 - t1_0

            e = pass.begin("sub_conv0_tile")
            e.setComputePipelineState(subConv0Tile)
            e.setBuffer(melBuf, offset: 0, index: 0); e.setBuffer(convW, offset: subConv0W, index: 1)
            e.setBuffer(buffer, offset: subConv0B, index: 2); e.setBuffer(sub0, offset: 0, index: 3)
            var d0 = SIMD4<Int32>(Int32(T), Int32(t1_0), Int32(t1_len), 0)
            e.setBytes(&d0, length: 16, index: 4); e.setBuffer(melStats, offset: 0, index: 5)
            e.dispatchThreadgroups(MTLSize(width: 1, height: 16, depth: t1_len), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            e = pass.begin("sub_dw1_tile")
            e.setComputePipelineState(subDwTile)
            e.setBuffer(sub0, offset: 0, index: 0); e.setBuffer(convW, offset: subDw1W, index: 1)
            e.setBuffer(buffer, offset: subDw1B, index: 2); e.setBuffer(sub1, offset: 0, index: 3)
            var d1 = SIMD4<Int32>(Int32(T1), Int32(t1_0), Int32(t2_len), 64)
            var to1 = Int32(t2_0)
            e.setBytes(&d1, length: 16, index: 4); e.setBytes(&to1, length: 4, index: 5)
            e.dispatchThreadgroups(MTLSize(width: 1, height: 8, depth: t2_len), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            h32Inplace(pass, sub1, elements: t2_len * 32 * 256)
            gemmNF(pass, subPw1, x: (sub1, 0), out: (sub1p, 0), M: t2_len * 32, N: 256, K: 256)

            e = pass.begin("sub_dw2_tile")
            e.setComputePipelineState(subDwTile)
            e.setBuffer(sub1p, offset: 0, index: 0); e.setBuffer(convW, offset: subDw2W, index: 1)
            e.setBuffer(buffer, offset: subDw2B, index: 2); e.setBuffer(sub2, offset: 0, index: 3)
            var d2 = SIMD4<Int32>(Int32(T2), Int32(t2_0), Int32(t3_len), 32)
            var to2 = Int32(t3_0)
            e.setBytes(&d2, length: 16, index: 4); e.setBytes(&to2, length: 4, index: 5)
            e.dispatchThreadgroups(MTLSize(width: 1, height: 4, depth: t3_len), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

            h32Inplace(pass, sub2, elements: t3_len * 16 * 256)
            gemmNF(pass, subPw2, x: (sub2, 0), out: (sub2p, 0), M: t3_len * 16, N: 256, K: 256)
            h32Inplace(pass, sub2p, elements: t3_len * 4096)
            gemmNF(pass, subOut, x: (sub2p, 0), out: (x, t3_0 * D * 4), M: t3_len, N: D, K: 4096)
        }

        // 3. Packed Conformer encoder with RESOURCE-SCOPED CONCURRENT ping-pong deqW0/deqW1 overlap!
        //    Fast LUT-free 0x48004800 dequant (ZERO H32 on 283M weights!) overlaps with BOTH matmul2d AND tiny X ops!
        pass.end()
        let ce = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        @inline(__always) func barrier(_ res: [MTLResource]) { ce.memoryBarrier(resources: res) }
        func encodeDeq(_ mat: PackedGemmMat, into dst: MTLBuffer) { dequantize(mat, into: dst, ce) }
        func encodeDeqCrossKV() {  // the layers' matrices go one after another, to be multiplied as one
            var at = 0
            for part in crossKVParts {
                dequantize(part, into: deqW, at: at, ce)
                at += part.totalGroups * 128
            }
        }
        func encodeGemmOnly(_ mat: PackedGemmMat, wBuf: MTLBuffer, x xin: (MTLBuffer, Int), out: (MTLBuffer, Int),
                            M: Int, N: Int, K: Int, scale: Float = 1) {
            let op = mat.pick(M)
            var params = (Int32(M), Int32(N), Int32(K), scale)
            ce.setComputePipelineState(op.pipe)
            ce.setBuffer(xin.0, offset: xin.1, index: 0)
            ce.setBuffer(wBuf, offset: 0, index: 1)
            ce.setBuffer(buffer, offset: mat.biasOff, index: 2)
            ce.setBuffer(out.0, offset: out.1, index: 3)
            ce.setBytes(&params, length: 16, index: 4)
            ce.dispatchThreadgroups(MTLSize(width: (N + op.tn - 1) / op.tn, height: (M + op.tm - 1) / op.tm, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 32 * op.sgs, height: 1, depth: 1))
        }
        func rmsH32C(_ xin: MTLBuffer, _ wOff: Int, _ y: MTLBuffer) {
            ce.setComputePipelineState(rmsnormH32Pipe)
            ce.setBuffer(xin, offset: 0, index: 0); ce.setBuffer(buffer, offset: wOff, index: 1); ce.setBuffer(y, offset: 0, index: 2)
            var dI = Int32(D), epsF = Float(cfg.encoder.eps)
            ce.setBytes(&dI, length: 4, index: 3); ce.setBytes(&epsF, length: 4, index: 4)
            ce.dispatchThreadgroups(MTLSize(width: T3, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }
        func h32InplaceC(_ buf: MTLBuffer, elements: Int) {
            var blocks = Int32(elements / 32)
            ce.setComputePipelineState(hadamardInplacePipe)
            ce.setBuffer(buf, offset: 0, index: 0); ce.setBytes(&blocks, length: 4, index: 1)
            ce.dispatchThreadgroups(MTLSize(width: (Int(blocks) + 7) / 8, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }

        let activeLayers = encLayers.enumerated().filter { !skipEncLayers.contains($0.offset) }.map(\.element)
        var tBytes = Int32(T3)
        if let first = activeLayers.first {
            encodeDeq(first.ff1Gu, into: deqW)
            rmsH32C(x, first.normFF1, xn)
            barrier([deqW, xn])
        } else {
            encodeDeqCrossKV()
        }
        for (idx, l) in activeLayers.enumerated() {
            // FF1 gate-up (deqW) || prefetch FF1 down (deqW1) across BOTH ff1Gu AND h32Inplace(h)!
            encodeGemmOnly(l.ff1Gu, wBuf: deqW, x: (xn, 0), out: (h, 0), M: T3, N: F, K: D)
            encodeDeq(l.ff1Down, into: deqW1)
            barrier([h])
            h32InplaceC(h, elements: T3 * F)
            barrier([h, deqW1])

            // FF1 down (deqW1) || prefetch attn QKV (deqW) across BOTH ff1Down AND rmsH32(x->xn)!
            encodeGemmOnly(l.ff1Down, wBuf: deqW1, x: (h, 0), out: (x, 0), M: T3, N: D, K: F, scale: 0.5)
            encodeDeq(l.attnQkv, into: deqW)
            barrier([x])
            rmsH32C(x, l.normSelfAtt, xn)
            barrier([xn, deqW])

            // Attn QKV (deqW) || prefetch attn O (deqW1) across QKV + QKNormRope + AttnEnc + h32Inplace(ah)!
            encodeGemmOnly(l.attnQkv, wBuf: deqW, x: (xn, 0), out: (qkv, 0), M: T3, N: 3 * D, K: D)
            encodeDeq(l.attnO, into: deqW1)
            barrier([qkv])

            ce.setComputePipelineState(qkNormRope96)
            ce.setBuffer(qkv, offset: 0, index: 0); ce.setBuffer(buffer, offset: l.attnQn, index: 1)
            ce.setBuffer(buffer, offset: l.attnKn, index: 2); ce.setBuffer(encCosSin, offset: 0, index: 3)
            var rp = (Int32(3 * D), Int32(cfg.encoder.heads), Int32(cfg.encoder.heads), Int32(0), Int32(D), Int32(0), Int32(1), Float(cfg.encoder.eps))
            ce.setBytes(&rp, length: 32, index: 4)
            ce.dispatchThreadgroups(MTLSize(width: T3, height: (2 * cfg.encoder.heads + 3) / 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            barrier([qkv])

            ce.setComputePipelineState(attnEnc)
            ce.setBuffer(qkv, offset: 0, index: 0); ce.setBuffer(ah, offset: 0, index: 1); ce.setBytes(&tBytes, length: 4, index: 2)
            ce.dispatchThreadgroups(MTLSize(width: (T3 + 31) / 32, height: cfg.encoder.heads, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            barrier([ah])
            h32InplaceC(ah, elements: T3 * D)
            barrier([ah, deqW1])

            // Attn O (deqW1) || prefetch conv PW1 (deqW) across attnO + rmsH32!
            encodeGemmOnly(l.attnO, wBuf: deqW1, x: (ah, 0), out: (x, 0), M: T3, N: D, K: D)
            encodeDeq(l.convPw1, into: deqW)
            barrier([x])
            rmsH32C(x, l.normConv, xn)
            barrier([xn, deqW])

            // Conv PW1 (deqW) || prefetch conv PW2 (deqW1) across convPw1 + dwconvSilu + h32Inplace(g2)!
            encodeGemmOnly(l.convPw1, wBuf: deqW, x: (xn, 0), out: (g, 0), M: T3, N: D, K: D)
            encodeDeq(l.convPw2, into: deqW1)
            barrier([g])

            ce.setComputePipelineState(dwconvSilu)
            ce.setBuffer(g, offset: 0, index: 0); ce.setBuffer(convW, offset: l.convDwW, index: 1)
            ce.setBuffer(buffer, offset: l.convDwB, index: 2); ce.setBuffer(g2, offset: 0, index: 3); ce.setBytes(&tBytes, length: 4, index: 4)
            ce.dispatchThreadgroups(MTLSize(width: D / 256, height: (T3 + 3) / 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            barrier([g2])
            h32InplaceC(g2, elements: T3 * D)
            barrier([g2, deqW1])

            // Conv PW2 (deqW1) || prefetch FF2 gate-up (deqW) across convPw2 + rmsH32!
            encodeGemmOnly(l.convPw2, wBuf: deqW1, x: (g2, 0), out: (x, 0), M: T3, N: D, K: D)
            encodeDeq(l.ff2Gu, into: deqW)
            barrier([x])
            rmsH32C(x, l.normFF2, xn)
            barrier([xn, deqW])

            // FF2 gate-up (deqW) || prefetch FF2 down (deqW1) across ff2Gu + h32Inplace(h)!
            encodeGemmOnly(l.ff2Gu, wBuf: deqW, x: (xn, 0), out: (h, 0), M: T3, N: F, K: D)
            encodeDeq(l.ff2Down, into: deqW1)
            barrier([h])
            h32InplaceC(h, elements: T3 * F)
            barrier([h, deqW1])

            // FF2 down (deqW1) || prefetch next layer FF1 gate-up (deqW) or crossKV (deqW)!
            encodeGemmOnly(l.ff2Down, wBuf: deqW1, x: (h, 0), out: (x, 0), M: T3, N: D, K: F, scale: 0.5)
            if idx + 1 < activeLayers.count {
                encodeDeq(activeLayers[idx + 1].ff1Gu, into: deqW)
                barrier([x])
                rmsH32C(x, activeLayers[idx + 1].normFF1, xn)
                barrier([xn, deqW])
            } else {
                encodeDeqCrossKV()
                barrier([x])
            }
        }
        // Final out_norm || prompt embedding (both concurrent, zero conflict; deqW still finishing crossKV!)
        rmsH32C(x, encOutNorm, enc)
        var pRows = Int32(prompt.count)
        ce.setComputePipelineState(decEmbedPipe)
        ce.setBuffer(decHead.buffer, offset: decHead.codesOff, index: 0); ce.setBuffer(decHead.buffer, offset: decHead.scalesOff, index: 1)
        ce.setBuffer(tokens, offset: 0, index: 2); ce.setBuffer(xd, offset: 0, index: 3)
        ce.setBuffer(state, offset: 0, index: 4); ce.setBytes(&pRows, length: 4, index: 5)
        ce.dispatchThreadgroups(MTLSize(width: prompt.count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        barrier([enc, deqW])

        // 4. CrossKV (deqW already pre-dequantized!)
        let dc = cfg.decoder, DD = dc.dim
        encodeGemmOnly(crossKVParts[0], wBuf: deqW, x: (enc, 0), out: (sub0, 0), M: T3, N: dc.layers * 2 * DD, K: D)
        barrier([sub0])
        ce.setComputePipelineState(crossKVNT)
        ce.setBuffer(sub0, offset: 0, index: 0); ce.setBuffer(buffer, offset: crossKNOff, index: 1); ce.setBuffer(crossKV, offset: 0, index: 2)
        var ckvP = (Int32(T3), Int32(maxT3), Int32(dc.layers), Int32(dc.heads), Float(dc.eps))
        ce.setBytes(&ckvP, length: 20, index: 3)
        ce.dispatchThreadgroups(MTLSize(width: T3, height: dc.layers, depth: 1), threadsPerThreadgroup: MTLSize(width: 32 * dc.heads, height: 1, depth: 1))
        ce.endEncoding()
        cb.commit()
        return (cb, T3, melTime)
    }

    private func transcribeChunk(_ audio: ArraySlice<Float>, mode: Engine.Mode, language: String) throws -> (String, Engine.Timing, Bool) {
        let r = try decodeChunk(audio, mode: mode, language: language, guess: [])
        return (detok.decode(r.ids), r.timing, r.hitCap)
    }

    /// `guess` is what the clip might say, as token IDs. It only changes how fast the answer comes (see Draft.metal).
    func decodeChunk(_ audio: ArraySlice<Float>, mode: Engine.Mode, language: String, guess: [Int]) throws
        -> (ids: [Int], timing: Engine.Timing, hitCap: Bool) {
        var timing = Engine.Timing()
        let T = audio.count / cfg.mel.hop
        guard T >= 2 else { return ([], timing, false) }
        guard let prompt = cfg.prompts[language]?[mode.rawValue] else { throw EngineError.badModel("unsupported lang \(language)") }
        let t1 = Date()
        let (cb, T3, melTime) = encodeChunkToCrossKV(audio, prompt: prompt)
        timing.mel = melTime
        let dc = cfg.decoder, DD = dc.dim
        let tok = tokens.contents().assumingMemoryBound(to: Int32.self)
        let st = state.contents().assumingMemoryBound(to: Int32.self)

        // 5. Pipelined packed NF3/NF4 decoder steps!
        let maxSteps = min(maxLen - prompt.count, Engine.tokenCap(encoderFrames: T3))
        initIndirect()
        var encodedSteps = 0
        var inflight: [MTLCommandBuffer] = [cb]
        let qkvN = (dc.heads + 2 * dc.kv_heads) * dc.head_dim
        var sBytes = Int32(T3), dEps = Float(dc.eps), maxT3B = Int32(maxT3)
        var numHeadPairs = Int32((dc.vocab + decHead.perGroup - 1) / decHead.perGroup), numIndirect = Int32(10)

        var checked = false
        if guess.count >= DraftChecker.shortest, let checker = try checker() {
            checker.prepare(guess: guess, prompt: prompt.count, maxSteps: maxSteps)
            var begun = false
            while st[1] == 0 {
                while inflight.count >= 2 { inflight.removeFirst().waitUntilCompleted() }
                if st[1] != 0 { break }
                let cbRound = gpu.queue.makeCommandBuffer()!
                let pass = Pass(cbRound, profiler: nil)
                if !begun { checker.encodeStart(self, pass); begun = true }
                for _ in 0..<2 { checker.encodeRound(self, pass, frames: T3) }
                pass.end()
                cbRound.commit()
                inflight.append(cbRound)
            }
            while inflight.count > 1 { inflight.removeFirst().waitUntilCompleted() }
            inflight.last?.waitUntilCompleted()
            if let err = cb.error ?? inflight.last?.error { throw err }
            checked = st[1] == 1
            encodedSteps = Int(st[0]) + 2 - prompt.count
            if !checked {  // the checker gave up, so start over a token at a time
                st[0] = Int32(prompt.count - 1); st[1] = 0
                encodedSteps = 0
                let cbNext = gpu.queue.makeCommandBuffer()!
                let pass = Pass(cbNext, profiler: nil)
                checker.encodeEmbedding(self, pass, rows: prompt.count, into: xd)
                pass.end()
                cbNext.commit()
                inflight.append(cbNext)
            }
        }

        while encodedSteps < maxSteps && st[1] == 0 {
            while inflight.count >= 2 { inflight.removeFirst().waitUntilCompleted() }
            if st[1] != 0 { break }
            let n = min(8, maxSteps - encodedSteps)
            let cbStep = gpu.queue.makeCommandBuffer()!
            let sp = Pass(cbStep, profiler: nil)
            for s in 0..<n {
                let rows = (encodedSteps == 0 && s == 0) ? prompt.count : 1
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
                gemvNF(sp, decHead, x: xd, xOff: (rows - 1) * DD * 4, out: logits, N: dc.vocab, K: DD, rows: 1, norm: decFinalNorm, indirectSlot: (rows == 1 ? 8 : -1))
                let en = sp.begin("dec_next")
                en.setComputePipelineState(decNextPipe)
                en.setBuffer(logits, offset: 0, index: 0); en.setBuffer(tokens, offset: 0, index: 1)
                en.setBuffer(state, offset: 0, index: 2); en.setBytes(&numHeadPairs, length: 4, index: 3)
                en.setBuffer(decHead.buffer, offset: decHead.codesOff, index: 4); en.setBuffer(decHead.buffer, offset: decHead.scalesOff, index: 5)
                en.setBuffer(xd, offset: 0, index: 6); en.setBuffer(indirectArgs, offset: 0, index: 7); en.setBytes(&numIndirect, length: 4, index: 8)
                if rows == 1 {
                    en.dispatchThreadgroups(indirectBuffer: indirectArgs, indirectBufferOffset: 9 * 12, threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                } else {
                    en.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
            }
            sp.end()
            cbStep.commit()
            inflight.append(cbStep)
            encodedSteps += n
        }
        for c in inflight { c.waitUntilCompleted() }
        if let err = cb.error ?? inflight.compactMap(\.error).first { throw err }
        let count = Int(st[0]) + 2
        let ids = (prompt.count..<min(count, maxLen)).map { Int(tok[$0]) }
        timing.encoder = cb.gpuEndTime - cb.gpuStartTime
        timing.decoder = Date().timeIntervalSince(t1) - timing.encoder
        timing.tokens = ids.count
        timing.steps = encodedSteps
        return (ids, timing, ids.count >= maxSteps && (st[1] == 0 || checked && ids.last != cfg.eos))
    }
}
