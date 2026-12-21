import Foundation
import Metal
import XCTest

@testable import CohereMetal

/// The trellis-coded weights (tools/trellis.py) against a plain CPU version that follows the format's definition.
final class TrellisTests: XCTestCase {
    private struct Coded {
        let bits: Int, N: Int, K: Int
        var codes: [Int] = []  // [N, K]
        var words: [UInt32] = []
        var scales: [Int8] = []
        var book: [Float16] = []

        init(bits: Int, N: Int, K: Int) {
            self.bits = bits; self.N = N; self.K = K
            var rng = SystemRandomNumberGenerator()
            codes = (0..<N * K).map { _ in Int.random(in: 0..<(1 << bits), using: &rng) }
            scales = (0..<N * K / 64).map { _ in Int8.random(in: -60 ... 12, using: &rng) }
            book = (0..<256).map { _ in Float16.random(in: -3...3, using: &rng) }
            let per = bits == 2 ? 4 : 6
            words = [UInt32](repeating: 0, count: N * K / 64 * per)
            for i in codes.indices {
                let g = i / 64, q = i % 64 / 16, j = i % 16
                words[g * per + q] |= UInt32(codes[i] & 3) << (2 * j)
                if bits == 3 { words[g * per + 4 + q / 2] |= UInt32(codes[i] >> 2) << (8 * (j / 4) + j % 4 + 4 * (q % 2)) }
            }
        }

        /// The value a weight stands for: looked up with its own bits and those of the rows above, then scaled.
        func weight(_ n: Int, _ k: Int) -> Float {
            var window = 0
            for up in 0..<4 where up <= n { window |= codes[(n - up) * K + k] << (bits * up) }
            return Float(book[window & 255]) * exp2(Float(scales[(n * K + k) / 64]) / 8)
        }
    }

    private func buffer<T>(_ gpu: GPU, _ v: [T]) -> MTLBuffer {
        v.withUnsafeBytes { gpu.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
    }

    private func run(_ gpu: GPU, _ body: (MTLComputeCommandEncoder) -> Void) throws {
        let cb = gpu.queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
        body(e)
        e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        if let error = cb.error { throw error }
    }

    func testUnpackingMatchesTheFormat() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device required") }
        let gpu = try GPU(), lib = try CompactEngine.compileKernels(gpu.device)
        for bits in [2, 3] {
            let c = Coded(bits: bits, N: 37, K: 768)
            let pipe = try gpu.device.makeComputePipelineState(function: lib.makeFunction(name: "dequant_tr\(bits)_to_f16")!)
            let out = buffer(gpu, [Float16](repeating: 19, count: c.N * c.K + 64))
            var dims = SIMD2<Int32>(Int32(c.N * c.K / 64), Int32(c.K / 64))
            try run(gpu) { e in
                e.setComputePipelineState(pipe)
                e.setBuffer(buffer(gpu, c.words), offset: 0, index: 0); e.setBuffer(buffer(gpu, c.scales), offset: 0, index: 1)
                e.setBuffer(out, offset: 0, index: 2); e.setBytes(&dims, length: 8, index: 3)
                e.setBuffer(buffer(gpu, c.book), offset: 0, index: 4)
                e.dispatchThreadgroups(MTLSize(width: (c.N * c.K / 16 + 255) / 256, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            let got = out.contents().assumingMemoryBound(to: Float16.self)
            for n in 0..<c.N { for k in 0..<c.K {
                let want = c.weight(n, k)
                XCTAssertEqual(Float(got[n * c.K + k]), want, accuracy: abs(want) * 0.003 + 1e-4, "\(bits) bits, row \(n), column \(k)")
            } }
            for i in 0..<64 { XCTAssertEqual(got[c.N * c.K + i], 19, "wrote past the end") }
        }
    }

    func testDecoderMultiplyMatchesTheFormat() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device required") }
        let gpu = try GPU(), lib = try CompactEngine.compileKernels(gpu.device)
        let h = (0..<32).map { r in (0..<32).map { c in Float((r & c).nonzeroBitCount % 2 == 0 ? 1 : -1) / Float(32).squareRoot() } }
        for (bits, name, perGroup, threads) in [(2, "r1_s2", 4, 64), (3, "r1_s2", 4, 64), (2, "r4_s8", 64, 256), (3, "r4_s8", 64, 256)] {
            let c = Coded(bits: bits, N: 96, K: 1024)
            let x = (0..<c.K).map { Float16(Float(($0 * 37) % 251 - 125) / 128) }
            let constants = MTLFunctionConstantValues()
            var epi: Int32 = 5, no = false, yes = true  // 5: write floats
            constants.setConstantValue(&epi, type: .int, index: 0)
            for i in 1...3 { constants.setConstantValue(&no, type: .bool, index: i) }
            constants.setConstantValue(&yes, type: .bool, index: 4)
            let pipe = try gpu.device.makeComputePipelineState(function: lib.makeFunction(name: "gemv_nf\(bits)_\(name)", constantValues: constants))
            let out = buffer(gpu, [Float](repeating: 0, count: c.N))
            var params = (Int32(c.N), Int32(c.K), Int32(1), Float(1), Float(1e-5))
            try run(gpu) { e in
                e.setComputePipelineState(pipe)
                e.setBuffer(buffer(gpu, c.words), offset: 0, index: 0); e.setBuffer(buffer(gpu, x), offset: 0, index: 1)
                e.setBuffer(buffer(gpu, c.scales), offset: 0, index: 2); e.setBuffer(out, offset: 0, index: 3)
                e.setBytes(&params, length: 20, index: 4); e.setBuffer(buffer(gpu, [Int32](repeating: 0, count: 8)), offset: 0, index: 5)
                e.setBuffer(buffer(gpu, [Float](repeating: 1, count: c.K)), offset: 0, index: 6)
                e.setBuffer(buffer(gpu, c.book), offset: 0, index: 7)
                e.setThreadgroupMemoryLength(c.K * 2, index: 0)
                e.dispatchThreadgroups(MTLSize(width: (c.N + perGroup - 1) / perGroup, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            }
            let turned = (0..<c.K).map { k in (0..<32).reduce(Float(0)) { $0 + h[k % 32][$1] * Float(x[k / 32 * 32 + $1]) } }
            let got = out.contents().assumingMemoryBound(to: Float.self)
            for n in 0..<c.N {
                var want: Float = 0, size: Float = 0
                for k in 0..<c.K { let t = c.weight(n, k) * turned[k]; want += t; size += abs(t) }
                XCTAssertEqual(got[n], want, accuracy: size * 0.002 + 1e-4, "\(bits) bits, \(name), row \(n)")
            }
        }
    }
}
