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

    /// The decoder's matrices are unpacked to 4 bits at load: each value must be the unrotated weight, to half a 4-bit step.
    func testDecoderUnpackingMatchesTheFormat() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device required") }
        let gpu = try GPU(), lib = try CompactEngine.compileKernels(gpu.device)
        let h = (0..<32).map { r in (0..<32).map { c in Float((r & c).nonzeroBitCount % 2 == 0 ? 1 : -1) / Float(32).squareRoot() } }
        for bits in [2, 3] {
            let c = Coded(bits: bits, N: 40, K: 1024), n = c.N * c.K
            let codes = c.words.count * 4, book = codes + c.scales.count + c.scales.count % 2
            let file = gpu.device.makeBuffer(length: book + 512, options: .storageModeShared)!
            c.words.withUnsafeBytes { file.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            c.scales.withUnsafeBytes { (file.contents() + codes).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            c.book.withUnsafeBytes { (file.contents() + book).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            let entry = CompactEngine.Entry(offset: 0, scales_offset: codes, book_offset: book, shape: [c.N, c.K], dtype: "tr\(bits)_g64", h32: true)
            let toQ4 = try CompactEngine.TrellisToQ4(gpu: gpu, lib: lib, largest: n)
            let unpack = try gpu.device.makeComputePipelineState(function: lib.makeFunction(name: "dequant_tr\(bits)_to_f16")!)
            let out = try toQ4.add(entry, from: file, unpack: unpack)
            try toQ4.finish()
            let got = gpu.device.makeBuffer(length: out.buffer.length, options: .storageModeShared)!
            let cb = gpu.queue.makeCommandBuffer()!, blit = cb.makeBlitCommandEncoder()!
            blit.copy(from: out.buffer, sourceOffset: 0, to: got, destinationOffset: 0, size: got.length)
            blit.endEncoding(); cb.commit(); cb.waitUntilCompleted()

            let nibbles = got.contents().assumingMemoryBound(to: UInt8.self)
            let steps = (got.contents() + out.scalesOff).assumingMemoryBound(to: SIMD2<Float16>.self)  // step, lowest value
            for row in 0..<c.N { for g in 0..<c.K / 32 {
                let turned = (0..<32).map { c.weight(row, g * 32 + $0) }
                let i = row * c.K / 32 + g, size = turned.map(abs).max()!
                for k in 0..<32 {
                    let want = (0..<32).reduce(Float(0)) { $0 + h[k][$1] * turned[$1] }
                    let byte = nibbles[i * 16 + k % 16], code = k < 16 ? byte & 15 : byte >> 4
                    let value = Float(code) * Float(steps[i].x) + Float(steps[i].y)
                    XCTAssertEqual(value, want, accuracy: Float(steps[i].x) * 0.51 + size * 0.02 + 1e-4, "\(bits) bits, row \(row), column \(g * 32 + k)")
                }
            } }
        }
    }

    func testBadEntriesAreRefused() throws {
        func entry(_ dtype: String = "tr2_g64", _ shape: [Int] = [8, 128], scales: Int? = 256, book: Int? = 272, h32: Bool? = true) -> CompactEngine.Entry {
            CompactEngine.Entry(offset: 0, scales_offset: scales, book_offset: book, shape: shape, dtype: dtype, h32: h32)
        }
        XCTAssertNoThrow(try entry().checkTrellis("w", fileLength: 784))
        XCTAssertThrowsError(try entry().checkTrellis("w", fileLength: 783), "codebook runs past the end")
        XCTAssertThrowsError(try entry("tr4_g64").checkTrellis("w", fileLength: 4096))
        XCTAssertThrowsError(try entry("tr2_g64", [8, 100]).checkTrellis("w", fileLength: 4096))
        XCTAssertThrowsError(try entry(book: nil).checkTrellis("w", fileLength: 4096))
        XCTAssertThrowsError(try entry(book: 273).checkTrellis("w", fileLength: 4096))
        XCTAssertThrowsError(try entry(h32: nil).checkTrellis("w", fileLength: 4096))
    }
}
