import Metal
import XCTest
@testable import CohereMetal

final class CrossKVTests: XCTestCase {
    func testMappedAndInterleavedCrossKV() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device required") }
        let bytes: [UInt8] = [0, 1, 2, 3, 4, 5, 6, 7]
        let weights = try XCTUnwrap(device.makeBuffer(bytes: bytes, length: bytes.count, options: .storageModeShared))
        XCTAssertNil(try Engine.copyInterleavedCrossKV(weights, offsets: [2, 4, 6], layerBytes: 2))
        let copy = try XCTUnwrap(Engine.copyInterleavedCrossKV(weights, offsets: [2, 4, 0], layerBytes: 2))
        XCTAssertEqual(Data(bytes: copy.contents(), count: 6), Data([2, 3, 4, 5, 0, 1]))
    }

    func testSplit4CrossAttentionMatchesStandardOnInterleavedKV() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device required") }
        let gpu = try GPU()
        let refPipe = try gpu.pipeline("dec_cross_attn")
        let splitPipe = try gpu.pipeline("dec_cross_attn_split4")

        let H = 8, HD = 128, S = 300, maxT3 = 320, splits = 4
        let q: [Float16] = (0..<(H * HD)).map { Float16(Float(($0 * 37 + 11) % 251 - 125) / 128) }
        let qw: [Float] = (0..<HD).map { 1.0 + Float(($0 * 19 + 5) % 97 - 48) / 256 }
        // Interleaved layout: [H][maxT3][2 * HD] (K then V per frame)
        let kv: [Float16] = (0..<(H * maxT3 * 2 * HD)).map { Float16(Float(($0 * 29 + 7) % 251 - 125) / 128) }
        let st: [Int32] = [0, 0, 0, 0]

        func makeBuf<T>(_ vals: [T]) -> MTLBuffer {
            vals.withUnsafeBytes { gpu.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        }
        let qBuf = makeBuf(q), qwBuf = makeBuf(qw), kvBuf = makeBuf(kv), stBuf = makeBuf(st)
        let refOut = gpu.device.makeBuffer(length: H * HD * 2, options: .storageModeShared)!
        let splitOut = gpu.device.makeBuffer(length: H * splits * HD * 2, options: .storageModeShared)!
        let splitML = gpu.device.makeBuffer(length: H * splits * 8, options: .storageModeShared)!

        var sParam = Int32(S), eps: Float = 1e-5, maxParam = Int32(maxT3), rows = Int32(1)
        let cb = gpu.queue.makeCommandBuffer()!
        let e = cb.makeComputeCommandEncoder()!

        e.setComputePipelineState(refPipe)
        e.setBuffer(qBuf, offset: 0, index: 0)
        e.setBuffer(qwBuf, offset: 0, index: 1)
        e.setBuffer(kvBuf, offset: 0, index: 2)
        e.setBuffer(refOut, offset: 0, index: 3)
        e.setBuffer(stBuf, offset: 0, index: 4)
        e.setBytes(&sParam, length: 4, index: 5)
        e.setBytes(&eps, length: 4, index: 6)
        e.setBytes(&maxParam, length: 4, index: 7)
        e.setBytes(&rows, length: 4, index: 8)
        e.dispatchThreadgroups(MTLSize(width: H, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        e.setComputePipelineState(splitPipe)
        e.setBuffer(qBuf, offset: 0, index: 0)
        e.setBuffer(qwBuf, offset: 0, index: 1)
        e.setBuffer(kvBuf, offset: 0, index: 2)
        e.setBuffer(splitOut, offset: 0, index: 3)
        e.setBuffer(stBuf, offset: 0, index: 4)
        e.setBytes(&sParam, length: 4, index: 5)
        e.setBytes(&eps, length: 4, index: 6)
        e.setBytes(&maxParam, length: 4, index: 7)
        e.setBuffer(splitML, offset: 0, index: 8)
        e.dispatchThreadgroups(MTLSize(width: H * splits, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error { throw err }

        let refPtr = refOut.contents().assumingMemoryBound(to: Float16.self)
        let spPtr = splitOut.contents().assumingMemoryBound(to: Float16.self)
        let mlPtr = splitML.contents().assumingMemoryBound(to: SIMD2<Float>.self)

        var maxErr: Float = 0
        for h in 0..<H {
            var mMax: Float = -1e30
            for sp in 0..<splits { mMax = max(mMax, mlPtr[h * splits + sp].x) }
            var w = [Float](repeating: 0, count: splits)
            var sumL: Float = 0
            for sp in 0..<splits {
                let ml = mlPtr[h * splits + sp]
                w[sp] = ml.y > 0 ? ml.y * exp2(ml.x - mMax) : 0
                sumL += w[sp]
            }
            for d in 0..<HD {
                var acc: Float = 0
                for sp in 0..<splits { acc += (w[sp] / sumL) * Float(spPtr[(h * splits + sp) * HD + d]) }
                let refVal = Float(refPtr[h * HD + d])
                maxErr = max(maxErr, abs(acc - refVal))
            }
        }
        XCTAssertLessThan(maxErr, 2e-3, "split4 cross-attention diverged from dec_cross_attn on interleaved K/V")
    }
}
