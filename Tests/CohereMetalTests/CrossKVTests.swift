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
}
