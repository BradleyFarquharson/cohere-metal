import Foundation
import Metal
import XCTest

@testable import CohereMetal

/// Checking a guessed transcript (Draft.metal): its matrix multiply against the CPU, and its bookkeeping against a
/// decoder that always wants to write one known text.
final class DraftTests: XCTestCase {
    private func setUpGPU() throws -> (GPU, MTLLibrary) {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal device required") }
        let gpu = try GPU()
        return (gpu, try DraftChecker.compileKernels(gpu.device))
    }

    private func pipeline(_ gpu: GPU, _ lib: MTLLibrary, _ name: String, epi: Engine.Epi = .store, normed: Bool = false) throws -> MTLComputePipelineState {
        let constants = MTLFunctionConstantValues()
        var e = epi.rawValue, n = normed
        constants.setConstantValue(&e, type: .int, index: 0)
        constants.setConstantValue(&n, type: .bool, index: 1)
        return try gpu.device.makeComputePipelineState(function: lib.makeFunction(name: name, constantValues: constants))
    }

    private func buffer<T>(_ gpu: GPU, _ v: [T]) -> MTLBuffer {
        v.withUnsafeBytes { gpu.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
    }

    func testMultiplyMatchesTheCPU() throws {
        let (gpu, lib) = try setUpGPU()
        let rows = 32, K = 256, G = K / 32, eps: Float = 1e-5
        var rng = SystemRandomNumberGenerator()
        for (sgs, epi, normed) in [(4, Engine.Epi.store, true), (8, .store, false), (4, .swiglu, true), (8, .swiglu, true), (4, .residual, false), (8, .residual, true), (4, .float, true)] {
            let N = 96, wRows = epi == .swiglu ? 2 * N : N, label = "\(sgs) \(epi) \(normed)"
            let nibbles = (0..<wRows * K / 2).map { _ in UInt8.random(in: 0...255, using: &rng) }
            let steps = (0..<wRows * G).map { _ in SIMD2<Float16>(Float16.random(in: 0.002...0.02, using: &rng), Float16.random(in: -0.15 ... 0, using: &rng)) }
            let xf = (0..<rows * K).map { _ in Float.random(in: -2...2, using: &rng) }, norm = (0..<K).map { _ in Float.random(in: 0.5...1.5, using: &rng) }
            let start = (0..<rows * N).map { _ in Float.random(in: -1...1, using: &rng) }
            let source = normed ? buffer(gpu, xf) : buffer(gpu, xf.map { Float16($0) })
            let input = gpu.buffer(bytes: rows * K * 2), sums = gpu.buffer(bytes: rows * G * 4), state = buffer(gpu, [Int32](repeating: 0, count: 8))
            let wide = epi == .residual || epi == .float
            let out = wide ? buffer(gpu, start) : gpu.buffer(bytes: rows * N * 2)
            var k = Int32(K), e4 = eps, dims = (Int32(N), Int32(K))
            let cb = gpu.queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
            e.setComputePipelineState(try pipeline(gpu, lib, "draft_input", normed: normed))
            e.setBuffer(source, offset: 0, index: 0); e.setBuffer(buffer(gpu, norm), offset: 0, index: 1)
            e.setBuffer(input, offset: 0, index: 2); e.setBuffer(sums, offset: 0, index: 3)
            e.setBytes(&k, length: 4, index: 4); e.setBytes(&e4, length: 4, index: 5); e.setBuffer(state, offset: 0, index: 6)
            e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            e.setComputePipelineState(try pipeline(gpu, lib, "draft_gemm_\(sgs)", epi: epi))
            e.setBuffer(input, offset: 0, index: 0); e.setBuffer(buffer(gpu, nibbles), offset: 0, index: 1)
            e.setBuffer(buffer(gpu, steps), offset: 0, index: 2); e.setBuffer(sums, offset: 0, index: 3)
            e.setBuffer(out, offset: 0, index: 4); e.setBytes(&dims, length: 8, index: 5); e.setBuffer(state, offset: 0, index: 6)
            e.setThreadgroupMemoryLength((sgs - 1) * 16 * 32 * 4 * (epi == .swiglu ? 2 : 1), index: 0)
            e.dispatchThreadgroups(MTLSize(width: N / 32, height: rows / 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 32 * sgs, height: 1, depth: 1))
            e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            if let error = cb.error { throw error }

            func weight(_ n: Int, _ j: Int) -> Float {
                let g = n * G + j / 32, byte = nibbles[g * 16 + j % 16], code = j % 32 < 16 ? byte & 15 : byte >> 4
                return Float(code) * Float(steps[g].x) + Float(steps[g].y)
            }
            let W = (0..<wRows).map { n in (0..<K).map { weight(n, $0) } }
            var worst: Float = 0
            for m in 0..<rows {
                var x = Array(xf[m * K..<(m + 1) * K])
                if normed {
                    let r = 1 / (x.reduce(0) { $0 + $1 * $1 } / Float(K) + eps).squareRoot()
                    for j in 0..<K { x[j] *= r * norm[j] }
                }
                func dot(_ n: Int) -> Float { zip(W[n], x).reduce(0) { $0 + $1.0 * $1.1 } }
                for n in 0..<N {
                    var want = dot(n)
                    if epi == .swiglu { want = want / (1 + exp(-want)) * dot(n + N) }
                    if epi == .residual { want += start[m * N + n] }
                    let got = wide ? out.contents().load(fromByteOffset: (m * N + n) * 4, as: Float.self) : Float(out.contents().load(fromByteOffset: (m * N + n) * 2, as: Float16.self))
                    worst = max(worst, abs(got - want) / (1 + abs(want)))
                }
            }
            XCTAssertLessThan(worst, 0.004, label)
        }
    }

    /// Runs the real accept kernel against a pretend decoder that writes `truth`, and talks nonsense after a wrong token.
    private func settle(_ gpu: GPU, _ lib: MTLLibrary, truth: [Int32], guess: [Int32], rows: Int, prompt: Int, maxSteps: Int, maxLen: Int, closeCall: Int = -1) throws
        -> (settled: [Int32], done: Int32, rounds: Int, grids: [UInt32]) {
        let eos: Int32 = 3
        let start = try pipeline(gpu, lib, "draft_start"), accept = try pipeline(gpu, lib, "draft_accept")
        let state = buffer(gpu, [Int32(prompt - 1), 0, Int32(prompt), Int32(maxLen), eos, 0, 0, 0])
        let tokens = buffer(gpu, (0..<maxLen).map { $0 < prompt ? Int32(9) : -1 } + [77, 77]), draft = buffer(gpu, guess + [0])
        let round = buffer(gpu, [Int32(rows), Int32(prompt - 1), 0, Int32(guess.count), Int32(prompt + maxSteps - 1)] + [Int32](repeating: 0, count: 11))
        round.contents().storeBytes(of: Float.infinity, toByteOffset: 36, as: Float.self)
        let choices = gpu.buffer(bytes: rows * 8), grids = buffer(gpu, [UInt32](repeating: 5, count: 21))
        let st = state.contents().assumingMemoryBound(to: Int32.self), tok = tokens.contents().assumingMemoryBound(to: Int32.self)
        func run(_ pipe: MTLComputePipelineState) {
            let cb = gpu.queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
            e.setComputePipelineState(pipe)
            for (i, b) in [round, state, tokens, draft, choices, grids].enumerated() { e.setBuffer(b, offset: 0, index: i) }
            let one = MTLSize(width: 1, height: 1, depth: 1)
            e.dispatchThreads(one, threadsPerThreadgroup: one); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        }
        run(start)
        var rounds = 0
        while st[1] == 0, rounds < 1000 {
            let first = Int(st[0]) - rows + 1
            XCTAssertGreaterThanOrEqual(first, 0)
            XCTAssertLessThan(Int(st[0]), maxLen)
            for i in 0..<rows {
                let at = first + i + 1 - prompt  // which token of the text this row's successor is
                let right = at >= 0 && at < truth.count && (0..<at).allSatisfy { tok[prompt + $0] == truth[$0] }
                choices.contents().storeBytes(of: right ? truth[at] : 5, toByteOffset: i * 8, as: Int32.self)
                choices.contents().storeBytes(of: Float(at == closeCall ? 0.01 : 1), toByteOffset: i * 8 + 4, as: Float.self)
            }
            run(accept)
            rounds += 1
        }
        XCTAssertEqual(tok[maxLen], 77, "wrote past the end")
        let known = Int(round.contents().load(fromByteOffset: 4, as: Int32.self))
        if st[1] == 1 { XCTAssertEqual(Int(st[0]), known - 1) }
        return ((prompt..<max(known + 1, prompt)).map { tok[$0] }, st[1], rounds, (0..<21).map { grids.contents().load(fromByteOffset: $0 * 4, as: UInt32.self) })
    }

    func testOnlyTheDecodersOwnTokensAreKept() throws {
        let (gpu, lib) = try setUpGPU()
        var rng = SystemRandomNumberGenerator()
        for trial in 0..<120 {
            let n = Int.random(in: 1...90, using: &rng), rows = [16, 32, 48][trial % 3], prompt = [4, 8, 11][trial / 3 % 3]
            let truth = (0..<n).map { _ in Int32.random(in: 10...4000, using: &rng) } + [3]
            let wrong = [0, 0.05, 0.3, 1][trial % 4]
            var guess: [Int32] = []
            for t in truth.dropLast() {
                guard Double.random(in: 0..<1, using: &rng) < wrong else { guess.append(t); continue }
                switch Int.random(in: 0..<3, using: &rng) {
                case 0: guess.append(Int32.random(in: 10...4000, using: &rng))
                case 1: guess += [t, Int32.random(in: 10...4000, using: &rng)]
                default: break
                }
            }
            let maxSteps = trial % 5 == 0 ? max(1, n / 2) : 200
            let r = try settle(gpu, lib, truth: truth, guess: guess, rows: rows, prompt: prompt, maxSteps: maxSteps, maxLen: 256)
            let what = "trial \(trial)"
            XCTAssertEqual(r.settled, Array(truth.prefix(r.settled.count)), what)
            XCTAssertLessThanOrEqual(r.settled.count, maxSteps, what)
            if r.done == 1 { XCTAssertEqual(r.settled.count, min(truth.count, maxSteps), what) } else { XCTAssertEqual(r.done, 2, what) }
            // an empty guess is given up before the first round, which is what would set these
            if !guess.isEmpty { XCTAssertEqual(r.grids, [UInt32](repeating: 0, count: 21), "\(what): later rounds should have nothing to do") }
            if wrong == 0 { XCTAssertLessThanOrEqual(r.rounds, n / (rows - 1) + 3, what) }
            if wrong == 1, n > 20 {
                XCTAssertEqual(r.done, 2, what)
                XCTAssertLessThanOrEqual(r.rounds, 12, "\(what): should give up on a bad guess soon")
            }
        }
    }

    /// A close call ends the checking, but only once the decoder really gets to it.
    func testACloseCallStartsOver() throws {
        let (gpu, lib) = try setUpGPU()
        let truth = (0..<60).map { Int32(10 + $0) } + [3]
        for at in [0, 5, 31, 60] {
            let r = try settle(gpu, lib, truth: truth, guess: truth, rows: 32, prompt: 8, maxSteps: 200, maxLen: 256, closeCall: at)
            XCTAssertEqual(r.done, 2, "\(at)")
            XCTAssertEqual(r.grids, [UInt32](repeating: 0, count: 21), "\(at)")
        }
        let r = try settle(gpu, lib, truth: truth, guess: truth, rows: 32, prompt: 8, maxSteps: 30, maxLen: 256, closeCall: 40)
        XCTAssertEqual(r.done, 1)
    }

    /// A guess has to leave room in the decoder's memory for whole rounds.
    func testRoundsStopBeforeTheEndOfMemory() throws {
        let (gpu, lib) = try setUpGPU()
        let truth = (0..<100).map { Int32(10 + $0) }
        let r = try settle(gpu, lib, truth: truth, guess: truth, rows: 48, prompt: 8, maxSteps: 56, maxLen: 64)
        XCTAssertEqual(r.done, 2)
        XCTAssertEqual(r.settled, Array(truth.prefix(r.settled.count)))
        XCTAssertGreaterThan(r.settled.count, 10)
    }
}
