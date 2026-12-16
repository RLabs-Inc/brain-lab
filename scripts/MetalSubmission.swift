// A matched API comparison for Apple silicon. Run through check-metal4.sh.
// The only input is a generated synthetic case on a pipe. The CPU oracle
// and expected counts are never allocated as Metal resources.
import Foundation
import Metal

struct Failure: Error, CustomStringConvertible {
  var description: String
  init(_ text: String) { description = text }
}

struct Fixture: Decodable {
  let seed: UInt64
  let graph: [UInt32]
  let ticks: Int
  let input, oracle, counts: [UInt32]
}

func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

// A single producer and consumer, with all reads ordered by the semaphore.
final class Completion: @unchecked Sendable {
  private let done = DispatchSemaphore(value: 0)
  private var error: Error?
  private var span: Double = 0
  func finish(_ error: Error?, _ start: Double, _ end: Double) {
    self.error = error
    span = start > 0 && end > start ? end - start : 0
    done.signal()
  }
  func receive() throws -> UInt64 {
    guard done.wait(timeout: .now() + 10) == .success else {
      throw Failure("GPU completion timeout")
    }
    if let error { throw error }
    guard span > 0 else { throw Failure("Unavailable GPU timestamps") }
    return UInt64((span * 1e9).rounded())
  }
}

struct Sample {
  let wall, encode, gpu: UInt64
}

struct Summary: Encodable {
  let seed: UInt64
  let streams, trials, ticks: Int
  let method: String
  let wall_ns, p95_ns, encode_ns, gpu_ns: UInt64
}

func measure(
  _ f: Fixture, _ device: MTLDevice, _ pipeline: MTLComputePipelineState,
  streams: Int
) throws {
  let width = f.ticks * 6
  let words = streams * width
  func buffer(_ n: Int) throws -> MTLBuffer {
    guard let buf = device.makeBuffer(length: 4 * n, options: .storageModeShared) else {
      throw Failure("Metal buffer allocation failed")
    }
    return buf
  }
  let graph = try buffer(f.graph.count)
  let input = try buffer(words)
  let trace = try buffer(words)
  let stats = try buffer(4 * streams)
  let ticks = try buffer(1)
  f.graph.withUnsafeBytes {
    graph.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
  }
  ticks.contents().storeBytes(of: UInt32(f.ticks), as: UInt32.self)
  let buffers = [graph, input, trace, stats, ticks]
  let grid = MTLSize(width: streams, height: 1, depth: 1)
  let group = MTLSize(width: pipeline.threadExecutionWidth, height: 1, depth: 1)
  guard let original = device.makeCommandQueue(),
    let modern = device.makeMTL4CommandQueue(),
    let reusable = device.makeCommandBuffer(),
    let allocator = device.makeCommandAllocator()
  else {
    throw Failure("Unable to create command resources")
  }

  let descriptor = MTL4ArgumentTableDescriptor()
  descriptor.maxBufferBindCount = buffers.count
  let table = try device.makeArgumentTable(descriptor: descriptor)
  let resident = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
  for (i, b) in buffers.enumerated() {
    table.setAddress(b.gpuAddress, index: i)
    resident.addAllocation(b)
  }
  resident.commit()
  modern.addResidencySet(resident)
  defer { modern.removeResidencySet(resident) }

  func cycle(
    _ isModern: Bool, _ source: [UInt32], _ expected: [UInt32],
    _ requiredCounts: [UInt32]
  ) throws -> Sample {
    // A no-op must not pass by reusing the other API's previous result.
    memset(trace.contents(), 255, trace.length)
    memset(stats.contents(), 255, stats.length)
    let done = Completion()
    let start = now()
    source.withUnsafeBytes {
      input.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
    }
    let beforeEncoding = now()
    if isModern {
      // The previous submission has completed before we reset.
      allocator.reset()
      reusable.beginCommandBuffer(allocator: allocator)
      guard let encoder = reusable.makeComputeCommandEncoder() else {
        throw Failure("No Metal 4 compute encoder")
      }
      encoder.setComputePipelineState(pipeline)
      encoder.setArgumentTable(table)
      encoder.dispatchThreadgroups(threadgroupsPerGrid: grid, threadsPerThreadgroup: group)
      encoder.endEncoding()
      reusable.endCommandBuffer()
      let options = MTL4CommitOptions()
      options.addFeedbackHandler { feedback in
        done.finish(feedback.error, feedback.gpuStartTime, feedback.gpuEndTime)
      }
      modern.commit([reusable], options: options)
    } else {
      guard let command = original.makeCommandBuffer(),
        let encoder = command.makeComputeCommandEncoder()
      else {
        throw Failure("No original compute encoder")
      }
      encoder.setComputePipelineState(pipeline)
      for (i, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: i) }
      encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
      encoder.endEncoding()
      command.addCompletedHandler { command in
        done.finish(command.error, command.gpuStartTime, command.gpuEndTime)
      }
      command.commit()
    }
    let encoded = now() - beforeEncoding
    let gpu = try done.receive()
    let output = Array(
      UnsafeBufferPointer(
        start: trace.contents().assumingMemoryBound(to: UInt32.self), count: words))
    let counts = Array(
      UnsafeBufferPointer(
        start: stats.contents().assumingMemoryBound(to: UInt32.self), count: 4 * streams))
    let wall = now() - start
    guard output == expected, counts == requiredCounts else {
      throw Failure("Trace or work mismatch for \(streams) queries")
    }
    return Sample(wall: wall, encode: encoded, gpu: gpu)
  }

  var samples = [[Sample](), [Sample]()]
  for i in 0..<106 {
    let offset = streams == 1 ? i % (f.input.count / width) : 0
    let range = offset * width..<(offset * width + words)
    let source = Array(f.input[range])
    let expected = Array(f.oracle[range])
    let counts = Array(f.counts[offset * 4..<(offset * 4 + streams * 4)])
    for j in 0..<2 {
      let method = (i + j) % 2
      let sample = try autoreleasepool { try cycle(method == 1, source, expected, counts) }
      if i >= 5 { samples[method].append(sample) }
    }
  }
  for (i, s) in samples.enumerated() {
    let wall = s.map(\.wall).sorted()
    let report = Summary(
      seed: f.seed, streams: streams, trials: s.count, ticks: f.ticks,
      method: i == 0 ? "original" : "metal4",
      wall_ns: wall[50], p95_ns: wall[95],
      encode_ns: s.map(\.encode).sorted()[50], gpu_ns: s.map(\.gpu).sorted()[50])
    print(String(decoding: try JSONEncoder().encode(report), as: UTF8.self))
  }
}

func run() throws {
  guard let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.metal4) else {
    throw Failure("A Metal 4 GPU is required")
  }
  let f = try JSONDecoder().decode(
    Fixture.self, from: FileHandle.standardInput.readDataToEndOfFile())
  // Validate layout bounds before passing any address to the device.
  let edgeCount = 8 * 32 + 2 * 32 * 24
  guard f.ticks == 43, f.input.count == 240 * 6 * f.ticks, f.oracle.count == f.input.count,
    f.counts.count == 240 * 4, f.graph.count > edgeCount
  else {
    throw Failure("Unexpected fixture dimensions")
  }
  let n = Int(f.graph[edgeCount])
  guard f.graph.count == edgeCount + 1 + n * 8 else { throw Failure("Invalid projection bank") }
  for i in 0..<32 {
    guard f.graph[6 * 32 + i] >> 24 == 0 else { throw Failure("Invalid delay") }
  }
  for i in stride(from: 8 * 32, to: edgeCount, by: 2) {
    guard Int(f.graph[i]) + Int(f.graph[i + 1]) <= n else { throw Failure("Invalid contact range") }
  }
  for pair in f.graph[(edgeCount + 1)..<(edgeCount + 1 + n)] {
    guard pair >> 16 < 32 * 24, pair & 65535 < 32 * 24 else { throw Failure("Invalid tap") }
  }
  let source = try String(contentsOfFile: "crates/brain-gpu/shaders/lanes.metal", encoding: .utf8)
  let library = try device.makeLibrary(
    source: "#define DELAYS 24u\n#define CAP 64u\n#define ADAPTIVE 0\n#define SPARSE 1\n" + source,
    options: nil)
  guard let kernel = library.makeFunction(name: "lanes") else { throw Failure("No lane kernel") }
  let pipeline = try device.makeComputePipelineState(function: kernel)
  guard pipeline.threadExecutionWidth == 32 else { throw Failure("Expected 32 lanes") }
  for streams in [1, 240] { try measure(f, device, pipeline, streams: streams) }
}

do { try run() } catch {
  FileHandle.standardError.write(Data("Submission comparison failed: \(error)\n".utf8))
  exit(1)
}
