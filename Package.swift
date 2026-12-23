// swift-tools-version: 6.0
// Cohere Transcribe 2.0 Nano on Metal: hand-written GPU kernels, no ML framework. See README.md.
import PackageDescription

let package = Package(
    name: "cohere-metal",
    platforms: [.macOS("15.0"), .iOS("18.0")],
    products: [
        .library(name: "CohereMetal", targets: ["CohereMetal"]),
        .executable(name: "cohere-metal", targets: ["cohere-metal"]),
    ],
    targets: [
        .target(
            name: "CohereMetal",
            resources: [.copy("Kernels.metal"), .copy("Alignment.metal"), .copy("Compact.metal"), .copy("Draft.metal")]
        ),
        .executableTarget(name: "cohere-metal", dependencies: ["CohereMetal"]),
        .testTarget(name: "CohereMetalTests", dependencies: ["CohereMetal"]),
    ],
    swiftLanguageModes: [.v5]
)
