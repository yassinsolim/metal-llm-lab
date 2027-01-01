// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "MetalForge",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "MetalForgeCore", targets: ["MetalForgeCore"]),
        .library(name: "MetalForgeShaders", targets: ["MetalForgeShaders"]),
        .executable(name: "metal-forge-cli", targets: ["metal-forge-cli"]),
    ],
    targets: [
        // Copied rather than processed: the loader compiles these sources at run time when no
        // precompiled metallib is supplied.
        .target(name: "MetalForgeShaders", resources: [.copy("Shaders")]),
        .target(name: "MetalForgeCore", dependencies: ["MetalForgeShaders"]),
        .executableTarget(name: "metal-forge-cli", dependencies: ["MetalForgeCore"]),
        .testTarget(name: "MetalForgeTests", dependencies: ["MetalForgeCore"]),
    ]
)
