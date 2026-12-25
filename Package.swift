// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "WholeChip",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(name: "Bridge", targets: ["Bridge"]),
        .library(name: "Reference", targets: ["Reference"]),
        .library(name: "Engine", targets: ["Engine"]),
        .library(name: "HybridEngine", targets: ["HybridEngine"]),
        .library(name: "ServingEngine", targets: ["ServingEngine"]),
        .executable(name: "ne-probe", targets: ["ne-probe"]),
        .executable(name: "ne-block-check", targets: ["ne-block-check"]),
        .executable(name: "ne-train", targets: ["ne-train"]),
        .executable(name: "ne-serve", targets: ["ne-serve"]),
        .executable(name: "WholeChip", targets: ["WholeChipApp"]),
    ],
    targets: [
        .target(
            name: "BridgeObjC",
            publicHeadersPath: "include",
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("IOSurface"),
            ]
        ),
        .target(
            name: "Bridge",
            dependencies: ["BridgeObjC"],
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("IOSurface"),
                .linkedFramework("Metal"),
                .linkedFramework("Accelerate"),
            ]
        ),
        .target(
            name: "Reference",
            linkerSettings: [
                .linkedFramework("Accelerate"),
            ]
        ),
        .target(
            name: "Engine",
            dependencies: ["Bridge", "Reference"],
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("IOSurface"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Metal"),
            ]
        ),
        .target(
            name: "HybridEngine",
            dependencies: ["Bridge", "Reference", "Engine"],
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("IOSurface"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalPerformanceShaders"),
            ]
        ),
        .target(
            name: "ServingEngine",
            dependencies: ["Bridge", "Reference", "Engine", "HybridEngine"],
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("IOSurface"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalPerformanceShaders"),
            ]
        ),
        .executableTarget(
            name: "ne-serve",
            dependencies: ["Bridge", "Reference", "Engine", "HybridEngine", "ServingEngine"],
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalPerformanceShaders"),
            ]
        ),
        .testTarget(
            name: "ServingTests",
            dependencies: ["ServingEngine", "HybridEngine", "Engine", "Reference"]
        ),
        .executableTarget(
            name: "WholeChipApp",
            dependencies: ["Bridge", "Reference", "Engine", "HybridEngine", "ServingEngine"],
            linkerSettings: [
                .linkedFramework("SwiftUI"),
                .linkedFramework("AppKit"),
                .linkedFramework("Charts"),
                .linkedFramework("UniformTypeIdentifiers"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalPerformanceShaders"),
            ]
        ),
        .executableTarget(
            name: "ne-probe",
            dependencies: ["Bridge", "Reference"],
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("IOSurface"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalPerformanceShaders"),
            ]
        ),
        .executableTarget(
            name: "ne-block-check",
            dependencies: ["Bridge", "Reference", "Engine"],
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Metal"),
            ]
        ),
        .executableTarget(
            name: "ne-train",
            dependencies: ["Bridge", "Reference", "Engine", "HybridEngine"],
            linkerSettings: [
                .linkedFramework("Foundation"),
                .linkedFramework("Accelerate"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalPerformanceShaders"),
            ]
        ),
        .testTarget(
            name: "BridgeTests",
            dependencies: ["Bridge"]
        ),
        .testTarget(
            name: "ReferenceTests",
            dependencies: ["Reference"]
        ),
        .testTarget(
            name: "EngineTests",
            dependencies: ["Engine", "Reference", "Bridge"]
        ),
        .testTarget(
            name: "HybridEngineTests",
            dependencies: ["HybridEngine", "Engine", "Reference", "Bridge"]
        ),
    ]
)
