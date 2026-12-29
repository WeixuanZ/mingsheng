// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "MingSheng",
    defaultLocalization: "zh-Hans",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
        .tvOS(.v17)
    ],
    products: [
        .library(name: "MingShengCore", targets: ["MingShengCore"]),
        .library(name: "MingShengML", targets: ["MingShengML"]),
        .library(name: "MingShengCompanion", targets: ["MingShengCompanion"]),
        .library(name: "MingShengUI", targets: ["MingShengUI"])
    ],
    dependencies: [
        .package(url: "https://github.com/FluidInference/FluidAudio.git", exact: "0.18.8"),
        .package(url: "https://github.com/Neywa-Labs/mlx-audio-swift.git", exact: "0.2.2"),
        .package(url: "https://github.com/ml-explore/mlx-swift.git", from: "0.33.0"),
    ],
    targets: [
        .target(
            name: "MingShengCore",
            path: "Sources/MingShengCore"
        ),
        .target(
            name: "MingShengML",
            dependencies: [
                "MingShengCore",
                .product(name: "FluidAudio", package: "FluidAudio", condition: .when(platforms: [.iOS, .macOS])),
                .product(name: "MLXAudioSTT", package: "mlx-audio-swift", condition: .when(platforms: [.iOS, .macOS])),
                .product(name: "MLX", package: "mlx-swift", condition: .when(platforms: [.iOS, .macOS])),
            ],
            path: "Sources/MingShengML"
        ),
        .target(
            name: "MingShengCompanion",
            dependencies: ["MingShengCore"],
            path: "Sources/MingShengCompanion",
            linkerSettings: [
                .linkedFramework("GroupActivities", .when(platforms: [.iOS, .macOS, .tvOS]))
            ]
        ),
        .target(
            name: "MingShengUI",
            dependencies: ["MingShengCore", "MingShengML", "MingShengCompanion"],
            path: "Sources/MingShengUI"
        ),
        .testTarget(
            name: "MingShengCoreTests",
            dependencies: ["MingShengCore"],
            path: "Tests/MingShengCoreTests"
        )
    ]
)
