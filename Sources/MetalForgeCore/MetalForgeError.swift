import Foundation

public enum MetalForgeError: Error, Equatable, LocalizedError {
    case shape(String)
    case noDevice
    case unsupportedDevice(String)
    case metal(String)

    public var errorDescription: String? {
        switch self {
        case .shape(let reason): return "Invalid shape: \(reason)"
        case .noDevice:
            return "No Metal device: MTLCreateSystemDefaultDevice() returned nil. "
                + "CPU reference checks still run; GPU parity and benchmarks need a real Apple GPU."
        case .unsupportedDevice(let reason): return "Unsupported Metal device: \(reason)"
        case .metal(let reason): return "Metal error: \(reason)"
        }
    }
}

func requireShape(_ condition: Bool, _ reason: @autoclosure () -> String) throws {
    if !condition { throw MetalForgeError.shape(reason()) }
}
