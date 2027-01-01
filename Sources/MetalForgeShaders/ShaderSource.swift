import Foundation

/// The library's Metal sources. Each file compiles on its own.
public enum ShaderSource: String, CaseIterable, Sendable {
    case quantGEMV = "quant_gemv"
    case transformerOps = "transformer_ops"
    case flashAttention = "flash_attention"

    /// The kernel functions the file must export.
    public var kernelNames: [String] {
        switch self {
        case .quantGEMV:
            return ["q4_0_gemv_f16", "q8_0_gemv_f16", "fp16_gemv_f16", "fp16_gemm_simdgroup"]
        case .transformerOps:
            return [
                "rmsnorm_f32", "rmsnorm_residual_add", "rope_neox_f32", "swiglu_fused_f32",
                "kv_cache_quant_int8", "kv_cache_dequant_int8",
            ]
        case .flashAttention:
            return ["flash_attn_tiled_f32"]
        }
    }

    public func load() throws -> String {
        guard let url = Bundle.module.url(
            forResource: rawValue, withExtension: "metal", subdirectory: "Shaders")
        else {
            throw CocoaError(.fileNoSuchFile, userInfo: [NSFilePathErrorKey: "\(rawValue).metal"])
        }
        return try String(contentsOf: url, encoding: .utf8)
    }
}
