import SwiftUI

@main
struct MetalForgeApp: App {
    @State private var model = DashboardModel()

    var body: some Scene {
        WindowGroup {
            DashboardView(model: model)
                .preferredColorScheme(.dark)
        }
        #if os(macOS)
        .defaultSize(width: 760, height: 900)
        #endif
    }
}
