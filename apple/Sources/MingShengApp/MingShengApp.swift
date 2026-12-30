import SwiftUI
import MingShengUI

@main
struct MingShengApp: App {
    var body: some Scene {
        WindowGroup {
            CaptionCanvasView()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                #if os(macOS)
                .frame(minWidth: 960, minHeight: 620)
                #endif
        }
        #if os(macOS)
        .windowStyle(.hiddenTitleBar)
        #endif
    }
}
