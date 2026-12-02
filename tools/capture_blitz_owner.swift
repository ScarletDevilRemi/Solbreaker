// Capture one window of the named private Blitz client. Usage: binary <private .app> <new.png>
import AppKit
import CoreImage
import CoreMedia
import Foundation
import ScreenCaptureKit

func invalid(_ reason: String) -> NSError {
    NSError(domain: "SolbreakerGameView", code: 1, userInfo: [NSLocalizedDescriptionKey: reason])
}

@main struct BlitzViewCapture {
    static func main() async throws {
        guard CommandLine.arguments.count == 3 else { throw invalid("Expected private app path and new PNG path") }
        let app = URL(fileURLWithPath: CommandLine.arguments[1]).standardizedFileURL
        let dest = URL(fileURLWithPath: CommandLine.arguments[2])
        guard let bundle = Bundle(url: app)?.bundleIdentifier,
              bundle.hasPrefix("org.solbreaker.localgame."), !FileManager.default.fileExists(atPath: dest.path)
        else { throw invalid("Expected isolated local game bundle and unused output") }
        let contents = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
        let windows = contents.windows.filter { window in
            guard let owner = window.owningApplication, owner.bundleIdentifier == bundle,
                  NSRunningApplication(processIdentifier: owner.processID)?.bundleURL?.standardizedFileURL == app
            else { return false }
            return window.windowLayer == 0 && window.frame.width >= 500 && window.frame.height >= 350
        }
        guard windows.count == 1, let window = windows.first else { throw invalid("Expected one visible private game window") }
        let filter = SCContentFilter(desktopIndependentWindow: window)
        let config = SCStreamConfiguration()
        config.width = Int(window.frame.width)
        config.height = Int(window.frame.height)
        config.showsCursor = false
        config.ignoreShadowsSingleWindow = true
        let sample = try await SCScreenshotManager.captureSampleBuffer(contentFilter: filter, configuration: config)
        let received = CMTimeGetSeconds(CMClockGetTime(CMClockGetHostTimeClock()))
        let presentation = CMTimeGetSeconds(sample.presentationTimeStamp)
        guard let buffer = sample.imageBuffer, presentation.isFinite,
              presentation > 0, received >= presentation, received - presentation < 2.0
        else { throw invalid("Missing or stale client frame") }
        let ci = CIImage(cvPixelBuffer: buffer)
        guard let image = CIContext().createCGImage(ci, from: ci.extent),
              let data = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])
        else { throw invalid("Could not encode the captured client frame") }
        try data.write(to: dest, options: .withoutOverwriting)
        let receipt: [String: Any] = ["window_id": window.windowID, "bundle_id": bundle,
                                      "pid": window.owningApplication!.processID,
                                      "presentation_mono": presentation, "received_mono": received,
                                      "width": image.width, "height": image.height]
        print(String(decoding: try JSONSerialization.data(withJSONObject: receipt), as: UTF8.self))
    }
}
