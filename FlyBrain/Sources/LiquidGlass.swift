//
//  LiquidGlass.swift
//  Native iOS 26 Liquid Glass helpers with safe fallback for Xcode 15/16 & older iOS.
//

import SwiftUI

extension View {
    /// Applies Apple's native Liquid Glass capsule on iOS 26+ (when built with Xcode 26+),
    /// falling back cleanly to `.ultraThinMaterial` on older SDKs / iOS versions.
    @ViewBuilder
    func liquidGlassCapsule(interactive: Bool = false) -> some View {
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            self.glassEffect(interactive ? .regular.interactive() : .regular, in: Capsule())
        } else {
            self.background(.ultraThinMaterial, in: Capsule())
        }
        #else
        self.background(.ultraThinMaterial, in: Capsule())
        #endif
    }

    /// Applies Apple's native Liquid Glass rounded card on iOS 26+ (when built with Xcode 26+),
    /// falling back cleanly to `.ultraThinMaterial` on older SDKs / iOS versions.
    @ViewBuilder
    func liquidGlassRounded(_ radius: CGFloat = 16, interactive: Bool = false) -> some View {
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            self.glassEffect(
                interactive ? .regular.interactive() : .regular,
                in: RoundedRectangle(cornerRadius: radius, style: .continuous))
        } else {
            self.background(.ultraThinMaterial,
                            in: RoundedRectangle(cornerRadius: radius, style: .continuous))
        }
        #else
        self.background(.ultraThinMaterial,
                        in: RoundedRectangle(cornerRadius: radius, style: .continuous))
        #endif
    }

    /// Applies Apple's native Liquid Glass circular button backing on iOS 26+.
    @ViewBuilder
    func liquidGlassCircle(interactive: Bool = true) -> some View {
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            self.glassEffect(interactive ? .regular.interactive() : .regular, in: Circle())
        } else {
            self.background(.ultraThinMaterial, in: Circle())
        }
        #else
        self.background(.ultraThinMaterial, in: Circle())
        #endif
    }
}
