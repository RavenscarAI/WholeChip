// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import SwiftUI

enum WholeChipTheme {
    // Deep obsidian console palette inspired by Ravenscar / Attacca workstation aesthetic
    static let rail = Color(hex: 0x0B0E12)
    static let canvas = Color(hex: 0x101317)
    static let surface = Color(hex: 0x171C22)
    static let raised = Color(hex: 0x202730)
    static let line = Color(hex: 0x2E3845)
    static let ink = Color(hex: 0xE7E9ED)
    static let muted = Color(hex: 0x9AA5B4)
    static let gold = Color(hex: 0xD4B477)
    static let goldBright = Color(hex: 0xE5C88F)
    static let mint = Color(hex: 0x62C9A8)
    static let steel = Color(hex: 0x7BA7D9)
    static let coral = Color(hex: 0xE88B7B)
    static let violet = Color(hex: 0xA892E6)
}

extension Color {
    init(hex: UInt32) {
        self.init(
            .sRGB,
            red: Double((hex >> 16) & 255) / 255.0,
            green: Double((hex >> 8) & 255) / 255.0,
            blue: Double(hex & 255) / 255.0,
            opacity: 1.0
        )
    }
}

/// Bespoke WholeChip silicon mark representing GPU + FP8 NAX + ANE unified on one die.
struct WholeChipMark: View {
    var size: CGFloat = 32

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: size * 0.26)
                .fill(WholeChipTheme.surface)
                .overlay(
                    RoundedRectangle(cornerRadius: size * 0.26)
                        .stroke(WholeChipTheme.gold.opacity(0.65), lineWidth: 1.2)
                )
            // Three unified compute tiles inside one die
            VStack(spacing: size * 0.08) {
                HStack(spacing: size * 0.08) {
                    RoundedRectangle(cornerRadius: 2.5)
                        .fill(WholeChipTheme.gold)
                        .frame(width: size * 0.24, height: size * 0.24)
                    RoundedRectangle(cornerRadius: 2.5)
                        .fill(WholeChipTheme.mint)
                        .frame(width: size * 0.24, height: size * 0.24)
                }
                RoundedRectangle(cornerRadius: 2.5)
                    .fill(WholeChipTheme.steel.opacity(0.9))
                    .frame(width: size * 0.56, height: size * 0.16)
            }
        }
        .frame(width: size, height: size)
        .accessibilityHidden(true)
    }
}

struct SectionLabel: View {
    let text: String
    init(_ text: String) { self.text = text }

    var body: some View {
        Text(text.uppercased())
            .font(.system(size: 10, weight: .semibold))
            .tracking(1.4)
            .foregroundStyle(WholeChipTheme.muted)
    }
}

struct ObsidianCard<Content: View>: View {
    let title: String?
    @ViewBuilder let content: () -> Content

    init(_ title: String? = nil, @ViewBuilder content: @escaping () -> Content) {
        self.title = title
        self.content = content
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            if let title {
                SectionLabel(title)
            }
            content()
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(WholeChipTheme.surface, in: RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(WholeChipTheme.line, lineWidth: 1)
        )
    }
}

struct TelemetryCard: View {
    let title: String
    let value: String
    let subtitle: String
    var accent: Color = WholeChipTheme.gold

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Circle()
                    .fill(accent)
                    .frame(width: 6, height: 6)
                Text(title.uppercased())
                    .font(.system(size: 10, weight: .semibold))
                    .tracking(1.1)
                    .foregroundStyle(WholeChipTheme.muted)
            }
            Text(value)
                .font(.system(size: 20, weight: .bold, design: .monospaced))
                .foregroundStyle(WholeChipTheme.ink)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            Text(subtitle)
                .font(.caption)
                .foregroundStyle(WholeChipTheme.muted)
                .lineLimit(1)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(WholeChipTheme.surface, in: RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(WholeChipTheme.line, lineWidth: 1)
        )
    }
}

struct GoldButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12, weight: .semibold))
            .foregroundStyle(WholeChipTheme.rail)
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(
                configuration.isPressed ? WholeChipTheme.gold.opacity(0.85) : WholeChipTheme.gold,
                in: RoundedRectangle(cornerRadius: 8)
            )
            .opacity(isEnabled ? 1.0 : 0.45)
    }
}

struct SlateButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12, weight: .medium))
            .foregroundStyle(WholeChipTheme.ink)
            .padding(.horizontal, 13)
            .padding(.vertical, 8)
            .background(
                configuration.isPressed ? WholeChipTheme.surface : WholeChipTheme.raised,
                in: RoundedRectangle(cornerRadius: 8)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 8)
                    .stroke(WholeChipTheme.line, lineWidth: 1)
            )
            .opacity(isEnabled ? 1.0 : 0.45)
    }
}

struct CoralButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 12, weight: .semibold))
            .foregroundStyle(WholeChipTheme.rail)
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(
                configuration.isPressed ? WholeChipTheme.coral.opacity(0.85) : WholeChipTheme.coral,
                in: RoundedRectangle(cornerRadius: 8)
            )
            .opacity(isEnabled ? 1.0 : 0.45)
    }
}

struct SidebarNavRow: View {
    let title: String
    let icon: String
    let isSelected: Bool
    var badgeDot: Color? = nil
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                RoundedRectangle(cornerRadius: 2)
                    .fill(isSelected ? WholeChipTheme.gold : .clear)
                    .frame(width: 3, height: 18)
                Image(systemName: icon)
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(isSelected ? WholeChipTheme.gold : WholeChipTheme.muted)
                    .frame(width: 18)
                Text(title)
                    .font(.system(size: 13, weight: isSelected ? .semibold : .medium))
                    .foregroundStyle(isSelected ? WholeChipTheme.ink : WholeChipTheme.muted)
                Spacer()
                if let dot = badgeDot {
                    Circle()
                        .fill(dot)
                        .frame(width: 7, height: 7)
                }
            }
            .padding(.vertical, 9)
            .padding(.horizontal, 8)
            .background(
                isSelected
                    ? WholeChipTheme.surface
                    : (hovering ? WholeChipTheme.surface.opacity(0.55) : .clear),
                in: RoundedRectangle(cornerRadius: 8)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 8)
                    .stroke(isSelected ? WholeChipTheme.line : .clear, lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
    }
}
