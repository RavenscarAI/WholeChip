// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import AppKit
import SwiftUI

@main
struct WholeChipApp: App {
    @StateObject private var state = AppState()

    var body: some Scene {
        WindowGroup("WholeChip — by Ravenscar AI") {
            HStack(spacing: 0) {
                // Custom Obsidian Navigation Rail
                VStack(alignment: .leading, spacing: 0) {
                    // Brand Header
                    HStack(spacing: 11) {
                        WholeChipMark(size: 34)
                        VStack(alignment: .leading, spacing: 1) {
                            Text("WholeChip")
                                .font(.system(size: 15, weight: .bold))
                                .foregroundStyle(WholeChipTheme.ink)
                            Text("BY RAVENSCAR AI")
                                .font(.system(size: 9, weight: .semibold))
                                .tracking(1.3)
                                .foregroundStyle(WholeChipTheme.gold)
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.top, 18)
                    .padding(.bottom, 18)

                    Divider().overlay(WholeChipTheme.line)

                    // Navigation Items
                    VStack(spacing: 4) {
                        SectionLabel("Workspaces")
                            .padding(.horizontal, 12)
                            .padding(.top, 14)
                            .padding(.bottom, 4)

                        ForEach(AppTab.allCases) { tab in
                            SidebarNavRow(
                                title: tab.rawValue,
                                icon: tab.icon,
                                isSelected: state.selectedTab == tab,
                                badgeDot: tab == .chat && state.chatServerRunning
                                    ? WholeChipTheme.mint
                                    : (tab == .train && state.isRunning ? WholeChipTheme.gold : nil)
                            ) {
                                state.selectedTab = tab
                            }
                        }
                    }
                    .padding(.horizontal, 8)

                    Spacer()

                    // Bottom Silicon Status Footer
                    VStack(alignment: .leading, spacing: 6) {
                        Divider().overlay(WholeChipTheme.line)
                        HStack(spacing: 7) {
                            Circle()
                                .fill(state.supportsFP8 ? WholeChipTheme.gold : WholeChipTheme.steel)
                                .frame(width: 7, height: 7)
                            Text(state.supportsFP8 ? "Metal 4.1 FP8 NAX" : "Apple Silicon Metal")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(WholeChipTheme.ink)
                        }
                        Text(state.chatServerRunning ? "30B Engine Active · :8089" : "Whole-Chip Ready · v0.2.0")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(WholeChipTheme.muted)
                    }
                    .padding(14)
                }
                .frame(width: 224)
                .background(WholeChipTheme.rail)

                Rectangle()
                    .fill(WholeChipTheme.line)
                    .frame(width: 1)

                // Detail Workspace Canvas
                Group {
                    switch state.selectedTab {
                    case .chat:
                        ChatView(state: state)
                    case .train:
                        TrainView(state: state)
                    case .serve:
                        ServeView(state: state)
                    case .probe:
                        ProbeView(state: state)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(WholeChipTheme.canvas)
            }
            .frame(minWidth: 980, minHeight: 680)
            .preferredColorScheme(.dark)
            .tint(WholeChipTheme.gold)
            .onAppear {
                NSApplication.shared.setActivationPolicy(.regular)
                if let iconURL = Bundle.main.url(forResource: "AppIcon", withExtension: "icns"),
                   let iconImg = NSImage(contentsOf: iconURL)
                {
                    NSApplication.shared.applicationIconImage = iconImg
                }
                NSApplication.shared.activate(ignoringOtherApps: true)
            }
            .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
                state.stopMuseChatServer()
            }
        }
        .windowStyle(.titleBar)
    }
}
