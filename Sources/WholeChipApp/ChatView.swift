// Copyright (c) 2026 Barnaby Carter-Scofield & Jo Fletcher (Ravenscar AI).
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RavenscarAI-Commercial

import AppKit
import SwiftUI

struct ChatMessageItem: Identifiable, Equatable {
    let id = UUID()
    let role: String // "user" or "assistant"
    var content: String
    var thinking: String = ""
    var statsLine: String?
    var isStreaming: Bool = false
}

struct ChatView: View {
    @ObservedObject var state: AppState
    @State private var draftInput: String = ""

    var body: some View {
        VStack(spacing: 0) {
            // Header Console Bar
            HStack(spacing: 14) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Muse Glimmer 1.5 (30B)")
                        .font(.system(size: 18, weight: .bold))
                        .foregroundStyle(WholeChipTheme.ink)
                    Text("Python MLX + mlx-lm · NetProjects 2-bit TCQ + DFlash-2 · 64 MB Metal Cache Cap")
                        .font(.caption)
                        .foregroundStyle(WholeChipTheme.muted)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                .layoutPriority(-1)
                Spacer(minLength: 8)
                Toggle("DFlash-2", isOn: $state.chatUseDFlash)
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .foregroundStyle(WholeChipTheme.ink)
                    .fixedSize()
                    .help("DFlash-2 Speculative (~8.9 GB RAM, 2-5x faster) vs Solo (~7.6 GB RAM, lowest memory)")
                HStack(spacing: 6) {
                    SectionLabel("Think")
                        .fixedSize()
                    Picker("Think", selection: $state.chatReasoningEffort) {
                        Text("Instant").tag("none")
                        Text("Low").tag("low")
                        Text("Med").tag("medium")
                        Text("High").tag("high")
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(width: 212)
                }
                .fixedSize()
                if state.chatServerRunning {
                    Button("Stop Server") { state.stopMuseChatServer() }
                        .buttonStyle(CoralButtonStyle())
                        .fixedSize()
                } else {
                    Button("Start Muse 30B") { state.startMuseChatServer() }
                        .buttonStyle(GoldButtonStyle())
                        .fixedSize()
                }
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 16)
            .background(WholeChipTheme.surface)

            // Live Telemetry Bar
            HStack(spacing: 10) {
                Circle()
                    .fill(state.chatServerRunning ? WholeChipTheme.mint : WholeChipTheme.gold)
                    .frame(width: 8, height: 8)
                Text(state.chatStatus)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(WholeChipTheme.muted)
                    .lineLimit(1)
                if state.chatServerRunning && state.chatUseDFlash && !state.chatServerHasDrafter {
                    Text("· Drafter not loaded (Stop & Start to enable DFlash-2)")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(WholeChipTheme.gold)
                }
                Spacer()
                if !state.chatMessages.isEmpty {
                    Button("Clear Chat") {
                        state.stopMuseChatGeneration()
                        state.chatMessages.removeAll()
                    }
                    .buttonStyle(.borderless)
                    .font(.caption)
                    .foregroundStyle(WholeChipTheme.muted)
                }
            }
            .padding(.horizontal, 22)
            .padding(.vertical, 8)
            .background(WholeChipTheme.rail.opacity(0.65))

            Rectangle().fill(WholeChipTheme.line).frame(height: 1)

            // Transcript
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 16) {
                        if state.chatMessages.isEmpty {
                            ObsidianCard("Local 30B Chat (MLX + DFlash-2)") {
                                Text("Run Meta's Muse Glimmer 1.5 (30B) locally via NetProjects' 2-bit LayerFit™ TCQ build on 16 GB Apple Silicon.")
                                    .font(.system(size: 15, weight: .semibold))
                                    .foregroundStyle(WholeChipTheme.ink)
                                Text("Click \"Start Muse 30B\" above (~5–15s load). Powered by Python MLX + mlx-lm with WholeChip's macOS 27.2 NAX fix, 64 MB cache cap, and adaptive DFlash-2 runner. WholeChip is not affiliated with Apple Inc., Meta, or NetProjects.")
                                    .font(.callout)
                                    .foregroundStyle(WholeChipTheme.muted)
                                HStack(spacing: 8) {
                                    quickPromptButton("Write a fast Swift LRU cache")
                                    quickPromptButton("Explain how Apple Silicon unified memory works")
                                    quickPromptButton("Solve: 3x + 7 = 28, show steps")
                                }
                                .padding(.top, 4)
                            }
                        }

                        ForEach(state.chatMessages) { msg in
                            HStack(alignment: .top) {
                                if msg.role == "user" { Spacer(minLength: 90) }
                                VStack(alignment: msg.role == "user" ? .trailing : .leading, spacing: 5) {
                                    SectionLabel(msg.role == "user" ? "You" : "Muse Glimmer 1.5 (30B)")

                                    VStack(alignment: .leading, spacing: 10) {
                                        if !msg.thinking.isEmpty {
                                            DisclosureGroup {
                                                Text(msg.thinking)
                                                    .font(.system(size: 12, design: .monospaced))
                                                    .foregroundStyle(WholeChipTheme.muted)
                                                    .textSelection(.enabled)
                                                    .frame(maxWidth: .infinity, alignment: .leading)
                                                    .padding(.top, 6)
                                            } label: {
                                                Text(msg.isStreaming && msg.content.isEmpty ? "Thinking..." : "Reasoning trace")
                                                    .font(.caption.bold())
                                                    .foregroundStyle(WholeChipTheme.gold)
                                            }
                                        }

                                        if msg.content.isEmpty && msg.isStreaming {
                                            HStack(spacing: 8) {
                                                ProgressView().controlSize(.small)
                                                Text(msg.thinking.isEmpty ? "Prefilling prompt..." : "Reasoning...")
                                                    .font(.callout)
                                                    .foregroundStyle(WholeChipTheme.muted)
                                            }
                                        } else {
                                            renderedMessageText(msg.content)
                                        }
                                    }
                                    .padding(14)
                                    .background(
                                        msg.role == "user" ? WholeChipTheme.raised : WholeChipTheme.surface,
                                        in: RoundedRectangle(cornerRadius: 12)
                                    )
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 12)
                                            .stroke(
                                                msg.role == "user" ? WholeChipTheme.gold.opacity(0.45) : WholeChipTheme.line,
                                                lineWidth: 1
                                            )
                                    )

                                    if let stats = msg.statsLine {
                                        Text(stats)
                                            .font(.system(size: 11, design: .monospaced))
                                            .foregroundStyle(msg.isStreaming ? WholeChipTheme.gold : WholeChipTheme.mint)
                                    }
                                }
                                if msg.role != "user" { Spacer(minLength: 60) }
                            }
                            .id(msg.id)
                        }
                    }
                    .padding(22)
                }
                .onChange(of: state.chatMessages.count) { _, _ in
                    if let last = state.chatMessages.last {
                        withAnimation(.easeOut(duration: 0.15)) { proxy.scrollTo(last.id, anchor: .bottom) }
                    }
                }
                .onChange(of: state.chatMessages.last?.content) { _, _ in
                    if let last = state.chatMessages.last {
                        proxy.scrollTo(last.id, anchor: .bottom)
                    }
                }
            }

            Rectangle().fill(WholeChipTheme.line).frame(height: 1)

            // Recessed Input Composer
            HStack(spacing: 10) {
                TextField("Ask Muse Glimmer 1.5 (30B) anything...", text: $draftInput, axis: .vertical)
                    .textFieldStyle(.plain)
                    .font(.system(size: 13))
                    .foregroundStyle(WholeChipTheme.ink)
                    .lineLimit(1...5)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 10)
                    .background(WholeChipTheme.rail, in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(WholeChipTheme.line, lineWidth: 1))
                    .onSubmit { sendCurrent() }

                if state.chatIsGenerating {
                    Button("Stop") { state.stopMuseChatGeneration() }
                        .buttonStyle(CoralButtonStyle())
                } else {
                    Button("Send") { sendCurrent() }
                        .buttonStyle(GoldButtonStyle())
                        .disabled(draftInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
            .padding(16)
            .background(WholeChipTheme.surface)
        }
    }

    private struct MessageBlock: Identifiable {
        let id: Int
        let isCode: Bool
        let language: String
        let text: String
    }

    private func splitMarkdownBlocks(_ input: String) -> [MessageBlock] {
        var blocks: [MessageBlock] = []
        let lines = input.components(separatedBy: "\n")
        var inCode = false
        var codeLang = ""
        var currentLines: [String] = []
        var nextID = 0

        func flush(isCode: Bool, lang: String) {
            let joined = currentLines.joined(separator: "\n")
            if !joined.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || isCode {
                blocks.append(MessageBlock(id: nextID, isCode: isCode, language: lang, text: joined))
                nextID += 1
            }
            currentLines.removeAll()
        }

        for line in lines {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") {
                if !inCode {
                    flush(isCode: false, lang: "")
                    inCode = true
                    codeLang = String(trimmed.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                } else {
                    flush(isCode: true, lang: codeLang)
                    inCode = false
                    codeLang = ""
                }
            } else {
                currentLines.append(line)
            }
        }
        if !currentLines.isEmpty {
            flush(isCode: inCode, lang: codeLang)
        }
        return blocks
    }

    private func cleanLatexMath(_ raw: String) -> String {
        var s = raw
        // Convert simple \frac{a}{b} -> a / b (handles multiple occurrences cleanly)
        if let fracRegex = try? NSRegularExpression(pattern: #"\\frac\{([^{}]+)\}\{([^{}]+)\}"#) {
            for _ in 0..<4 {
                let ns = s as NSString
                let range = NSRange(location: 0, length: ns.length)
                let replaced = fracRegex.stringByReplacingMatches(in: s, range: range, withTemplate: "$1 / $2")
                if replaced == s { break }
                s = replaced
            }
        }
        if let sqrtRegex = try? NSRegularExpression(pattern: #"\\sqrt\{([^{}]+)\}"#) {
            let range = NSRange(location: 0, length: (s as NSString).length)
            s = sqrtRegex.stringByReplacingMatches(in: s, range: range, withTemplate: "√($1)")
        }
        if let textRegex = try? NSRegularExpression(pattern: #"\\text\{([^{}]+)\}"#) {
            let range = NSRange(location: 0, length: (s as NSString).length)
            s = textRegex.stringByReplacingMatches(in: s, range: range, withTemplate: "$1")
        }
        let replacements: [(String, String)] = [
            ("\\times", "×"), ("\\cdot", "·"), ("\\div", "÷"), ("\\pm", "±"),
            ("\\approx", "≈"), ("\\neq", "≠"), ("\\leq", "≤"), ("\\le", "≤"),
            ("\\geq", "≥"), ("\\ge", "≥"), ("\\rightarrow", "→"), ("\\to", "→"),
            ("\\Rightarrow", "⇒"), ("\\infty", "∞"), ("\\pi", "π"), ("\\theta", "θ"),
            ("\\alpha", "α"), ("\\beta", "β"), ("\\lambda", "λ"), ("\\sigma", "σ"),
            ("\\left", ""), ("\\right", ""), ("\\,", " "), ("\\;", " "),
            ("\\(", ""), ("\\)", ""), ("\\[", ""), ("\\]", ""),
        ]
        for (k, v) in replacements {
            s = s.replacingOccurrences(of: k, with: v)
        }
        // Strip inline $...$ delimiters without touching currency like $599
        if let inlineMath = try? NSRegularExpression(pattern: #"\$([^$\n]+?)\$"#) {
            let range = NSRange(location: 0, length: (s as NSString).length)
            s = inlineMath.stringByReplacingMatches(in: s, range: range, withTemplate: "$1")
        }
        return s
    }

    @ViewBuilder
    private func renderedMessageText(_ text: String) -> some View {
        let blocks = splitMarkdownBlocks(text)
        VStack(alignment: .leading, spacing: 8) {
            ForEach(blocks) { block in
                if block.isCode {
                    VStack(alignment: .leading, spacing: 0) {
                        HStack {
                            Text(block.language.isEmpty ? "code" : block.language)
                                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                .foregroundStyle(WholeChipTheme.gold)
                            Spacer()
                            Button {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(block.text, forType: .string)
                            } label: {
                                Label("Copy", systemImage: "doc.on.doc")
                                    .font(.caption2)
                                    .foregroundStyle(WholeChipTheme.muted)
                            }
                            .buttonStyle(.borderless)
                        }
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(WholeChipTheme.raised)

                        ScrollView(.horizontal, showsIndicators: true) {
                            Text(block.text)
                                .font(.system(size: 12.5, design: .monospaced))
                                .foregroundStyle(WholeChipTheme.ink)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(12)
                        }
                    }
                    .background(WholeChipTheme.rail, in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(WholeChipTheme.line, lineWidth: 1))
                } else {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(Array(block.text.components(separatedBy: "\n").enumerated()), id: \.offset) { _, rawLine in
                            let trimmed = rawLine.trimmingCharacters(in: .whitespaces)
                            if (trimmed.hasPrefix("$$") && trimmed.hasSuffix("$$") && trimmed.count > 4)
                                || (trimmed.hasPrefix("\\[") && trimmed.hasSuffix("\\]") && trimmed.count > 4)
                            {
                                let inner = String(trimmed.dropFirst(2).dropLast(2)).trimmingCharacters(in: .whitespaces)
                                Text(cleanLatexMath(inner))
                                    .font(.system(size: 13.5, weight: .medium, design: .monospaced))
                                    .foregroundStyle(WholeChipTheme.goldBright)
                                    .textSelection(.enabled)
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 6)
                                    .background(WholeChipTheme.rail, in: RoundedRectangle(cornerRadius: 7))
                                    .overlay(RoundedRectangle(cornerRadius: 7).stroke(WholeChipTheme.line.opacity(0.75), lineWidth: 1))
                                    .padding(.vertical, 2)
                            } else if trimmed.hasPrefix("### ") {
                                Text(cleanLatexMath(String(trimmed.dropFirst(4))))
                                    .font(.system(size: 14, weight: .bold))
                                    .foregroundStyle(WholeChipTheme.gold)
                                    .padding(.top, 4)
                            } else if trimmed.hasPrefix("## ") {
                                Text(cleanLatexMath(String(trimmed.dropFirst(3))))
                                    .font(.system(size: 15, weight: .bold))
                                    .foregroundStyle(WholeChipTheme.ink)
                                    .padding(.top, 6)
                            } else if trimmed.hasPrefix("# ") {
                                Text(cleanLatexMath(String(trimmed.dropFirst(2))))
                                    .font(.system(size: 16, weight: .bold))
                                    .foregroundStyle(WholeChipTheme.ink)
                                    .padding(.top, 6)
                            } else {
                                let cleaned = cleanLatexMath(rawLine)
                                if let attr = try? AttributedString(
                                    markdown: cleaned,
                                    options: AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
                                ) {
                                    Text(attr)
                                        .textSelection(.enabled)
                                        .font(.system(size: 13.5))
                                        .foregroundStyle(WholeChipTheme.ink)
                                } else {
                                    Text(cleaned)
                                        .textSelection(.enabled)
                                        .font(.system(size: 13.5))
                                        .foregroundStyle(WholeChipTheme.ink)
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func quickPromptButton(_ text: String) -> some View {
        Button(text) {
            draftInput = text
            if state.chatServerRunning && !state.chatIsGenerating {
                sendCurrent()
            }
        }
        .buttonStyle(SlateButtonStyle())
    }

    private func sendCurrent() {
        let trimmed = draftInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !state.chatIsGenerating else { return }
        draftInput = ""
        state.sendMuseChatMessage(trimmed)
    }
}
