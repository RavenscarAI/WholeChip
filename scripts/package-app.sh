#!/bin/zsh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

swift build -c release --disable-sandbox --product WholeChip
swift build -c release --disable-sandbox --product ne-probe
swift build -c release --disable-sandbox --product ne-serve
BIN_DIR="$(swift build -c release --disable-sandbox --show-bin-path)"
BIN="$BIN_DIR/WholeChip"

if [[ ! -x "$BIN" ]] || ! file "$BIN" | grep -q "executable"; then
  echo "Error: expected executable at $BIN" >&2
  file "$BIN" >&2 || true
  exit 1
fi

APP_DIR="$ROOT/dist/WholeChip.app"
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"

cp "$BIN" "$APP_DIR/Contents/MacOS/WholeChip"
chmod +x "$APP_DIR/Contents/MacOS/WholeChip"
for helper in ne-probe ne-serve; do
  if [[ -x "$BIN_DIR/$helper" ]]; then
    cp "$BIN_DIR/$helper" "$APP_DIR/Contents/MacOS/$helper"
    chmod +x "$APP_DIR/Contents/MacOS/$helper"
  fi
done

# Bundle helper scripts inside the app so moving WholeChip.app (e.g. to /Applications) still works.
mkdir -p "$APP_DIR/Contents/Resources/scripts"
cp "$ROOT/scripts/muse_glimmer_chat.py" "$ROOT/scripts/trellis_kernels.py" \
   "$ROOT/scripts/muse-server.sh" "$ROOT/scripts/muse-chat.sh" \
   "$ROOT/scripts/bench_trellis_metal3.py" "$ROOT/scripts/requirements.txt" \
   "$APP_DIR/Contents/Resources/scripts/"
chmod +x "$APP_DIR/Contents/Resources/scripts/muse-server.sh" \
         "$APP_DIR/Contents/Resources/scripts/muse-chat.sh"

# Generate bespoke WholeChip obsidian-and-gold macOS AppIcon.icns directly (no iconutil quirks)
swift - "$APP_DIR/Contents/Resources/AppIcon.icns" <<'SWIFT'
import AppKit
import CoreGraphics
import Foundation

let outPath = CommandLine.arguments[1]

func col(_ hex: UInt32, _ a: CGFloat = 1) -> NSColor {
    NSColor(srgbRed: CGFloat((hex >> 16) & 255) / 255, green: CGFloat((hex >> 8) & 255) / 255, blue: CGFloat(hex & 255) / 255, alpha: a)
}

func renderPNG(px: Int) -> Data {
    let s = CGFloat(px)
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    let ctx = NSGraphicsContext(bitmapImageRep: rep)!
    ctx.shouldAntialias = true
    NSGraphicsContext.current = ctx
    let cg = ctx.cgContext
    cg.translateBy(x: 0, y: s)
    cg.scaleBy(x: 1, y: -1)

    let pad = s * 0.08
    let bgRect = CGRect(x: pad, y: pad, width: s - pad * 2, height: s - pad * 2)
    let bg = NSBezierPath(roundedRect: bgRect, xRadius: s * 0.21, yRadius: s * 0.21)
    col(0x0B0E12).setFill(); bg.fill()
    col(0xD4B477, 0.78).setStroke(); bg.lineWidth = max(1, s * 0.022); bg.stroke()

    let diePad = s * 0.20
    let dieRect = CGRect(x: diePad, y: diePad, width: s - diePad * 2, height: s - diePad * 2)
    let die = NSBezierPath(roundedRect: dieRect, xRadius: s * 0.10, yRadius: s * 0.10)
    col(0x171C22).setFill(); die.fill()
    col(0x2E3845).setStroke(); die.lineWidth = max(1, s * 0.012); die.stroke()

    let g = s * 0.045
    let ix = s * 0.27
    let iw = s - ix * 2
    let halfW = (iw - g) / 2.0
    let topH = iw * 0.54
    let botH = iw - topH - g
    let cr = max(1.5, s * 0.045)

    col(0xD4B477).setFill()
    NSBezierPath(roundedRect: CGRect(x: ix, y: ix, width: halfW, height: topH), xRadius: cr, yRadius: cr).fill()
    col(0x62C9A8).setFill()
    NSBezierPath(roundedRect: CGRect(x: ix + halfW + g, y: ix, width: halfW, height: topH), xRadius: cr, yRadius: cr).fill()
    col(0x7BA7D9).setFill()
    NSBezierPath(roundedRect: CGRect(x: ix, y: ix + topH + g, width: iw, height: botH), xRadius: cr, yRadius: cr).fill()

    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

let chunks: [(String, Int)] = [
    ("icp4", 16), ("icp5", 32), ("ic11", 32), ("ic12", 64), ("ic07", 128),
    ("ic13", 256), ("ic08", 256), ("ic14", 512), ("ic09", 512), ("ic10", 1024),
]
var body = Data()
for (fourcc, px) in chunks {
    let png = renderPNG(px: px)
    body.append(fourcc.data(using: .ascii)!)
    var len = UInt32(8 + png.count).bigEndian
    body.append(Data(bytes: &len, count: 4))
    body.append(png)
}
var icns = "icns".data(using: .ascii)!
var totalLen = UInt32(8 + body.count).bigEndian
icns.append(Data(bytes: &totalLen, count: 4))
icns.append(body)
try! icns.write(to: URL(fileURLWithPath: outPath))
SWIFT

cat > "$APP_DIR/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>WholeChip</string>
  <key>CFBundleDisplayName</key>
  <string>WholeChip</string>
  <key>CFBundleIdentifier</key>
  <string>ai.ravenscar.wholechip</string>
  <key>CFBundleVersion</key>
  <string>4</string>
  <key>CFBundleShortVersionString</key>
  <string>0.2.2</string>
  <key>CFBundleExecutable</key>
  <string>WholeChip</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon.icns</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>LSMinimumSystemVersion</key>
  <string>15.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key>
    <true/>
  </dict>
</dict>
</plist>
PLIST

codesign --force --deep --sign - "$APP_DIR"
touch "$APP_DIR" "$APP_DIR/Contents/Info.plist" "$APP_DIR/Contents/Resources/AppIcon.icns"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP_DIR" 2>/dev/null || true
echo "Built & signed app bundle: $APP_DIR ($(file -b "$APP_DIR/Contents/MacOS/WholeChip"))"
