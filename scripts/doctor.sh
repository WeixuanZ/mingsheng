#!/usr/bin/env bash
set -euo pipefail

echo "=== 明声 MingSheng ==="
echo "Host: $(uname -s) / $(uname -m)"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "[WARN] Installing on an iPhone needs macOS with Xcode."
  echo "       On this machine you can still run: make test && make web-demo"
  exit 0
fi

if [[ "$(uname -m)" != "arm64" ]]; then
  echo "[FAIL] This Mac is Intel. Qwen3-ASR is MLX and needs a current Xcode on Apple silicon."
  exit 1
fi

echo "macOS: $(sw_vers -productVersion)"

if ! command -v xcodebuild >/dev/null 2>&1; then
  echo "[FAIL] Install Xcode, then: sudo xcode-select -s /Applications/Xcode.app"
  exit 1
fi
echo "Xcode: $(xcodebuild -version | tr '\n' ' ')"

# shellcheck source=github_host.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/github_host.sh"
github_or_mirror "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if command -v xcodegen >/dev/null 2>&1; then
  echo "XcodeGen: $(xcodegen --version)"
else
  echo "[WARN] xcodegen not found. Install with: brew install xcodegen"
fi

echo ""
echo "=== iPhones ==="
if xcrun devicectl list devices >/dev/null 2>&1; then
  xcrun devicectl list devices | grep -E "Name|iPhone|iPad" || echo "No iPhone or iPad connected."
else
  echo "[WARN] xcrun devicectl needs Xcode 15 or newer."
fi

echo ""
echo "=== Signing identities ==="
security find-identity -v -p codesigning 2>/dev/null | head -n 10 || true
echo ""
echo "Doctor check complete."