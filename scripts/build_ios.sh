#!/usr/bin/env bash
set -euo pipefail

# Build MingSheng for iPhone and optionally install it.
# MLX needs an Apple Silicon Mac and a current Xcode.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APPLE_DIR="${ROOT_DIR}/apple"
BUILD_DIR="${APPLE_DIR}/.build-ios"

# shellcheck source=github_host.sh
source "${ROOT_DIR}/scripts/github_host.sh"
github_or_mirror "${ROOT_DIR}"

TEAM_ID="${DEVELOPMENT_TEAM:-}"
BUNDLE_ID="${PRODUCT_BUNDLE_IDENTIFIER:-com.mingsheng.app}"
UDID="${IOS_DEVICE_UDID:-}"
CONFIG="Release"
PERSONAL_TEAM=0
DO_INSTALL=0
ENABLE_ML=0

usage() {
  cat << 'EOF'
Usage: ./scripts/build_ios.sh [options]

Options:
  --team <TEAM_ID>        Apple Developer Team ID (or set DEVELOPMENT_TEAM env var)
  --bundle-id <ID>        Custom bundle identifier (default: com.mingsheng.app;
                          change to e.g. com.yourname.mingsheng if using a free Apple ID)
  --udid <DEVICE_UDID>    Target iPhone UDID (auto-detected via devicectl if omitted)
  --debug                 Build Debug configuration (default: Release)
  --personal-team         Use free Apple ID entitlements (omits increased-memory-limit)
  --enable-ml             Uncomment FluidAudio + mlx-audio-swift SPM packages before generating
  --install               Install and launch on the connected iPhone
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --team)          TEAM_ID="$2"; shift 2 ;;
    --bundle-id)     BUNDLE_ID="$2"; shift 2 ;;
    --udid)          UDID="$2"; shift 2 ;;
    --debug)         CONFIG="Debug"; shift ;;
    --personal-team) PERSONAL_TEAM=1; shift ;;
    --enable-ml)     ENABLE_ML=1; shift ;;
    --install)       DO_INSTALL=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *)               echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "[ERROR] build_ios.sh must be run on macOS with Xcode installed." >&2
  exit 1
fi

if [[ "$(uname -m)" != "arm64" ]]; then
  echo "[ERROR] Qwen3-ASR uses MLX. Build this on an Apple Silicon Mac with a current Xcode." >&2
  exit 1
fi

if ! command -v xcodegen >/dev/null 2>&1; then
  echo "[ERROR] xcodegen is required. Install with: brew install xcodegen" >&2
  exit 1
fi

if [[ "${ENABLE_ML}" -eq 1 ]]; then
  echo "[INFO] Qwen3-ASR, Paraformer, and Sortformer are already linked in apple/Package.swift."
fi

SPEC_FILE="${APPLE_DIR}/project.yml"
if [[ "${PERSONAL_TEAM}" -eq 1 ]]; then
  echo "[INFO] Free Apple ID: dropping entitlements a personal team cannot sign."
  echo "       SharePlay and the 12 GB memory limit need the paid developer program."
  echo "       A free install expires after 7 days unless AltStore or SideStore refreshes it."
  SPEC_FILE="${APPLE_DIR}/.project.personal.yml"
  grep -v -e "increased-memory-limit" -e "group-session" -e "com.apple.security." "${APPLE_DIR}/project.yml" > "${SPEC_FILE}"
fi

echo "[1/4] Generating MingSheng.xcodeproj via XcodeGen..."
(
  cd "${APPLE_DIR}"
  PRODUCT_BUNDLE_IDENTIFIER="${BUNDLE_ID}" \
  DEVELOPMENT_TEAM="${TEAM_ID}" \
  xcodegen generate --spec "${SPEC_FILE}"
)

if [[ -z "${UDID}" && "${DO_INSTALL}" -eq 1 ]]; then
  echo "[INFO] Auto-detecting a connected iPhone..."
  UDID="$(xcrun devicectl list devices 2>/dev/null | awk '/iPhone/ { print }' | grep -E -o '[0-9A-Fa-f]{8}-([0-9A-Fa-f]{4}-){3}[0-9A-Fa-f]{12}' | head -n 1 || true)"
  if [[ -z "${UDID}" ]]; then
    echo "[WARN] No connected iPhone detected. Unlock the phone, tap Trust, turn on Developer Mode, and re-run with --udid." >&2
  else
    echo "[INFO] Detected iPhone UDID: ${UDID}"
  fi
fi

XCODE_ARGS=(
  -project "${APPLE_DIR}/MingSheng.xcodeproj"
  -scheme "MingSheng"
  -configuration "${CONFIG}"
  -sdk iphoneos
  -destination "generic/platform=iOS"
  -derivedDataPath "${BUILD_DIR}"
  "ARCHS=arm64"
  "ONLY_ACTIVE_ARCH=NO"
  "PRODUCT_BUNDLE_IDENTIFIER=${BUNDLE_ID}"
  -allowProvisioningUpdates
)

if [[ -n "${TEAM_ID}" ]]; then
  XCODE_ARGS+=("DEVELOPMENT_TEAM=${TEAM_ID}" "CODE_SIGN_STYLE=Automatic")
else
  echo "[WARN] No --team provided. Building unsigned archive check; pass --team <TEAM_ID> to sign for your iPhone."
  XCODE_ARGS+=("CODE_SIGNING_ALLOWED=NO")
fi

echo "[2/4] Building the iPhone app (${CONFIG})..."
xcodebuild "${XCODE_ARGS[@]}" build

APP_PATH="${BUILD_DIR}/Build/Products/${CONFIG}-iphoneos/MingSheng.app"
if [[ ! -d "${APP_PATH}" ]]; then
  echo "[ERROR] Expected built app at ${APP_PATH}, but it was not found." >&2
  exit 1
fi
echo "[3/4] Build succeeded: ${APP_PATH}"

if [[ -z "${TEAM_ID}" ]]; then
  echo "[INFO] Ad-hoc signature. Sideloadly replaces it with your Apple ID."
  while IFS= read -r item; do
    codesign --force --sign - --timestamp=none "${item}"
  done < <(find "${APP_PATH}" -depth \( -name '*.framework' -o -name '*.dylib' -o -name '*.appex' \))
  codesign --force --sign - --timestamp=none "${APP_PATH}"
fi

IPA_DIR="${ROOT_DIR}/build"
rm -rf "${IPA_DIR}/Payload"
mkdir -p "${IPA_DIR}/Payload"
cp -R "${APP_PATH}" "${IPA_DIR}/Payload/"
rm -f "${IPA_DIR}/MingSheng.ipa"
( cd "${IPA_DIR}" && zip -qr MingSheng.ipa Payload )
echo "[INFO] IPA: ${IPA_DIR}/MingSheng.ipa"

if [[ "${DO_INSTALL}" -eq 1 ]]; then
  if [[ -z "${TEAM_ID}" ]]; then
    echo "[ERROR] Cannot install an unsigned build. Re-run with --team <YOUR_APPLE_TEAM_ID> --install" >&2
    exit 1
  fi
  if [[ -z "${UDID}" ]]; then
    echo "[ERROR] Cannot install without a connected iPhone. Pass --udid <UDID>." >&2
    exit 1
  fi
  echo "[4/4] Installing and launching MingSheng on ${UDID}..."
  if ! xcrun devicectl device install app --device "${UDID}" "${APP_PATH}"; then
    echo "[ERROR] Xcode could not install onto this iPhone." >&2
    echo "        The app itself built. The signed copy is:" >&2
    echo "        ${APP_PATH}" >&2
    echo "        ${IPA_DIR}/MingSheng.ipa" >&2
    echo "        This Xcode does not support the iOS version on the phone." >&2
    exit 1
  fi
  xcrun devicectl device process launch --device "${UDID}" "${BUNDLE_ID}" || true
  echo "[DONE] MingSheng is installed. Open it, allow the microphone and speech recognition, and speak Chinese."
else
  echo "[4/4] Skipping device install (pass --install to put it on the connected iPhone)."
fi
