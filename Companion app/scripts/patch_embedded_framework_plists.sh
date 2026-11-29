#!/bin/sh
# Apple rejects archives when onnxruntime.framework's Info.plist has an empty or
# missing MinimumOSVersion (ITMS-90208 / ITMS-90530). The ONNX Runtime SPM
# XCFramework still ships that key blank as of 1.24.2. Restore the nested
# signature after editing the embedded plist, before Xcode signs the app.
set -e

MIN_OS="${IPHONEOS_DEPLOYMENT_TARGET:-17.0}"
FRAMEWORKS_DIR="${TARGET_BUILD_DIR:?}/${FRAMEWORKS_FOLDER_PATH:?}"
FOUND=0

for name in onnxruntime onnxruntime_extensions; do
  framework="${FRAMEWORKS_DIR}/${name}.framework"
  plist="${framework}/Info.plist"
  [ -f "$plist" ] || continue
  FOUND=1

  current_min_os=$(/usr/libexec/PlistBuddy -c 'Print :MinimumOSVersion' "$plist" 2>/dev/null) || current_min_os=""
  if [ "$current_min_os" != "$MIN_OS" ]; then
    echo "note: setting MinimumOSVersion=${MIN_OS} in ${plist}"
    /usr/libexec/PlistBuddy -c "Set :MinimumOSVersion ${MIN_OS}" "$plist" 2>/dev/null ||
      /usr/libexec/PlistBuddy -c "Add :MinimumOSVersion string ${MIN_OS}" "$plist"
  fi

  if [ "${CODE_SIGNING_ALLOWED:-NO}" = YES ] && [ -n "${EXPANDED_CODE_SIGN_IDENTITY:-}" ]; then
    /usr/bin/codesign --force --sign "$EXPANDED_CODE_SIGN_IDENTITY" --timestamp=none "$framework"
  fi
done

if [ "$FOUND" -eq 0 ]; then
  echo "warning: onnxruntime.framework Info.plist was not in the app bundle yet; MinimumOSVersion was not patched" >&2
fi
