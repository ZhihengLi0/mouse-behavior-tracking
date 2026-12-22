#!/bin/bash
# PDF copies of the two decks (LibreOffice) and of the speaker script (headless Chrome with a throw-away profile).
# Run build_pptx.py and build_pptx.py --zh first.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
NAME=MouseEyeTracking_MitraLab_202612
PY=/Users/lizhiheng/miniforge3/bin/python
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
cd "$HERE"
# LibreOffice started from a script does not see the system fonts here (Arial became Liberation Sans and the Chinese
# text came out empty), so the fonts named in the decks are copied into a throw-away LibreOffice profile.
LO=$(mktemp -d)
mkdir -p "$LO/user/fonts"
for f in "/System/Library/Fonts/Supplemental/Arial.ttf" "/System/Library/Fonts/Supplemental/Arial Bold.ttf" \
         "/System/Library/Fonts/Supplemental/Arial Italic.ttf" "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf" \
         "/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts/msyh.ttc" \
         "/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts/msyhbd.ttc"; do
    if [ -f "$f" ]; then cp "$f" "$LO/user/fonts/"; else echo "font not found: $f"; fi
done
# The PDFs are made from copies of the decks without the video clip (LibreOffice would put the mp4 inside the PDF).
"$PY" build_pptx.py --still >/dev/null
"$PY" build_pptx.py --still --zh >/dev/null
for b in "$NAME" "${NAME}_zh"; do
    /opt/homebrew/bin/soffice "-env:UserInstallation=file://$LO" --headless --convert-to pdf --outdir "$LO" "${b}_still.pptx" >/dev/null 2>&1
    mv "$LO/${b}_still.pdf" "$HERE/$b.pdf"
    rm -f "$HERE/${b}_still.pptx"
done
rm -rf "${LO:?}"
"$PY" build_speech_pdf.py speech_script.md speech_script.html
"$PY" build_speech_pdf.py speech_script.md speech_script_en.html --en
"$PY" make_qa_sheet.py
PROFILE=$(mktemp -d)
for b in speech_script speech_script_en qa_sheet; do
    "$CHROME" --headless --disable-gpu --no-first-run --user-data-dir="$PROFILE" --no-pdf-header-footer \
        --print-to-pdf="$HERE/$b.pdf" "file://$HERE/$b.html" >/dev/null 2>&1
done
rm -rf "${PROFILE:?}"
ls -la "$HERE"/*.pdf
