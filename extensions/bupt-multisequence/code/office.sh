#!/usr/bin/env bash
set -euo pipefail
# Export a local working copy with stable CJK fallback. Use fresh profiles for reproducible layout.
mkdir -p local/office
cat >local/office/fonts.conf <<'FC'
<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<fontconfig>
<include>/etc/fonts/fonts.conf</include>
<match target="pattern">
<test name="family" compare="eq"><string>Hiragino Sans GB</string></test>
<edit name="family" mode="prepend" binding="strong"><string>Noto Sans CJK SC</string></edit>
</match>
<match target="pattern">
<test name="family" compare="eq"><string>Microsoft YaHei</string></test>
<edit name="family" mode="prepend" binding="strong"><string>Noto Sans CJK SC</string></edit>
</match>
</fontconfig>
FC
export FONTCONFIG_FILE=$PWD/local/office/fonts.conf
profile=$(mktemp -d "$PWD/local/office/renderer.XXXXXX")
trap 'rm -rf -- "$profile"' EXIT
dest=$1;shift
mkdir -p "$dest"
libreoffice -env:UserInstallation="file://$profile" --headless --convert-to pdf --outdir "$dest" "$@"
