#!/usr/bin/env bash
set -euo pipefail

# Builds a signed APT repository metadata tree (Packages, Packages.gz, Release, InRelease, Release.gpg)
# plus Cloudflare Pages `_redirects` pointing `.deb` downloads to GitHub Releases.
#
# Usage:
#   APT_GPG_KEY_ID=<keyid> GITHUB_REPO=0xAdnan/open-skydive TAG=v0.1.0 ./scripts/build-apt-repo.sh ./desktop/dist ./apt-out

DIST_DIR="${1:?Pass dist directory containing .deb files}"
OUT_DIR="${2:?Pass output directory for apt repo}"
GITHUB_REPO="${GITHUB_REPO:?Set GITHUB_REPO (e.g. 0xAdnan/open-skydive)}"
TAG="${TAG:?Set TAG (e.g. v0.1.0)}"

mkdir -p "$OUT_DIR/dists/stable/main/binary-amd64"
mkdir -p "$OUT_DIR/pool/main"

cp "$DIST_DIR"/*.deb "$OUT_DIR/pool/main/"

pushd "$OUT_DIR" >/dev/null
dpkg-scanpackages --arch amd64 pool/main > dists/stable/main/binary-amd64/Packages
gzip -9 -k -f dists/stable/main/binary-amd64/Packages

cat > dists/stable/Release <<EOF
Origin: Open Skydive
Label: Open Skydive
Suite: stable
Codename: stable
Architectures: amd64
Components: main
Description: Open-source real-time voice and live-video AI desktop co-pilot for Linux
Date: $(LC_ALL=C date -Ru)
EOF

apt-ftparchive release dists/stable >> dists/stable/Release

if [[ -n "${APT_GPG_KEY_ID:-}" ]]; then
  gpg --batch --yes --default-key "$APT_GPG_KEY_ID" -abs -o dists/stable/Release.gpg dists/stable/Release
  gpg --batch --yes --default-key "$APT_GPG_KEY_ID" --clearsign -o dists/stable/InRelease dists/stable/Release
  gpg --batch --yes --armor --export "$APT_GPG_KEY_ID" > open-skydive.gpg
fi

# Generate Cloudflare Pages _redirects so large .deb files serve from GitHub Releases while git stays tiny
: > _redirects
for deb in pool/main/*.deb; do
  base="$(basename "$deb")"
  echo "/pool/main/$base https://github.com/$GITHUB_REPO/releases/download/$TAG/$base 302" >> _redirects
  rm -f "$deb"
done
rmdir pool/main pool 2>/dev/null || true
popd >/dev/null

echo "Signed APT repo built at $OUT_DIR"
