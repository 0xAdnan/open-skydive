# Releasing Open Skydive (.deb, AppImage & Signed APT Repo on `apt.0x-adnan.com`)

## Release Flow

1. Tag and push a release:
   ```bash
   git tag v0.1.0 && git push origin v0.1.0
   ```
2. `.github/workflows/release.yml` automatically:
   - Compiles and tests the native Rust engine (`target/release/open-skydive`)
   - Packages the Electron Desktop App as **`.deb`** (`open-skydive_<ver>_amd64.deb`) and **`.AppImage`** (`open-skydive_<ver>_x86_64.AppImage`)
   - Publishes all artifacts to **GitHub Releases**
   - Builds and GPG-signs the APT metadata (`Packages`, `Packages.gz`, `Release`, `InRelease`, `Release.gpg`, `open-skydive.gpg`, and `_redirects` pointing `.deb` files to GitHub Releases) and force-pushes it to the `apt` branch.

## One-Time Setup for `apt.0x-adnan.com`

1. Generate a dedicated GPG signing key (keep private key out of git):
   ```bash
   gpg --batch --passphrase '' --quick-gen-key "Open Skydive APT <adnan@0x-adnan.com>" ed25519 sign 0
   gpg --list-secret-keys --keyid-format LONG
   gpg --armor --export-secret-keys <KEY_ID>
   ```
2. In your GitHub repo **Settings → Secrets and variables → Actions**:
   - **Variable:** `APT_GPG_KEY_ID` = `<KEY_ID>`
   - **Secret:** `APT_GPG_PRIVATE_KEY` = exported armored private key
3. Create a free **Cloudflare Pages** project linked to this GitHub repository, set the production branch to **`apt`** (build command empty, output directory `.`), and attach custom domain **`apt.0x-adnan.com`**.

## User Install Command (`apt.0x-adnan.com`)

```bash
curl -fsSL https://apt.0x-adnan.com/open-skydive.gpg | sudo gpg --batch --yes --dearmor -o /usr/share/keyrings/open-skydive.gpg &&
echo "deb [signed-by=/usr/share/keyrings/open-skydive.gpg] https://apt.0x-adnan.com stable main" | sudo tee /etc/apt/sources.list.d/open-skydive.list &&
sudo apt update && sudo apt install open-skydive
```
