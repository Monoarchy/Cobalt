# BUILD.md — Cross-OS Agent Build Instructions (Cobalt 0.1)

Instructions for humans or AI agents to build the **Cobalt** Rust monorepo (`cobalt-server` + `cobalt` agent) from source on **Windows**, **Linux**, or **macOS**.

---

## 1. Agent Quick Decision Matrix

| OS | Recommended Path | Builds | Notes |
|---|---|---|---|
| **Windows 10/11** | **Path A: WSL2 (Ubuntu)** | `cobalt-server` + `cobalt` | Full stack + NVIDIA CUDA passthrough |
| **Windows 10/11** | **Path B: Native MSVC** | `cobalt` agent only | Pairs with remote/WSL2 server via `/connect <IP>` |
| **Linux** | `./build.sh` | `cobalt-server` + `cobalt` | Add `--no-gui` if GTK3/WebKit2GTK absent |
| **macOS** | `./build.sh` | `cobalt-server` + `cobalt` | Auto-enables `--features gui` |

---

## 2. Fresh-Clone Prerequisite (ALL OSes)

`cobalt-server/.cargo/config.toml` and `cobalt-agent/.cargo/config.toml` are tracked in git and point to `vendor/`, while `vendor/` is gitignored. On a fresh GitHub clone **without** `vendor/`, remove those two files first so Cargo downloads crates from crates.io:

```bash
# Linux / macOS / WSL2
rm -f cobalt-server/.cargo/config.toml cobalt-agent/.cargo/config.toml
```

```powershell
# Windows PowerShell
Remove-Item -ErrorAction SilentlyContinue cobalt-server\.cargo\config.toml, cobalt-agent\.cargo\config.toml
```

*(Skip this only if `cobalt-server/vendor/` and `cobalt-agent/vendor/` exist locally.)*

---

## 3. Windows (10 / 11)

### Path A — Full Stack (`cobalt-server` + `cobalt`) via WSL2 *(Recommended)*

`cobalt-server` currently uses Unix-only process-group APIs (`std::os::unix::process::CommandExt::process_group(0)`), so running the full stack on Windows uses **WSL2**.

1. **In Windows PowerShell (Admin):**
   ```powershell
   wsl --install -d Ubuntu
   # Reboot if prompted, then open Ubuntu.
   ```
2. **GPU (NVIDIA):** Install the normal **Windows NVIDIA driver** on the host. WSL2 gets automatic CUDA passthrough — do **not** install a Linux GPU driver inside WSL2. Verify inside Ubuntu with `nvidia-smi`.
3. **Docker (optional):** Install Docker Desktop for Windows with **WSL2 integration** enabled for Ubuntu, **or** bypass with `COBALT_SKIP_DOCKER_CHECK=1`.
4. **Inside Ubuntu (WSL2):**
   ```bash
   sudo apt update && sudo apt install -y build-essential pkg-config git curl
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
   source "$HOME/.cargo/env"

   git clone https://github.com/Monoarchy/Cobalt.git
   cd Cobalt
   rm -f cobalt-server/.cargo/config.toml cobalt-agent/.cargo/config.toml

   # Headless WebApp + TUI + CLI (no GTK/WebKit needed inside WSL2)
   COBALT_SKIP_DOCKER_CHECK=1 ./build.sh --no-gui
   ```
   *(Drop `COBALT_SKIP_DOCKER_CHECK=1` if Docker Desktop WSL2 integration is active.)*
5. **Run & access from Windows browser:**
   ```bash
   cobalt-server --webapp        # open https://localhost:9090 in Windows browser
   cobalt                        # launch agent TUI
   ```

### Path B — Native Windows (`cobalt` Coding Agent Only, MSVC)

`cobalt-agent` (`opencode-cli`) has native `#[cfg(windows)]` support and runs directly on Windows to connect to a remote or WSL2 Cobalt Server (`/connect <IP>`).

1. **Install prerequisites (PowerShell):**
   - **Visual Studio Build Tools** with **"Desktop development with C++"** workload (provides MSVC `link.exe` & Windows SDK).
   - **Rust (`x86_64-pc-windows-msvc`):**
     ```powershell
     winget install --id Rustlang.Rustup -e
     # Restart terminal, then verify:
     rustc --version; cargo --version
     ```
2. **Clone, un-vendor, and build:**
   ```powershell
   git clone https://github.com/Monoarchy/Cobalt.git
   cd Cobalt
   Remove-Item -ErrorAction SilentlyContinue cobalt-server\.cargo\config.toml, cobalt-agent\.cargo\config.toml

   Push-Location cobalt-agent
   cargo build --release -p opencode-cli
   Pop-Location
   ```
3. **Install binary & `cobalt.cmd` wrapper:**
   ```powershell
   $InstallDir = "$env:USERPROFILE\.local\bin"
   New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
   Copy-Item -Force "cobalt-agent\target\release\opencode.exe" "$InstallDir\cobalt-bin.exe"

   @'
   @echo off
   setlocal
   set "BIN_SRC=%~dp0cobalt-bin.exe"
   if "%~1"=="" ("%BIN_SRC%" tui & exit /b %errorlevel%)
   if /I "%~1"=="-v" ("%BIN_SRC%" version & exit /b %errorlevel%)
   if /I "%~1"=="--version" ("%BIN_SRC%" version & exit /b %errorlevel%)
   for %%S in (serve run tui mini web acp session stats db config auth agent debug mcp export import upgrade uninstall github models generate version attach) do (
     if /I "%~1"=="%%S" ("%BIN_SRC%" %* & exit /b %errorlevel%)
   )
   "%BIN_SRC%" tui %*
   '@ | Set-Content -Encoding ASCII "$InstallDir\cobalt.cmd"
   ```
4. **Add `%USERPROFILE%\.local\bin` to User `PATH`:**
   ```powershell
   $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
   if ($UserPath -notlike "*$InstallDir*") {
     [Environment]::SetEnvironmentVariable("Path", "$UserPath;$InstallDir", "User")
   }
   ```
   Open a new terminal and run `cobalt --version`, then `cobalt` and `/connect <SERVER_IP>`.

### Agent Note — Native Windows `cobalt-server` Porting Hint

Do **not** attempt to build `cobalt-server` natively on Windows unless explicitly asked to patch it. The Unix-only blockers are `use std::os::unix::process::CommandExt;` and `.process_group(0)` in:
- `cobalt-server/src/main.rs`
- `cobalt-server/src/addons.rs`
- `cobalt-server/src/codeweb.rs`
- `cobalt-server/src/chim.rs`

To port: gate `CommandExt` imports and `.process_group(0)` with `#[cfg(unix)]`, and use `std::os::windows::process::CommandExt::creation_flags(0x00000200)` (`CREATE_NEW_PROCESS_GROUP`) under `#[cfg(windows)]`.

---

## 4. Linux (Debian/Ubuntu, Arch, Fedora)

### Prerequisites

```bash
# Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

# Debian / Ubuntu (base + optional native GUI)
sudo apt update && sudo apt install -y build-essential pkg-config git
sudo apt install -y libgtk-3-dev libwebkit2gtk-4.1-dev   # optional, for --gui

# Arch Linux (base + optional native GUI)
sudo pacman -S --needed base-devel pkgconf git
sudo pacman -S --needed gtk3 webkit2gtk-4.1              # optional, for --gui

# Fedora (base + optional native GUI)
sudo dnf install -y gcc gcc-c++ make pkgconf-pkg-config git
sudo dnf install -y gtk3-devel webkit2gtk4.1-devel       # optional, for --gui
```

### Build & Install (Preferred: `./build.sh`)

```bash
git clone https://github.com/Monoarchy/Cobalt.git && cd Cobalt
rm -f cobalt-server/.cargo/config.toml cobalt-agent/.cargo/config.toml

./build.sh                 # cobalt-server + cobalt → ~/.local/bin (auto-detects GUI)
./build.sh --no-gui        # headless server (no GTK/WebKit required)
./build.sh --gui           # force native desktop GUI
./build.sh --server        # cobalt-server only
./build.sh --agent         # cobalt agent only
./build.sh --test          # run unit tests before installing
```

Set `COBALT_INSTALL_DIR=/custom/path` to change install dir, or `COBALT_SKIP_DOCKER_CHECK=1` if Docker isn't installed/running.

### Manual `cargo` Fallback (only if `./build.sh` cannot run)

```bash
(cd cobalt-server && cargo build --release)               # add --features gui for desktop window
(cd cobalt-agent  && cargo build --release -p opencode-cli)
```

---

## 5. macOS (Apple Silicon `arm64` & Intel `x86_64`)

```bash
xcode-select --install
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

git clone https://github.com/Monoarchy/Cobalt.git && cd Cobalt
rm -f cobalt-server/.cargo/config.toml cobalt-agent/.cargo/config.toml

# Install Docker Desktop or pass COBALT_SKIP_DOCKER_CHECK=1
./build.sh                 # auto-enables --features gui on macOS
```

---

## 6. Verification & Troubleshooting

```bash
cobalt-server --help       # confirm server binary & PATH
cobalt --version           # confirm agent wrapper & PATH
./build.sh --test          # optional unit tests
```

| Symptom | Cause | Fix |
|---|---|---|
| `failed to read ... vendor/` | Tracked `.cargo/config.toml` points to missing `vendor/` | Remove both `.cargo/config.toml` files (see §2) |
| `Docker not found` / daemon unreachable | `codeweb` container check in `build.sh` | Start Docker or pass `COBALT_SKIP_DOCKER_CHECK=1` |
| Missing `webkit2gtk-4.1` / `gtk+-3.0` | GUI dev libs absent on Linux | Pass `--no-gui` or install distro dev packages (§4) |
| `cobalt: command not found` | `~/.local/bin` not in `PATH` | Add `export PATH="$HOME/.local/bin:$PATH"` (or User `PATH` on Windows) |
| `unresolved import std::os::unix` on Windows | Building `cobalt-server` natively on MSVC | Use WSL2 (Path A) or build `cobalt-agent` only (Path B) |
| `link.exe not found` on Windows | MSVC Build Tools missing | Install VS Build Tools with "Desktop development with C++" |
