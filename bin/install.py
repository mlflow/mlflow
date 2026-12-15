"""
Install binary tools for MLflow development.
"""

# ruff: noqa: T201
import argparse
import gzip
import hashlib
import http.client
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError, URLError

# Type definitions
PlatformKey = tuple[
    Literal["linux", "darwin"],
    Literal["x86_64", "arm64"],
]
ExtractType = Literal["gzip", "tar", "binary"]


VERSION_REGEX = re.compile(r"(\d+\.\d+\.\d+)")


@dataclass
class Tool:
    name: str
    version: str
    assets: dict[PlatformKey, tuple[str, str]]  # platform -> (url, sha256)
    version_args: list[str] | None = None  # Custom version check args (default: ["--version"])

    def get_asset(self, platform_key: PlatformKey) -> tuple[str, str] | None:
        return self.assets.get(platform_key)

    def get_version_args(self) -> list[str]:
        """Get version check arguments, defaulting to --version."""
        return self.version_args or ["--version"]

    def get_installed_version(self, binary_path: Path) -> str | None:
        """Run the binary's version command and extract the first X.Y.Z in its output."""
        try:
            output = subprocess.check_output(
                [binary_path, *self.get_version_args()],
                stderr=subprocess.STDOUT,
                text=True,
                timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if match := VERSION_REGEX.search(output):
            return match.group(1)
        return None

    def get_extract_type(self, url: str) -> ExtractType:
        """Infer extract type from URL file extension."""
        if url.endswith(".gz") and not url.endswith(".tar.gz"):
            return "gzip"
        elif url.endswith((".tar.gz", ".tgz")):
            return "tar"
        elif url.endswith(".exe") or ("/" in url and not url.split("/")[-1].count(".")):
            # Windows executables or files without extensions (plain binaries)
            return "binary"
        else:
            # Default to tar for unknown extensions
            return "tar"


# Tool configurations
TOOLS = [
    Tool(
        name="taplo",
        version="0.10.0",
        assets={
            ("linux", "x86_64"): (
                "https://github.com/tamasfe/taplo/releases/download/0.10.0/taplo-linux-x86_64.gz",
                "8fe196b894ccf9072f98d4e1013a180306e17d244830b03986ee5e8eabeb6156",
            ),
            ("darwin", "arm64"): (
                "https://github.com/tamasfe/taplo/releases/download/0.10.0/taplo-darwin-aarch64.gz",
                "713734314c3e71894b9e77513c5349835eefbd52908445a0d73b0c7dc469347d",
            ),
        },
    ),
    Tool(
        name="typos",
        version="1.53.0",
        assets={
            ("linux", "x86_64"): (
                "https://github.com/crate-ci/typos/releases/download/v1.53.0/typos-v1.53.0-x86_64-unknown-linux-musl.tar.gz",
                "e9f7ad767336661a22b4977e929bdb8fef3d3d1ddb630e0cace651058e762681",
            ),
            ("darwin", "arm64"): (
                "https://github.com/crate-ci/typos/releases/download/v1.53.0/typos-v1.53.0-aarch64-apple-darwin.tar.gz",
                "a4877e9ec7062dcd4115a65184c31452dbdc59f06e42c81e13a2230710d92717",
            ),
        },
    ),
    Tool(
        name="conftest",
        version="0.71.1",
        assets={
            ("linux", "x86_64"): (
                "https://github.com/open-policy-agent/conftest/releases/download/v0.71.1/conftest_0.71.1_Linux_x86_64.tar.gz",
                "c3f6b2a753bd56e377a1e51a95ae3e057f926f2e9139f7d5b5dfbbaf810f7985",
            ),
            ("darwin", "arm64"): (
                "https://github.com/open-policy-agent/conftest/releases/download/v0.71.1/conftest_0.71.1_Darwin_arm64.tar.gz",
                "e1cc50d2590b6c5e3da6912666a71264bae82d60bdd62d7ae2b99971ccc8eedd",
            ),
        },
    ),
    Tool(
        name="regal",
        version="0.43.0",
        assets={
            ("linux", "x86_64"): (
                "https://github.com/open-policy-agent/regal/releases/download/v0.43.0/regal_Linux_x86_64",
                "5e7d030064e307d54e6ffa3d85b8d9052d3d40b7afa10262c86c886f8a76559d",
            ),
            ("darwin", "arm64"): (
                "https://github.com/open-policy-agent/regal/releases/download/v0.43.0/regal_Darwin_arm64",
                "23a6e4ef62f288c53e65d770e9325e6d8a9c35ca3f33f6ffb5943c1f381ef540",
            ),
        },
        version_args=["version"],
    ),
    Tool(
        name="buf",
        version="1.76.0",
        assets={
            ("linux", "x86_64"): (
                "https://github.com/bufbuild/buf/releases/download/v1.76.0/buf-Linux-x86_64",
                "a5207dc47826c273d84ce310b803e802c44d5de7d00e999ab3f240905696a0b8",
            ),
            ("darwin", "arm64"): (
                "https://github.com/bufbuild/buf/releases/download/v1.76.0/buf-Darwin-arm64",
                "e911a56bc976944429e4435e754a7bcd2431354e797be622eeed891611f2664c",
            ),
        },
    ),
    Tool(
        name="rg",
        version="16.0.0",
        assets={
            ("linux", "x86_64"): (
                "https://github.com/BurntSushi/ripgrep/releases/download/16.0.0/ripgrep-16.0.0-x86_64-unknown-linux-musl.tar.gz",
                "54268ab4643c00a290a29b0086066d64b3f56236dd805ec64629a86f9bd29fd0",
            ),
            ("darwin", "arm64"): (
                "https://github.com/BurntSushi/ripgrep/releases/download/16.0.0/ripgrep-16.0.0-aarch64-apple-darwin.tar.gz",
                "5a145656d5067144001bfce6648767fd3254599aa736f1ffdb7fb907760b8ca1",
            ),
        },
    ),
    Tool(
        name="lychee",
        version="0.24.2",
        assets={
            ("linux", "x86_64"): (
                "https://github.com/lycheeverse/lychee/releases/download/lychee-v0.24.2/lychee-x86_64-unknown-linux-musl.tar.gz",
                "73657a111819a30c47c08352896796f23d64e4eb2b3ed39b6d32149241566fc5",
            ),
            ("darwin", "arm64"): (
                "https://github.com/lycheeverse/lychee/releases/download/lychee-v0.24.2/lychee-aarch64-apple-darwin.tar.gz",
                "c9d3740ea2d891854d37116c9fba840f37b6e7c89d330e7db84ac333631c4977",
            ),
        },
    ),
]


def get_platform_key() -> PlatformKey | None:
    system = platform.system().lower()
    machine = platform.machine().lower()

    # Normalize machine architecture
    if machine in ["x86_64", "amd64"]:
        machine = "x86_64"
    elif machine in ["aarch64", "arm64"]:
        machine = "arm64"

    # Return if it's a supported platform combination
    if system == "linux" and machine == "x86_64":
        return ("linux", "x86_64")
    elif system == "darwin" and machine == "arm64":
        return ("darwin", "arm64")

    return None


def urlopen_with_retry(
    url: str, max_retries: int = 7, base_delay: float = 1.0
) -> http.client.HTTPResponse:
    """Open a URL with retry logic for transient HTTP errors (e.g., 500)."""
    for attempt in range(max_retries):
        try:
            return urllib.request.urlopen(url)
        except HTTPError as e:
            if e.code in (500, 502, 503, 504) and attempt < max_retries - 1:
                delay = base_delay * (2**attempt)
                print(f"  HTTP {e.code}, retrying in {delay}s... ({attempt + 1}/{max_retries})")
                time.sleep(delay)
            else:
                raise
        except (http.client.RemoteDisconnected, ConnectionResetError, URLError) as e:
            if attempt < max_retries - 1:
                delay = base_delay * (2**attempt)
                print(f"  {e}, retrying in {delay}s... ({attempt + 1}/{max_retries})")
                time.sleep(delay)
            else:
                raise


def download_and_verify(url: str, dest: Path, expected_sha256: str) -> None:
    print(f"Downloading from {url}...")
    sha256 = hashlib.sha256()
    with urlopen_with_retry(url) as response, dest.open("wb") as f:
        while chunk := response.read(1024 * 1024):
            sha256.update(chunk)
            f.write(chunk)
    actual = sha256.hexdigest()
    if actual != expected_sha256:
        raise RuntimeError(
            f"SHA256 mismatch for {url}\n  expected: {expected_sha256}\n  actual:   {actual}"
        )


def extract_gzip(download_path: Path, dest: Path) -> None:
    with gzip.open(download_path, "rb") as gz:
        dest.write_bytes(gz.read())


def extract_tar(download_path: Path, dest: Path, binary_name: str) -> None:
    with tarfile.open(download_path, mode="r:*") as tar:
        for member in tar:
            if member.isfile() and Path(member.name).name == binary_name:
                f = tar.extractfile(member)
                if f is not None:
                    dest.write_bytes(f.read())
                    return
    raise FileNotFoundError(f"Could not find {binary_name} in archive")


def install_tool(tool: Tool, dest_dir: Path, force: bool = False) -> None:
    binary_path = dest_dir / tool.name
    if binary_path.exists():
        installed_version = tool.get_installed_version(binary_path)
        if not force and installed_version == tool.version:
            print(f"  ✓ {tool.name} {tool.version} already installed")
            return
        if installed_version and installed_version != tool.version:
            print(f"  Replacing {tool.name} {installed_version} with {tool.version}...")
        else:
            print(f"  Removing existing {tool.name}...")
        binary_path.unlink()

    platform_key = get_platform_key()

    if platform_key is None:
        supported = [f"{os}-{arch}" for os, arch in tool.assets.keys()]
        raise RuntimeError(
            f"Current platform is not supported. Supported platforms: {', '.join(supported)}"
        )

    asset = tool.get_asset(platform_key)
    if asset is None:
        os, arch = platform_key
        supported = [f"{os}-{arch}" for os, arch in tool.assets.keys()]
        raise RuntimeError(
            f"Platform {os}-{arch} not supported for {tool.name}. "
            f"Supported platforms: {', '.join(supported)}"
        )
    url, expected_sha256 = asset

    with tempfile.TemporaryDirectory() as tmp_dir:
        download_path = Path(tmp_dir) / "download"
        download_and_verify(url, download_path, expected_sha256)

        extract_type = tool.get_extract_type(url)
        if extract_type == "gzip":
            extract_gzip(download_path, binary_path)
        elif extract_type == "tar":
            extract_tar(download_path, binary_path, tool.name)
        elif extract_type == "binary":
            shutil.move(download_path, binary_path)
        else:
            raise ValueError(f"Unknown extract type: {extract_type}")

    # Make executable
    binary_path.chmod(0o755)

    # Verify installation by running version command
    version_cmd = [binary_path] + tool.get_version_args()
    subprocess.check_call(version_cmd, timeout=5)
    print(f"Successfully installed {tool.name} to {binary_path}")


def main() -> None:
    all_tool_names = [t.name for t in TOOLS]
    parser = argparse.ArgumentParser(description="Install binary tools for MLflow development")
    parser.add_argument(
        "-f",
        "--force-reinstall",
        action="store_true",
        help="Force reinstall by removing existing tools",
    )
    parser.add_argument(
        "tools",
        nargs="*",
        metavar="TOOL",
        help=f"Tools to install (default: all). Available: {', '.join(all_tool_names)}",
    )
    args = parser.parse_args()

    # Filter tools if specific ones requested
    if args.tools:
        if invalid_tools := set(args.tools) - set(all_tool_names):
            parser.error(
                f"Unknown tools: {', '.join(sorted(invalid_tools))}. "
                f"Available: {', '.join(all_tool_names)}"
            )
        tools_to_install = [t for t in TOOLS if t.name in args.tools]
    else:
        tools_to_install = TOOLS

    dest_dir = Path(__file__).resolve().parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    if args.force_reinstall:
        print("Force reinstall: removing existing tools and reinstalling...")
    else:
        print("Installing tools to bin/ directory...")

    for tool in tools_to_install:
        print(f"\nInstalling {tool.name}...")
        install_tool(tool, dest_dir, force=args.force_reinstall)

    print("\nDone!")


if __name__ == "__main__":
    main()
