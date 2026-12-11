#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ./run.sh [--device auto|cpu|cuda|mps] [--port PORT] [--study] [--offline]
Start Synapse on localhost. The first run downloads the runtime and Gemma weights.
--study opens the recorded Relate study without installing the model runtime.
--offline reuses previously downloaded files.
EOF
}

fail() { printf '%s\n' "$*" >&2; exit 2; }

device=auto
port=8000
study=0
while (($#)); do
  case "$1" in
    --device) (($# >= 2)) || fail "Missing value for --device"; device=$2; shift ;;
    --port) (($# >= 2)) || fail "Missing value for --port"; port=$2; shift ;;
    --study) study=1 ;;
    --offline) export UV_OFFLINE=1 HF_HUB_OFFLINE=1 ;;
    -h|--help) usage; exit 0 ;;
    *) fail "Unknown argument $1 (see ./run.sh --help)" ;;
  esac
  shift
done
case "$device" in auto|cpu|cuda|mps) ;; *) fail "Unknown device $device" ;; esac
[[ "$port" =~ ^[0-9]{1,5}$ ]] && ((10#$port > 0 && 10#$port <= 65535)) || fail "Invalid port $port"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root=$PWD
case "$(uname -s)" in Linux) os=linux ;; Darwin) os=darwin ;; *) fail "Use Linux, macOS or WSL2" ;; esac
case "$(uname -m)" in x86_64|amd64) arch=amd64 ;; arm64|aarch64) arch=arm64 ;; *) fail "Unsupported CPU architecture" ;; esac
cache=${SYNAPSE_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/synapse}
mkdir -p -- "$cache"
cache=$(cd -- "$cache" && pwd)
export UV_CACHE_DIR=${UV_CACHE_DIR:-$cache/uv-cache}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$cache/python}
export HF_HOME=${HF_HOME:-$cache/huggingface}

# Keep downloads private until they have been installed or verified.
temp=
trap 'if [[ -n "$temp" ]]; then rm -rf -- "$temp"; fi' EXIT
download() {
  [[ ${UV_OFFLINE:-0} != 1 ]] || fail "Missing cached file $2. Run once with internet access."
  curl --fail --silent --show-error --location --retry 3 --connect-timeout 15 "$1" -o "$2"
}

uv_bin=$(command -v uv || true)
if [[ -z "$uv_bin" ]]; then
  uv_version=0.12.13
  uv_dir="$cache/uv-$uv_version"
  uv_bin="$uv_dir/uv"
  if [[ ! -x "$uv_bin" ]]; then
    temp=$(mktemp -d "$cache/.bootstrap.XXXXXX")
    printf 'Installing uv %s\n' "$uv_version"
    download "https://astral.sh/uv/$uv_version/install.sh" "$temp/install-uv.sh"
    UV_UNMANAGED_INSTALL="$temp/uv" sh "$temp/install-uv.sh"
    mkdir -p "$uv_dir"
    mv -f -- "$temp/uv/uv" "$uv_bin"
    rm -rf -- "$temp"
    temp=
  fi
fi

relate_version=v1.2.0
relate_bin=$(bash "$root/ops/scripts/find-relate.sh")
if [[ -z "$relate_bin" ]] || ! "$relate_bin" --version | grep -qF "Relate $relate_version"; then
  asset="relate-$os-$arch"
  relate_bin="$cache/relate-$relate_version/$asset"
  if [[ ! -x "$relate_bin" ]]; then
    temp=$(mktemp -d "$cache/.bootstrap.XXXXXX")
    release="https://github.com/relatedb/relate/releases/download/$relate_version"
    printf 'Installing Relate %s\n' "$relate_version"
    download "$release/$asset" "$temp/$asset"
    download "$release/SHA256SUMS" "$temp/SHA256SUMS"
    awk -v name="$asset" '$2 == name { print; found = 1 } END { if (!found) exit 1 }' \
      "$temp/SHA256SUMS" > "$temp/checksum"
    if [[ "$os" == linux ]]; then
      (cd "$temp" && sha256sum -c checksum)
    else
      (cd "$temp" && shasum -a 256 -c checksum)
    fi
    mkdir -p -- "$(dirname -- "$relate_bin")"
    chmod +x "$temp/$asset"
    mv -f -- "$temp/$asset" "$relate_bin"
    rm -rf -- "$temp"
    temp=
  fi
fi
export RELATE="$relate_bin"

python_version='>=3.11,<3.14'
extras=()
profile=study
if (( ! study )); then
  extras=(--extra experiments --extra trace)
  profile=accelerated
  if [[ "$os" == linux && "$device" == auto ]]; then
    if ! "$uv_bin" run --no-project --python "$python_version" python "$root/ops/scripts/has-cuda.py"; then
      device=cpu
    fi
  fi
  if [[ "$device" == cpu ]]; then
    profile=cpu
    extras=(--extra cpu --extra trace)
  fi
fi

export UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$root/data/models/runtime-$profile/.venv}
export PYTHONPATH="$root:$root/backend"
args=(--device "$device" --port "$((10#$port))")
if (( study )); then args+=(--study); fi
exec "$uv_bin" run --project "$root/backend" --python "$python_version" --locked --no-dev \
  "${extras[@]}" python -m synapse_backend.local_run "${args[@]}"
