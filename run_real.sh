#!/usr/bin/env bash
# One explicit test per invocation. No arguments show help.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "${HOME}/fusion-venv/bin/python" ]]; then
    PYTHON="${HOME}/fusion-venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

if [[ "${1:-}" == localization ]]; then
  export ROS_DOMAIN_ID=42
  set +u
  for setup_sh in \
    /opt/ros/foxy/setup.bash \
    "${HOME}/cyclonedds_ws/install/setup.bash" \
    "${HOME}/fusion_ros2_ws/install/setup.bash"; do
    if [[ -f "${setup_sh}" ]]; then
      # shellcheck disable=SC1090
      source "${setup_sh}"
    fi
  done
  set -u
  if [[ -n "${CYCLONEDDS_URI:-}" ]]; then
    dds_xml="${CYCLONEDDS_URI#file://}"
    if [[ -f "${dds_xml}" ]] && grep -Eq 'Id=["'\'']any["'\'']' "${dds_xml}"; then
      echo "[WARN] CYCLONEDDS_URI (${dds_xml}) contains Domain Id='any' (ISS-04); isolate ROS2 domain 42 from Unitree DDS Domain 0." >&2
    fi
  fi
else
  unset CYCLONEDDS_URI
fi

exec "${PYTHON}" -u -m scripts.sim2real.real_test "$@"
