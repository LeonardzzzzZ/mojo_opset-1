"""Shared Ascend-NPU profiling helpers for the ported legacy MFU tests."""

import csv
import os


def write_profile_caseid(prof):
    """Write the pytest nodeid beside this profiler's CSV outputs."""
    profiling_path = getattr(getattr(prof, "prof_if", None), "prof_path", None)
    if not profiling_path or not os.path.isdir(profiling_path):
        return None
    caseid = os.environ.get("PYTEST_CURRENT_TEST", "")
    if caseid.endswith(" (call)"):
        caseid = caseid[: -len(" (call)")]
    if not caseid:
        return profiling_path
    output_dir = os.path.join(profiling_path, "ASCEND_PROFILER_OUTPUT")
    if not os.path.isdir(output_dir):
        return profiling_path
    with open(os.path.join(output_dir, "caseid"), "w", encoding="utf-8") as file:
        file.write(caseid)
    return profiling_path


def latest_profiling_dir(profiling_dir):
    """Return the most recently modified profiling run directory."""
    return max(
        (
            os.path.join(profiling_dir, name)
            for name in os.listdir(profiling_dir)
            if os.path.isdir(os.path.join(profiling_dir, name))
        ),
        key=os.path.getmtime,
    )


def kernel_avg_times(profiling_dir, kernel_names):
    """Read op_statistic.csv and return {kernel: avg_time_us} for matches."""
    csv_file_path = os.path.join(latest_profiling_dir(profiling_dir), "ASCEND_PROFILER_OUTPUT", "op_statistic.csv")
    if not os.path.exists(csv_file_path):
        print(f"[MFU] op_statistic.csv not found at: {csv_file_path}")
        return None
    kernel_times = {}
    with open(csv_file_path, mode="r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            kernel_name = row["OP Type"]
            for target_kernel in kernel_names:
                if target_kernel in kernel_name:
                    kernel_times[target_kernel] = float(row["Avg Time(us)"])
                    break
    return kernel_times
