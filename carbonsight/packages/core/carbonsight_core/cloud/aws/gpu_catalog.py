"""The GPU instances AWS sells, read from the packaged price file."""

import json
from dataclasses import dataclass
from math import ceil
from pathlib import Path

from carbonsight_core.models import JobSpec

# Rebuilt by scripts/refresh_aws_prices.py.
GPU_PRICE_FILE: dict = json.loads(Path(__file__).with_name("gpu_prices.json").read_text())


@dataclass(frozen=True, slots=True)
class AwsGpuInstanceSpec:
    instance_type: str
    gpu: str
    gpus_per_instance: int
    vcpus: int
    memory_gib: float


_INSTANCES: dict[str, AwsGpuInstanceSpec] = {
    name: AwsGpuInstanceSpec(name, row["gpu"], row["gpus"], row["vcpus"], row["memory_gib"])
    for name, row in GPU_PRICE_FILE["instances"].items()
}


def _region_count(spec: AwsGpuInstanceSpec) -> int:
    return len(GPU_PRICE_FILE["instances"][spec.instance_type]["usd_per_hour"])


def aws_instance_for_job(job: JobSpec) -> AwsGpuInstanceSpec | None:
    """The smallest instance with the job's GPU count that meets its CPU, memory and pin."""
    if not job.gpu_count:
        return None
    gpu, count = job.gpu_type.upper(), ceil(job.gpu_count)
    matches = [
        spec for spec in _INSTANCES.values()
        if spec.gpu == gpu
        and spec.gpus_per_instance == count
        and spec.vcpus >= (job.cpu_count or 0)
        and spec.memory_gib >= (job.mem_gib or 0)
        and job.instance_type in (None, spec.instance_type)
    ]
    return min(
        matches,
        key=lambda s: (s.vcpus, s.memory_gib, -_region_count(s), s.instance_type),
        default=None,
    )


def require_aws_shape(job: JobSpec) -> None:
    """Raise ValueError for a GPU request that no AWS instance matches."""
    if not job.gpu_count or aws_instance_for_job(job) is not None:
        return
    gpu, count = job.gpu_type.upper(), ceil(job.gpu_count)
    specs = [spec for spec in _INSTANCES.values() if spec.gpu == gpu]
    if not specs:
        supported = ", ".join(sorted({spec.gpu for spec in _INSTANCES.values()}))
        raise ValueError(f"AWS does not sell {job.gpu_type} instances here. Supported GPUs: {supported}.")
    counts = sorted({spec.gpus_per_instance for spec in specs})
    if count not in counts:
        nearest = next((n for n in counts if n > count), counts[-1])
        names = ", ".join(sorted(s.instance_type for s in specs if s.gpus_per_instance == nearest))
        single = ", ".join(sorted({s.gpu for s in _INSTANCES.values() if s.gpus_per_instance == 1}))
        raise ValueError(
            f"AWS does not sell {gpu}:{count}. Nearest: {gpu}:{nearest} ({names}). "
            f"Single-GPU options: {single}."
        )
    options = ", ".join(
        f"{s.instance_type} ({s.vcpus} vCPU, {s.memory_gib:g} GiB)"
        for s in sorted(specs, key=lambda s: s.vcpus) if s.gpus_per_instance == count
    )
    raise ValueError(
        f"No {gpu}:{count} instance matches the requested instance type, CPUs and memory. "
        f"Options: {options}."
    )


def aws_accelerators_for_instance(instance_type: str | None) -> tuple[str, int] | None:
    spec = _INSTANCES.get(instance_type or "")
    return (spec.gpu, spec.gpus_per_instance) if spec else None


def aws_job_quota_vcpus(job: JobSpec) -> int | None:
    if not job.gpu_count:
        return None
    spec = aws_instance_for_job(job)
    vcpus = spec.vcpus if spec else job.cpu_count or 0
    return vcpus * job.num_nodes if vcpus else None


def aws_job_estimate_unavailable(job: JobSpec) -> str | None:
    if job.gpu_count == 0:
        if job.instance_type:
            return "pricing and power for the pinned instance are unavailable"
        return "CPU-only instance pricing and power are unavailable"
    if job.gpu_count % 1:
        return "fractional accelerator pricing and power are unavailable"
    spec = aws_instance_for_job(job)
    if spec is None:
        return "hardware is outside the AWS GPU catalog"
    if (
        job.constraints
        or (job.cpu_count is not None and job.cpu_count != spec.vcpus)
        or (job.mem_gib is not None and job.mem_gib != spec.memory_gib)
    ):
        return "resource constraints are outside the AWS GPU catalog"
    return None
