"""SkyPilot GPU label → representative EC2 instance type for AWS APIs."""

from dataclasses import dataclass

from carbonsight_core.models import JobSpec


@dataclass(frozen=True, slots=True)
class AwsGpuInstanceSpec:
    """Representative EC2 instance for a JobSpec.gpu_type."""

    instance_type: str
    gpus_per_instance: int
    vcpus: int = 0
    memory_gib: int = 0


_AWS_GPU_CATALOG: dict[str, AwsGpuInstanceSpec] = {
    "A100": AwsGpuInstanceSpec(instance_type="p4d.24xlarge", gpus_per_instance=8, vcpus=96, memory_gib=1152),
    "H100": AwsGpuInstanceSpec(instance_type="p5.48xlarge", gpus_per_instance=8, vcpus=192, memory_gib=2048),
    "V100": AwsGpuInstanceSpec(instance_type="p3.16xlarge", gpus_per_instance=8, vcpus=64, memory_gib=488),
    "T4": AwsGpuInstanceSpec(instance_type="g4dn.xlarge", gpus_per_instance=1, vcpus=4, memory_gib=16),
    "A10G": AwsGpuInstanceSpec(instance_type="g5.xlarge", gpus_per_instance=1, vcpus=4, memory_gib=16),
}


_V100_SMALLER_INSTANCES = (
    AwsGpuInstanceSpec("p3.2xlarge", gpus_per_instance=1, vcpus=8, memory_gib=61),
    AwsGpuInstanceSpec("p3.8xlarge", gpus_per_instance=4, vcpus=32, memory_gib=244),
)


def _normalize_gpu_type(gpu_type: str) -> str:
    return gpu_type.strip().upper().split(":")[0].split("-")[0]


def aws_instance_type_for_gpu(gpu_type: str) -> str | None:
    """Return EC2 instance type for a GPU label, or None if unknown."""
    spec = aws_gpu_instance_spec(gpu_type)
    return spec.instance_type if spec else None


def aws_gpus_per_instance(gpu_type: str) -> int:
    """Return GPU count on the representative instance; 1 if unknown."""
    spec = aws_gpu_instance_spec(gpu_type)
    return spec.gpus_per_instance if spec else 1


def aws_gpu_instance_spec(gpu_type: str) -> AwsGpuInstanceSpec | None:
    """Return full EC2 spec for a GPU label, or None if unknown."""
    return _AWS_GPU_CATALOG.get(_normalize_gpu_type(gpu_type))


def aws_accelerators_for_instance(instance_type: str) -> tuple[str, int] | None:
    for gpu_type in _AWS_GPU_CATALOG:
        for spec in _supported_instance_specs(gpu_type):
            if spec.instance_type == instance_type:
                return gpu_type, spec.gpus_per_instance
    return None


def _supported_instance_specs(gpu_type: str) -> tuple[AwsGpuInstanceSpec, ...]:
    spec = aws_gpu_instance_spec(gpu_type)
    if _normalize_gpu_type(gpu_type) == "V100":
        return (*_V100_SMALLER_INSTANCES, _AWS_GPU_CATALOG["V100"])
    return (spec,) if spec else ()


def aws_job_quota_vcpus(job: JobSpec) -> int | None:
    specs = _supported_instance_specs(job.gpu_type)
    if not specs or not job.gpu_count:
        return None
    requested_cpus = job.cpu_count or 0
    if job.instance_type:
        vcpus = next((spec.vcpus for spec in specs if spec.instance_type == job.instance_type), requested_cpus)
        return vcpus * job.num_nodes if vcpus else None

    for spec in specs:
        if (
            spec.gpus_per_instance >= job.gpu_count
            and spec.vcpus >= requested_cpus
            and spec.memory_gib >= (job.mem_gib or 0)
        ):
            return spec.vcpus * job.num_nodes
    return requested_cpus * job.num_nodes if requested_cpus else None


def aws_job_estimate_unavailable(job: JobSpec) -> str | None:
    spec = aws_gpu_instance_spec(job.gpu_type)
    if job.gpu_count == 0:
        if job.instance_type:
            return "pricing and power for the pinned instance are unavailable"
        return "CPU-only instance pricing and power are unavailable"
    if job.gpu_count % 1:
        return "fractional accelerator pricing and power are unavailable"
    if job.num_nodes != 1:
        return "multi-node pricing and power are unavailable"
    if (
        spec is None or job.gpu_type.upper() not in _AWS_GPU_CATALOG
        or job.gpu_count > spec.gpus_per_instance
        or job.instance_type not in (None, spec.instance_type)
    ):
        return "hardware is outside the representative AWS GPU catalog"
    if (
        job.constraints
        or (job.cpu_count is not None and job.cpu_count != spec.vcpus)
        or (job.mem_gib is not None and job.mem_gib != spec.memory_gib)
    ):
        return "resource constraints are outside the representative AWS GPU catalog"
    return None
