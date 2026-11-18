import torch


def normalize_prediction_to_target_electrons(probe_output, input_dict, eps=1e-12):
    target_electrons = input_dict.get("target_electrons")
    if target_electrons is None:
        return probe_output

    num_probes = input_dict["num_probes"].to(probe_output.dtype)
    num_voxels = input_dict["num_voxels"].to(probe_output.dtype)
    voxel_volume = input_dict["voxel_volume"].to(probe_output.dtype)
    target_electrons = target_electrons.to(probe_output.dtype)

    if probe_output.ndim == 3:
        charge_channel = probe_output[:, :, 0]
    else:
        charge_channel = probe_output

    estimated_electron_count = charge_channel.sum(dim=1) / num_probes * num_voxels * voxel_volume
    safe_denom = torch.where(
        estimated_electron_count.abs() > eps,
        estimated_electron_count,
        torch.ones_like(estimated_electron_count),
    )
    scales = torch.where(
        estimated_electron_count.abs() > eps,
        target_electrons / safe_denom,
        torch.ones_like(target_electrons),
    )

    if probe_output.ndim == 3:
        return probe_output * scales[:, None, None]
    return probe_output * scales[:, None]
