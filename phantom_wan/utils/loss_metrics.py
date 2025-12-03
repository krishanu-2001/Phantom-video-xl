import torch
import torchvision.transforms.functional as TF

from transnetv2_pytorch import TransNetV2

device = 'cpu'
# Initialize TransNetV2 model
_transnet_model = TransNetV2()
state_dict = torch.load("transnetv2-pytorch-weights.pth",
                        map_location=device)
_transnet_model.load_state_dict(state_dict)
_transnet_model.to(device)
_transnet_model.eval()


def compute_video_metrics(video, ref_images):
    """
    Compute L2 distance between the first frame of the video and
    each reference image (all torch tensors).

    Args:
        video (torch.Tensor): [T, C, H, W] in [-1,1] range.
        ref_images (list[torch.Tensor]): list of [C, H, W] tensors in [-1,1].

    Returns:
        dict with L2 distances and best match index.
    """
    if video is None or len(ref_images) == 0:
        return {}

    if video.dim() != 4:
        raise ValueError(f"Expected video tensor [C, T, H, W], got {video.shape}")

    # First frame [C, H, W]
    first_frame = video[0].detach()
    first_frame = first_frame.to(device)
    _, h, w = first_frame.shape

    l2_per_ref = []

    for ref in ref_images:   # ref is already a torch tensor
        ref_tensor = ref.to(device).float()

        # Resize if needed
        if ref_tensor.shape[1:] != (h, w):
            ref_tensor = TF.resize(ref_tensor, [h, w])

        # L2 metric
        l2 = torch.mean((first_frame - ref_tensor) ** 2)
        l2_per_ref.append(l2.item())

    distances = torch.tensor(l2_per_ref)
    best_l2, best_index = torch.min(distances, dim=0)

    return {
        "l2_per_ref": l2_per_ref,
        "best_l2": float(best_l2),
        "best_index": int(best_index),
    }


def transnetv2_shot_change_score(video, ref_images):
    """
    Compute TransNetV2-PyTorch shot-change probability between:
        ref_images[0]  →  video[:,0]

    Both must be torch tensors in [-1,1].

    Returns:
        {"shot_probability": float}
    """
    if video is None or len(ref_images) == 0:
        return {}

    if video.dim() != 4:
        raise ValueError(f"Expected video tensor [T, C, H, W], got {video.shape}")

    first_frame = video[0].detach()
    device = first_frame.device
    _, h, w = first_frame.shape

    ref_tensor = ref_images[0].to(device).float()

    # Resize if different resolution
    if ref_tensor.shape[1:] != (h, w):
        ref_tensor = TF.resize(ref_tensor, [h, w])

    # Stack into 2-frame input (shape: [1, T=2, C, H, W])
    two_frame_video = torch.stack([ref_tensor, first_frame], dim=0)  # [2, C, H, W]
    two_frame_video = two_frame_video.unsqueeze(0)  # [1, 2, C, H, W]
    two_frame_video = two_frame_video.permute(0, 1, 3, 4, 2)  # [B, T, H, W, C]
    two_frame_video = two_frame_video.to(torch.uint8)
    with torch.no_grad():
        single_pred, _ = _transnet_model.predict_raw(two_frame_video)
        single_pred = single_pred.flatten().detach().cpu().numpy()

    print(f"TransNetV2 shot-change probability: {single_pred[0]}")
    return {
        "shot_probability": single_pred[0]
    }
