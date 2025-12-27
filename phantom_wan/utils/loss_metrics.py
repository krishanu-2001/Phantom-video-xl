import torch
import torchvision.transforms.functional as TF

from transnetv2_pytorch import TransNetV2
import os
# os.environ["TRANSFORMERS_NO_FLASH_ATTENTION"] = "1"
# os.environ["FLASH_ATTENTION_DISABLE"] = "1"

from transformers import CLIPProcessor, CLIPModel
from PIL import Image
from openai import OpenAI
import cv2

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



def extract_last_frame(video_path, save_path=None):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Could not open video: " + video_path)

    # Get total number of frames
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Set the video to the last frame (frame index = total_frames - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)

    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise ValueError("Could not read the last frame.")

    # Save frame if needed
    if save_path:
        cv2.imwrite(save_path, frame)

    return frame



def compute_clip_goal_consistency(video_clip_path, prompt):
    # Load model
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", device_map="auto")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    last_frame = extract_last_frame(video_clip_path)
    # Convert BGR (OpenCV) to RGB (PIL)
    last_frame_rgb = cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB)
    # Convert numpy array to PIL Image
    image = Image.fromarray(last_frame_rgb)

    client = OpenAI(api_key="")

    def ask(prompt):
        response = client.chat.completions.create(
            model="gpt-4o-mini",      # or "gpt-4.1" if you want a stronger model
            messages=[
            {"role": "system", "content": "You are a helpful assistant. You are given a prompt which explains a step in a cooking recipe. Your task is to answer how the final image looks like in a concise description (one line for CLIP model to process). The user has used a model to generate a video clip corresponding to this prompt and is looking to check goal consistency through a metric which takes in the last frame of the video clip and the prompt. The prompt is given to you and you need to answer how the final image looks like in a brief, concise way. Just output the description and do not include things like 'the final image shows...'"},
            {"role": "user", "content": prompt}
        ]
        )
        return response.choices[0].message.content

    # Text description of the final image
    texts = ask(prompt)
    print(texts)

    # Preprocess with truncation to handle long texts
    inputs = processor(text=[texts], images=image, return_tensors="pt", padding=True, truncation=True, max_length=77)

    # Forward pass
    with torch.no_grad():
        outputs = model(**inputs)

    # Get similarity scores
    logits_per_image = outputs.logits_per_image
    similarity = logits_per_image.item() 

    probability = logits_per_image.softmax(dim=1).item()

    return similarity, probability

# print(compute_clip_goal_consistency("/home/aj38253/vr/identity-grpo/outputs/identity_grpo/save_video_test/vace/226_0_0_0.mp4", "slice the meat"))
