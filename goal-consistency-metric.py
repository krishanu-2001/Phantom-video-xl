import os
from unittest import result
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import av
import torch
import torchvision.transforms.functional as TF
import torchvision.transforms as T
from PIL import Image
from transformers import AutoModel, AutoImageProcessor
import torch
from PIL import Image
import torch
import cv2
from transformers import CLIPProcessor, CLIPModel
from pydantic import BaseModel
import json
import pandas as pd
from tqdm import tqdm

import numpy as np
import torch
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity

client = OpenAI(api_key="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")


def load_video_to_tensor(video_path, device="cuda"):
    """
    Load a video from disk and convert it to a tensor [T, C, H, W]
    with values in [-1, 1].

    Args:
        video_path (str): path to the mp4 video
        device (str or torch.device): device to place tensor on

    Returns:
        torch.Tensor: [T, C, H, W] float32, normalized to [-1,1]
    """
    # Open video container
    container = av.open(video_path)

    frames = []
    for frame in container.decode(video=0):
        # Convert frame (H,W,C) uint8 → PIL → tensor
        img = frame.to_image()               # PIL Image (RGB)
        tensor = TF.to_tensor(img)           # -> [C,H,W], float32 in [0,1]
        
        # Normalize to [-1,1]
        tensor = tensor * 2.0 - 1.0
        
        frames.append(tensor)

    if len(frames) == 0:
        raise RuntimeError(f"No frames found in {video_path}")

    video_tensor = torch.stack(frames, dim=0).to(device)  # [T,C,H,W]

    return video_tensor

def dino_l2_consec(video):
    """
    Compute L2 distance between consecutive frames of the video.

    Args:
        video (torch.Tensor): [T, C, H, W] in [-1,1] range.

    Returns:
        dict containing:
            - l2_per_pair: list of L2 distances between frame t and t+1
            - avg_l2: average L2 consecutive-frame distance
    """
    if video is None:
        return {}

    if video.dim() != 4:
        raise ValueError(f"Expected video tensor [T, C, H, W], got {video.shape}")

    device = video.device
    T = video.shape[0]

    l2_per_pair = []

    # Iterate over consecutive pairs
    for t in range(T - 1):
        f1 = video[t].float()
        f2 = video[t + 1].float()
        f1_emb = get_dinov2_embedding(processor, model, f1, device)
        f2_emb = get_dinov2_embedding(processor, model, f2, device)

        # L2 metric per pair
        l2 = torch.mean((f1_emb - f2_emb) ** 2)
        l2_per_pair.append(l2.item())

    return {
        "l2_per_pair": l2_per_pair,
        "avg_l2": float(torch.tensor(l2_per_pair).mean()) if l2_per_pair else None
    }


def get_dinov2_embedding(processor, model, image, device="cpu"):
    """
    Compute DINOv2 embedding for a PIL image or tensor image.
    Returns a vector of shape [embed_dim].
    """

    # Convert Torch tensor image → PIL
    if isinstance(image, torch.Tensor):
        img = image.detach().cpu()
        if img.min() < 0:
            img = (img + 1) / 2.0  # [-1,1] → [0,1]
        image = T.ToPILImage()(img)

    # Preprocess
    inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        embedding = outputs.pooler_output.squeeze(0)

    return embedding  # shape [D]


def load_dinov2(device="cpu"):
    repo = "facebook/dinov2-small"
    processor = AutoImageProcessor.from_pretrained(repo)
    model = AutoModel.from_pretrained(repo).to(device)
    model.eval()
    return processor, model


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


def get_text_embeddings(texts):
    inputs = clip_processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        text_features = clip_model.get_text_features(**inputs)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features

class FinalImageDescription(BaseModel):
    description: str
    reasoning: str   

def get_image_embedding(frame):
    inputs = clip_processor(images=[frame], return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        video_embedding = clip_model.get_image_features(**inputs)
    video_embedding = video_embedding / video_embedding.norm(dim=-1, keepdim=True)
    return video_embedding

def compute_clip_goal_consistency(video_clip_path, texts):

    last_frame = extract_last_frame(video_clip_path)
    # Convert BGR (OpenCV) to RGB (PIL)
    last_frame_rgb = cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB)
    # Convert numpy array to PIL Image
    image = Image.fromarray(last_frame_rgb)

    prompt = ""
    for id,text in enumerate(texts):
        prompt += f"{id}--> {text}\n"
    
    prompt = prompt.strip()


    response = client.responses.parse(
        model="gpt-5-mini",      # or "gpt-4.1" if you want a stronger model
        input=[
        {"role": "system", "content": "You are a helpful assistant that is good at analyzing and working with instructional steps in cooking recipes."},
        {"role": "user", "content": f"You are given a series of steps of a cooking recipe. Your task is to answer how the final image of the final dish that is made would look like (once all the steps are done) in a concise description (one line for CLIP model to process). Basically the user has used a model to generate a video clip corresponding to this prompt and is looking to check goal consistency through a metric which takes in the last frame of the video clip and the prompt. So you need to answer how the final image looks like in a brief, concise way. Output the concise description as well as your reasoning.\n STEPS : {prompt}"}
    ],
    text_format=FinalImageDescription,
    )
    event = response.output_parsed
    fin_text = event.description

    text_embedding = get_text_embeddings([fin_text])
    image_embedding = get_image_embedding(image)

    sim = cosine_similarity(image_embedding.cpu().numpy(), text_embedding.cpu().numpy())[0]

    # print(sim)
    return sim





    # Preprocess with truncation to handle long texts
    # inputs = clip_processor(text=[texts], images=image, return_tensors="pt", padding=True, truncation=True, max_length=77)

    # inputs = {k: v.to(device) for k, v in inputs.items()}
    # Forward pass
    # with torch.no_grad():
    #     outputs = clip_model(**inputs)

    # Get similarity scores
    # logits_per_image = outputs.logits_per_image
    # similarity = logits_per_image.item() 

    # probability = logits_per_image.softmax(dim=1).item()

    # return similarity

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')



with open("/home/aj38253/vr/data2.json","r") as f:
    data = json.load(f)

temp_df = pd.read_csv("final_common.csv")
final_video_ids = temp_df["video_id"].tolist()

if os.path.exists("final_results.json"):
    with open("final_results.json", "r") as f:
        results = json.load(f)
else:
    results = {}

clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_model.to(device)
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

config_vars = ["enhance_finetune_videos", "enhance_videos", "baseline_videos"]

METRIC_NAME = "goal-consistency"

for video_id in tqdm(final_video_ids):
    if video_id not in results:
        results[video_id] = {"enhance_finetune_videos": {}, "enhance_videos": {}, "baseline_videos": {}}
    for config in config_vars:
        # if METRIC_NAME in results[video_id][config]:
        #     continue
        num_steps = len(data[video_id]['steps'])
        final_video_path = f"/hdd1/aj38253/vr/{config}/{video_id}/slice_{str(num_steps-1)}.mp4"
        texts = [data[video_id]['steps'][idx]['text'] for idx in range(num_steps)]
        sim = compute_clip_goal_consistency(final_video_path,texts)
        results[video_id][config][METRIC_NAME] = float(sim[0])
        
        with open("final_results.json", "w") as f:
            json.dump(results,f)