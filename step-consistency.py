from pydantic import BaseModel
from typing import List

import cv2
import numpy as np
import os
import torch

from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
from openai import OpenAI
import cv2
import os
import torch
from sklearn.metrics.pairwise import cosine_similarity


class SimilarTexts(BaseModel):
    similar_texts: list[str]
    reasoning: str                                                                                                                                               



def extract_uniform_frames(video_path, k=5, save_dir=None):
    """
    Extract k uniformly spaced frames from a video.

    Args:
        video_path (str): Path to the video file.
        k (int): Number of frames to sample.
        save_dir (str, optional): Directory to save frames. If None, frames are not saved.

    Returns:
        List of frames (as numpy arrays).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open video: " + video_path)

    # Get total number of frames
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        raise ValueError("Video has no frames: " + video_path)

    # Generate k uniformly spaced frame indices
    frame_indices = np.linspace(0, total_frames - 1, k, dtype=int)
    frames = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        frames.append(frame)
        # Save if save_dir is provided
        if save_dir:
            save_path = f"{save_dir}/frame_{idx}.jpg"
            cv2.imwrite(save_path, frame)

    cap.release()
    return frames

def get_video_embedding(frames):
    inputs = processor(images=frames, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        img_features = model.get_image_features(**inputs)
    # Average over frames
    video_embedding = img_features.mean(dim=0, keepdim=True)
    # Normalize
    video_embedding = video_embedding / video_embedding.norm(dim=-1, keepdim=True)
    return video_embedding

def get_text_embeddings(texts):
    inputs = processor(text=texts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        text_features = model.get_text_features(**inputs)
    # Normalize
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

video_clip_path = "/home/aj38253/vr/identity-grpo/outputs/identity_grpo/save_video_test/vace/226_0_0_0.mp4"
text = "making dessert made out of carrots"

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", device_map="auto")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

frames = extract_uniform_frames(video_clip_path, k=16)
# Convert BGR (OpenCV) to RGB (PIL)
frame_rgbs = []

for frame in frames:
    frame_rgbs.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

images = []
for frame_rgb in frame_rgbs:
    images.append(Image.fromarray(frame_rgb))

client = OpenAI(api_key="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")

response = client.responses.parse(
    model="gpt-5-mini",
    input=[
        {"role": "system", "content": "You are a helpful assistant who is good at analyzing pieces of text and generating similar texts to them"},
        {
            "role": "user",
            "content": f"""You are given a text which is a step in a cooking recipe. Your task is to generate 5 similar texts to it, which also differ from it and each other in one or more key aspects. For example, if the text is 'peel the carrots'
            a similar text could be 'peel the onions' or 'wash the carrots'.capitalize

            INPUT TEXT : {text}
            """,
        },
    ],
    text_format=SimilarTexts,
)

event = response.output_parsed
fin_texts = event.similar_texts
fin_texts.append(text)

video_embedding = get_video_embedding(frames)
text_embeddings = get_text_embeddings(fin_texts)

# Cosine similarity
sim = cosine_similarity(video_embedding.cpu().numpy(), text_embeddings.cpu().numpy())[0]
best_idx = np.argmax(sim)
print(best_idx)


