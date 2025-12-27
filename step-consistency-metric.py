import os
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

class IndividualText(BaseModel):
    text: str
    reasoning: str

class SimilarTexts(BaseModel):
    similar_texts: list[IndividualText]                                                                                                                                            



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
    inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        text_features = model.get_text_features(**inputs)
    # Normalize
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features

def softmax(x):
    x = x - np.max(x)     # for numerical stability
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
model.to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")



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

METRIC_NAME = "step-consistency"

for video_id in tqdm(final_video_ids):
    if video_id not in results:
        results[video_id] = {"enhance_finetune_videos": {}, "enhance_videos": {}, "baseline_videos": {}}

    num_steps = len(data[video_id]['steps'])
    cum_score = {}
    for config in config_vars:
        cum_score[config] = 0
    if METRIC_NAME in results[video_id]["enhance_finetune_videos"] and METRIC_NAME in results[video_id]["enhance_videos"] and METRIC_NAME in results[video_id]["baseline_videos"]:
        continue
    for step in range(num_steps): 
        text = data[video_id]['steps'][step]['text']
        response = client.responses.parse(
            model="gpt-5-mini",
            input=[
                {"role": "system", "content": "You are a helpful assistant who is good at analyzing pieces of text and generating similar texts to them"},
                {
                    "role": "user",
                    "content": f"""You are given a text which is a step in a cooking recipe. Your task is to generate 5 similar texts to it, which also differ from it and each other in one or more key aspects. For example, if the text is 'peel the carrots'
                    a similar text could be 'peel the onions' or 'wash the carrots'. Make sure each of the generated texts is short and crisp (not more than 70 tokens), and provide your reasoning for choosing them as well.

                    INPUT TEXT : {text}
                    """,
                },
            ],
            text_format=SimilarTexts,
        )

        event = response.output_parsed
        fin_texts = []
        for similar_text in event.similar_texts:
            fin_texts.append(similar_text.text)
        fin_texts.append(text)

        text_embeddings = get_text_embeddings(fin_texts)

        for config in config_vars:
            video_path = f"/hdd1/aj38253/vr/{config}/{video_id}/slice_{step}.mp4"
            frames = extract_uniform_frames(video_path, k=8)
            frame_rgbs = []

            for frame in frames:
                frame_rgbs.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            images = []
            for frame_rgb in frame_rgbs:
                images.append(Image.fromarray(frame_rgb))

            video_embedding = get_video_embedding(images)

        
            sim = cosine_similarity(video_embedding.cpu().numpy(), text_embeddings.cpu().numpy())[0]
            soft_sim = softmax(sim)
            # print(soft_sim.shape)
            # print(soft_sim)

            # # print(sim.shape)
            # best_idx = np.argmax(sim)
            # print(best_idx)
            # if best_idx == len(text_embeddings) - 1:
            cum_score[config] += soft_sim[-1]
                
    for config in config_vars:        
        results[video_id][config][METRIC_NAME] = cum_score[config]/num_steps
        
    with open("final_results.json", "w") as f:
        json.dump(results,f)