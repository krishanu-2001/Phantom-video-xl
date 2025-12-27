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

def extract_middle_frame(video_path):
    """
    Given a video path, extracts and returns the middle frame as an image (numpy array or PIL.Image).
    """
    cap = cv2.VideoCapture(video_path)
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    middle_frame_num = length // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame_num)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise ValueError(f"Could not extract frame from {video_path}")
    return frame

def identify_objects_in_frame(frame):
    """Use GPT-4o vision to list objects present in a frame.

    Args:
        frame: numpy array in BGR format (as returned by OpenCV).

    Returns:
        List[dict]: [{"object_id": int, "object_name": str}, ...]
    """
    import base64
    import cv2
    import json
    import re

    # Encode the frame as JPEG and then base64 so it can be sent to OpenAI
    if frame is None:
        return []

    # Ensure we have a numpy array in BGR (OpenCV) format
    if not isinstance(frame, np.ndarray):
        raise ValueError("identify_objects_in_frame expects an OpenCV BGR numpy array")

    success, buffer = cv2.imencode(".jpg", frame)
    if not success:
        raise ValueError("Failed to encode frame as JPEG")

    img_b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")

    # Build a prompt that asks GPT to return a clean JSON list of objects
    system_prompt = (
        "You are a vision assistant. You are given a single video frame and must "
        "list all distinct physical objects visible in the frame. "
        "Return ONLY valid JSON of the form: {\"objects\":[{\"name\":\"...\"}, ...]} "
        "with short, single-word or hyphenated names like 'bowl', 'chef', 'cutting-board'."
    )

    user_content = [
        {"type": "text", "text": "Identify all distinct objects visible in this frame and return JSON as specified."},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}", "detail": "low"}},
    ]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        max_tokens=500,
    )

    text = response.choices[0].message.content

    # Try to extract JSON from the response
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return []

    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []

    names = [obj.get("name") for obj in data.get("objects", []) if obj.get("name")]

    return [
        {"object_id": idx, "object_name": name}
        for idx, name in enumerate(names)
    ]


def generate_object_state(object_info, frame, gpt_client=None):
    """Use GPT to generate a short state description for an object.

    Args:
        object_info: dict with at least 'object_name'.
        frame: full frame (not used directly here, but kept for future use/cropping).
        gpt_client: Optional OpenAI client. If None, returns a placeholder description.
    """
    object_name = object_info.get("object_name", "object")
    prompt = (
        f"Describe the current state of the {object_name} in a concise way "
        f"suitable for a cooking video step (max 1 short sentence)."
    )

    if gpt_client is not None:
        # Support both the new OpenAI client (.chat.completions.create)
        # and older style clients (.create)
        try:
            completion = gpt_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
            )
            return completion.choices[0].message.content
        except AttributeError:
            completion = gpt_client.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
            )
            return completion["choices"][0]["message"]["content"]

    # Fallback when no GPT client is provided
    return f"{object_name} (state description placeholder)"

def compare_states(global_state, new_clip_state, prompt_text, gpt_client=None):
    """
    Compare two object states dictionaries (from global and current clip).
    Matches objects by object_name (not object_id) to handle different IDs across clips.
    Returns a dict: object_name -> {"status": "Consistent"/"Inconsistent", "reasoning": str}, 
    and updates global_state as needed.
    If inconsistency is found, uses prompt_text and GPT to judge acceptability.
    """
    consistency = {}
    # Create a mapping from object_name to object data for easier lookup
    global_by_name = {obj.get('object_name'): obj for obj in global_state.values()}
    
    for obj_id, new_obj in new_clip_state.items():
        object_name = new_obj.get('object_name', 'unknown')
        
        if object_name in global_by_name:
            # Found matching object by name
            global_obj = global_by_name[object_name]
            old_desc = global_obj['object_state']
            new_desc = new_obj['object_state']
            
            # Always ask GPT for reasoning about consistency
            if old_desc == new_desc:
                ask_prompt = (
                    f"In a cooking video sequence, an object '{object_name}' has the same state description "
                    f"in two consecutive clips: '{old_desc}'. "
                    f"The current recipe step is: '{prompt_text}'.\n\n"
                    f"Determine if this object is CONSISTENT across these clips. "
                    f"Provide your reasoning: Explain why this object is consistent or inconsistent. "
                    f"Answer in the format: 'CONSISTENT: [your reasoning]' or 'INCONSISTENT: [your reasoning]'."
                )
            else:
                ask_prompt = (
                    f"In a cooking video sequence, an object '{object_name}' changed state. "
                    f"Previous state: '{old_desc}'. Current state: '{new_desc}'. "
                    f"The current recipe step is: '{prompt_text}'.\n\n"
                    f"Determine if this object is CONSISTENT across these clips. "
                    f"Consider: Is this state change expected and acceptable given the recipe step? "
                    f"Provide your reasoning: Explain why this object is consistent or inconsistent. "
                    f"Answer in the format: 'CONSISTENT: [your reasoning]' or 'INCONSISTENT: [your reasoning]'."
                )
            
            if gpt_client is not None:
                # Support both the new OpenAI client (.chat.completions.create)
                # and older style clients (.create)
                try:
                    completion = gpt_client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[{"role": "user", "content": ask_prompt}],
                    )
                    gpt_reply = completion.choices[0].message.content
                except AttributeError:
                    completion = gpt_client.create(
                        model="gpt-4",
                        messages=[{"role": "user", "content": ask_prompt}],
                    )
                    gpt_reply = completion["choices"][0]["message"]["content"]
                
                # Parse GPT's response to determine consistency
                gpt_reply_lower = gpt_reply.lower()
                if "inconsistent:" in gpt_reply_lower:
                    consistency[object_name] = {
                        "status": "Inconsistent",
                        "reasoning": gpt_reply
                    }
                else:
                    # Default to consistent if GPT says consistent or if unclear
                    consistency[object_name] = {
                        "status": "Consistent",
                        "reasoning": gpt_reply
                    }
                    # Update global state if consistent (update the object by its global_id)
                    if old_desc != new_desc:
                        global_obj["object_state"] = new_obj["object_state"]
            else:
                # For mockup, assume state change is acceptable
                consistency[object_name] = {
                    "status": "Consistent",
                    "reasoning": "No GPT client provided - assuming consistent."
                }
                if old_desc != new_desc:
                    global_obj["object_state"] = new_obj["object_state"]
        else:
            # New object (not seen before), ask GPT for reasoning about new object appearance
            new_desc = new_obj['object_state']
            ask_prompt = (
                f"In a cooking video sequence, a new object '{object_name}' appeared with state: '{new_desc}'. "
                f"The current recipe step is: '{prompt_text}'.\n\n"
                f"Determine if this new object appearance is CONSISTENT with the recipe progression. "
                f"Provide your reasoning: Explain why this object appearing is consistent or inconsistent. "
                f"Answer in the format: 'CONSISTENT: [your reasoning]' or 'INCONSISTENT: [your reasoning]'."
            )
            
            if gpt_client is not None:
                try:
                    completion = gpt_client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[{"role": "user", "content": ask_prompt}],
                    )
                    gpt_reply = completion.choices[0].message.content
                except AttributeError:
                    completion = gpt_client.create(
                        model="gpt-4",
                        messages=[{"role": "user", "content": ask_prompt}],
                    )
                    gpt_reply = completion["choices"][0]["message"]["content"]
                
                gpt_reply_lower = gpt_reply.lower()
                if "inconsistent:" in gpt_reply_lower:
                    consistency[object_name] = {
                        "status": "Inconsistent",
                        "reasoning": gpt_reply
                    }
                else:
                    consistency[object_name] = {
                        "status": "Consistent",
                        "reasoning": gpt_reply
                    }
            else:
                consistency[object_name] = {
                    "status": "Consistent",
                    "reasoning": "No GPT client provided - assuming consistent for new object."
                }
            
            # Add new object to global_state (use object_name as key for persistent tracking)
            # Find the next available global_id or use object_name as identifier
            global_state[object_name] = new_obj.copy()
            global_state[object_name]['global_id'] = len(global_state) - 1
    return consistency

def get_object_states_for_clip(video_path, gpt_client=None):
    """
    For a given video clip, extract and describe the state for each detected object.
    Returns a dict: object_id -> object_state_dict
    """
    frame = extract_middle_frame(video_path)
    objects = identify_objects_in_frame(frame)
    object_states = {}
    for obj in objects:
        obj_id = obj['object_id']
        state = generate_object_state(obj, frame, gpt_client=gpt_client)
        obj_state_dict = obj.copy()
        obj_state_dict['object_state'] = state
        object_states[obj_id] = obj_state_dict
    return object_states

def determine_consistency_across_clips(video_clip_paths, prompts_for_clips=None, gpt_client=None):
    """
    Main function implementing the described algorithm.
    Inputs:
        - video_clip_paths: list of file paths of video clips, in step order
        - prompts_for_clips: list of textual prompts for each step/video, or None
        - gpt_client: OpenAI API client or None to use mockups
    Returns:
        - tuple: (final_consistency_dict, accuracy_score)
          - final_consistency_dict: dict keyed by object_name with consistency info for each object
          - accuracy_score: float between 0.0 and 1.0, representing (consistent_objects / total_objects)
    """
    global_state = {}  # Keyed by object_name for persistent tracking
    consistency_report = {}  # Keyed by object_name
    for idx, video_path in enumerate(video_clip_paths):
        prompt_text = (prompts_for_clips[idx] if prompts_for_clips is not None else "")
        current_states = get_object_states_for_clip(video_path, gpt_client=gpt_client)
        if idx == 0:
            # First clip, initialize global_state using object_name as key
            for obj_id, obj_data in current_states.items():
                object_name = obj_data.get('object_name', f'object_{obj_id}')
                global_state[object_name] = obj_data.copy()
                global_state[object_name]['global_id'] = len(global_state) - 1
                consistency_report[object_name] = [{
                    "status": "Consistent",
                    "reasoning": "First clip - initial state."
                }]
        else:
            consistency = compare_states(global_state, current_states, prompt_text, gpt_client=gpt_client)
            for object_name, result in consistency.items():
                if object_name not in consistency_report:
                    consistency_report[object_name] = []
                consistency_report[object_name].append(result)
    
    # Output the final consistency per object with object names and aggregated reasoning
    final_consistency = {}
    for object_name, states in consistency_report.items():
        is_consistent = all(st.get("status") == "Consistent" for st in states)
        obj_data = global_state.get(object_name, {})
        
        # Aggregate all reasoning from all clips
        all_reasonings = [st.get("reasoning", "No reasoning provided.") for st in states]
        aggregated_reasoning = " | ".join([f"Clip {i+1}: {reasoning}" for i, reasoning in enumerate(all_reasonings)])
        
        # Find the first inconsistent clip if any
        inconsistent_clips = [i+1 for i, st in enumerate(states) if st.get("status") == "Inconsistent"]
        if inconsistent_clips:
            main_reasoning = f"Inconsistent in clips: {inconsistent_clips}. " + aggregated_reasoning
        else:
            main_reasoning = f"Consistent across all clips. " + aggregated_reasoning
        
        global_id = obj_data.get('global_id', -1)
        final_consistency[object_name] = {
            "global_id": global_id,
            "object_name": object_name,
            "is_consistent": is_consistent,
            "reasoning": main_reasoning
        }
    
    # Calculate accuracy: number of consistent objects / total number of objects
    total_objects = len(global_state)
    if total_objects == 0:
        accuracy = 0.0
    else:
        consistent_count = sum(1 for obj in final_consistency.values() if obj.get("is_consistent", False))
        accuracy = consistent_count / total_objects
    
    return final_consistency, accuracy


with open("/home/aj38253/vr/data2.json","r") as f:
    data = json.load(f)

temp_df = pd.read_csv("final_common.csv")
final_video_ids = temp_df["video_id"].tolist()

if os.path.exists("final_results.json"):
    with open("final_results.json", "r") as f:
        results = json.load(f)
else:
    results = {}

config_vars = ["enhance_finetune_videos", "enhance_videos", "baseline_videos"]

METRIC_NAME = "main-consistency"

for video_id in tqdm(final_video_ids):
    if video_id not in results:
        results[video_id] = {"enhance_finetune_videos": {}, "enhance_videos": {}, "baseline_videos": {}}
    
    num_steps = len(data[video_id]['steps'])
    text_captions = [data[video_id]['steps'][i]['text'].replace("\n", "").strip() for i in range(num_steps)]
    for config in config_vars:
        if METRIC_NAME in results[video_id][config]:
            continue
        vid_list = []
        for ele in range(num_steps):
            vid_list.append(f"/hdd1/aj38253/vr/{config}/{video_id}/slice_{str(ele)}.mp4")
        
        consistency_dict, accuracy = determine_consistency_across_clips(vid_list, text_captions, client)
        
        results[video_id][config][METRIC_NAME] = float(accuracy)
        with open("final_results.json", "w") as f:
            json.dump(results,f)