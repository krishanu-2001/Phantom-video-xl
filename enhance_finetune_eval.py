import pandas as pd
import os
import argparse
import json
from openai import OpenAI
import numpy as np
import json
from pydantic import BaseModel
import ast
import faiss
from sentence_transformers import SentenceTransformer, util
from PIL import Image

parser = argparse.ArgumentParser()

parser.add_argument(
    "--eval_file",
    type=str,
    default="filt_split_0.csv",
)
parser.add_argument(
    "--gpu",
    type=str,
    default="0",
)

args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

def rewrite_step_with_objects(curr_text, curr_objects, prev_texts):
    formatted_objects = ""
    for idx,object in enumerate(curr_objects):
        formatted_objects += str(idx+1) + " ---> " + object + "\n"
    formatted_objects = formatted_objects.strip()

    formatted_steps = ""
    for idx,step in enumerate(prev_texts):
        formatted_objects += str(idx+1) + " ---> " + step + "\n"
    formatted_steps = formatted_steps.strip()
    
    user_prompt = enhance_prompt

    user_prompt = user_prompt.replace("{current_step_description}",str(curr_text)).replace("{objects}",str(formatted_objects)).replace("{previous_steps}",str(formatted_steps))
    
    response = client.responses.create(
        model="gpt-5-mini",
        instructions=enhance_system_prompt,
        input=user_prompt,
        reasoning={"effort": "low"},
    )
    try:
        try:
            ans = json.load(response.output_text)
            fin_ans = ans["enhanced_step"]
            return fin_ans
        except:
            ans = ast.literal_eval(response.output_text)
            fin_ans = ans["enhanced_step"]
            return fin_ans
    except:
        return curr_text    

def query_from_index(query_texts, model, index, object_list_df):
    query_emb = model.encode(query_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True)
    final_image_paths = []
    for q_emb in query_emb:
        D, I = index.search(q_emb[None,:], 1)
        retrieved_idx = I[0][0]
        final_image_paths.append(object_list_df['object_image_path'][retrieved_idx])
    return final_image_paths
    

def generate_new_objects(curr_text, prev_texts, prev_objects, index, df, model):
    current_step_description = curr_text
    previous_step_and_object_descriptions = {}
    for idx,(text,objects) in enumerate(zip(prev_texts,prev_objects)):
        object_dict = {}
        for oid,ele in enumerate(objects):
            object_dict[f"object_{oid}"] = ele
        previous_step_and_object_descriptions[f"step_{idx}"] = {"step_description": text, "recognized_objects": object_dict}

    step2objects = {}
    for idx,(text,objects) in enumerate(zip(prev_texts,prev_objects)):
        step2objects[idx] = []
        for oid,ele in enumerate(objects):
            step2objects[idx].append(ele)
   
    user_message = object_retrieval_prompt

    
    user_message = user_message.replace("{current_step_description}",str(current_step_description)).replace("{previous_step_and_object_descriptions}",str(previous_step_and_object_descriptions))
    
    response = client.responses.parse(
    model="gpt-5-mini",
    input=[
        {"role": "system", "content": object_retrieval_system_prompt},
        {
            "role": "user",
            "content": user_message,
        },
    ],
    text_format=RecognizedObjects,
    )

    event = response.output_parsed

    try:
        final_objects = event.objectlist[:4]
        final_desc = []
        for ele in final_objects:
            if ele.step_id!="" and ele.step_id!="":
                final_desc.append(step2objects[ele.step_id][ele.object_id])
            else:
                final_desc.append(ele.object_description)
    except:
        final_desc = []
    
    new_text = rewrite_step_with_objects(curr_text,final_desc,prev_texts)
    if len(final_desc) == 0:
        final_desc.append(new_text)
    final_image_paths = query_from_index(final_desc, model, index, df)
    return {"text": new_text, "objects": final_desc, "object_paths": final_image_paths}



class Object(BaseModel):
    object_description: str
    step_id: str
    object_id: str
    reasoning: str

class RecognizedObjects(BaseModel):
    objectlist: list[Object]


client = OpenAI(api_key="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")

object_retrieval_system_prompt = """You are an expert at analyzing instructional cooking recipes and analyzing what are the entities and objects that would be involved in it"""

object_retrieval_prompt =  """I am trying to identify what could be the possible objects that can occur in the video demonstration of a particular step of an instructional cooking recipe 
that remains consistent in physical attributes (form, shape, size, color etc) across frames of the video. For example, a bowl of carrots is not very likely to remain consistent in shape and form in the future since it will probably be cut and used for cooking, but a pan or stove is likely to remain consistent in shape and form.
You are given the text description of a step in the instructional recipe. You are also given the textual descriptions of all previous steps of the recipe, as well as the previously recognized 'conistent objects' for each of them. Given this information, analyze the current step to recognize what could be the possible objects that would be used in the step, and return concise textual descriptions of at most 4 of the most likely objects.
These objects can either be ones already recognized one or more of the previous steps, or new objects that would be used for the first time in the current step. If it is a already recognized object, you should return the step id and object id of it in addition to the textual description (which should be same as that of the already recognized object). If it is a new object, return empty string for step id and object id. Your output should be a list of dictionaries, which should also include reasoning for each object included.

CURRENT_STEP_DESCRIPTION : {current_step_description}
PREVIOUS_STEP_AND_OBJECT_DESCRIPTIONS : {previous_step_and_object_descriptions}
"""

enhance_system_prompt = """You are an expert at analyzing instructional cooking recipes and analyzing what are the entities and objects that would be involved in it, and enhancing instructional steps"""

enhance_prompt =  """ You are given a step in a instruction cooking recipe. You are also given a list of object/entities that would be present in a cooking video for that instructional step, as well as previous steps in the recipe that came before this. Enhance/Rewrite the current step
so as to include brief details about the objects in the step description, and make it more contextualized with respect to the. Do not make the step too elaborate or long. Keep it concise and crisp without missing important details,objects, and context (This enhanced step will be given to a video diffusion model to generate a video of this recipe step). For example, for current step - "flip the omelete", and objects "black and shiny pan with wooden handle" and "glass stove which is blue in color", and one previous step 'crack the eggs in the pan', the enhanced step 
could be "flip the omelete on the black pan, which is placed on the blue glass stove.". Your output should be in json format, which should also contain your reasoning for the answer.

STEP_DESCRIPTION : {current_step_description}
OBJECTS : {objects}
PREVIOUS STEPS : {previous_steps}

OUTPUT_FORMAT : {"enhanced_step": "...", "reasoning": "..."}
"""

index = faiss.read_index("/hdd1/aj38253/vr/videos/object_revamp_index.faiss")

df = pd.read_csv("/hdd1/aj38253/vr/videos/object_revamplist.csv")

model = SentenceTransformer('clip-ViT-B-32')
model.to("cuda")


eval_df = pd.read_csv(args.eval_file)
with open("/home/aj38253/vr/data2.json","r") as f:
    data = json.load(f)

video_ids = eval_df["video_id"].tolist()

os.makedirs("/hdd1/aj38253/vr/enhance_finetune_videos/",exist_ok=True)

for video_id in video_ids:
    for ele in os.listdir(f"/hdd1/aj38253/vr/videos/{video_id}_slices"):
        os.makedirs(f"/hdd1/aj38253/vr/enhance_finetune_videos/{video_id}",exist_ok=True)
        prev_texts = []
        prev_objects = []
        all_ans = []
        if ele.startswith("slice"):
            
            
            slice_id = ele.strip().split("_")[-1]
            save_file = f"/hdd1/aj38253/vr/enhance_finetune_videos/{video_id}/slice_{slice_id}.mp4"
            if os.path.exists(save_file):
                continue
            prompt = data[video_id]['steps'][int(slice_id)]['text']
            ans = generate_new_objects(prompt, prev_texts, prev_objects, index, df, model)
            all_ans.append(ans)
            prev_texts.append(ans['text'])
            prev_objects.append(ans['object_paths'])
            n_prompt = ans['text']
            obj_paths = ""
            for ele in ans['object_paths']:
                obj_paths += ele + ","
            obj_paths = obj_paths.strip(",")

            if os.path.exists(save_file):
                continue
            
            command = f"""python generate_finetune.py --task s2v-1.3B --size 832*480 --ckpt_dir /hdd1/aj/Wan2.1-T2V-1.3B --phantom_ckpt /hdd1/aj/Phantom-Wan-Models/Phantom-Wan-1.3B.pth  --prompt \"{prompt}\" --base_seed 42 --ref_image \"{obj_paths}\" --save_file \"{save_file}\" --use_lora True"""
            os.system(command)
        
    if not os.path.exists(f"/hdd1/aj38253/vr/enhance_finetune_videos/{video_id}/gpt_generations.json"):
        with open(f"/hdd1/aj38253/vr/enhance_finetune_videos/{video_id}/gpt_generations.json","w") as f:
            json.dump(all_ans,f)



