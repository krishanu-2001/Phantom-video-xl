"""
Vector Database Creation Script for Object Images
This script creates a Pinecone vector database from identified_objects.json files
and their corresponding images in the _slices folders.
"""

import os
import json
import re
from pathlib import Path
from typing import List, Dict
import hashlib
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

# Configuration
BASE_PATH = "/hdd1/aj38253/vr/videos"
PINECONE_API_KEY = "your-pinecone-api-key-here"  # Replace with your actual API key
PINECONE_INDEX_NAME = "object-images-vdb"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # 384 dimensions
# Alternative models: 'all-mpnet-base-v2' (768 dims, better quality) or 'all-MiniLM-L12-v2' (384 dims)


def collect_objects_and_images(base_path: str = BASE_PATH) -> List[Dict]:
    """
    Collect all objects from identified_objects.json files and match them with images.
    Returns a list of dictionaries with object name, description, and image path.
    """
    items = []
    
    print(f"Scanning directory: {base_path}")
    
    for folder in os.listdir(base_path):
        if folder.endswith("_slices"):
            folder_path = os.path.join(base_path, folder)
            if not os.path.isdir(folder_path):
                continue
                
            for slice_folder in os.listdir(folder_path):
                if slice_folder.startswith("slice"):
                    slice_path = os.path.join(folder_path, slice_folder)
                    json_path = os.path.join(slice_path, "identified_objects.json")
                    
                    if not os.path.exists(json_path):
                        continue
                    
                    try:
                        with open(json_path, "r") as f:
                            json_object = json.load(f)
                        
                        # Create mapping of object names to descriptions
                        exist_objects = {}
                        for obj in json_object.get('objects', []):
                            exist_objects[obj['name']] = {
                                'description': obj.get('description', ''),
                                'category': obj.get('category', ''),
                                'center': obj.get('center', [])
                            }
                        
                        # Create normalized name mapping (remove special chars, lowercase)
                        sname2name = {}
                        for key in exist_objects.keys():
                            normalized = re.sub(r'[^a-zA-Z\s]', '', key).strip().lower()
                            sname2name[normalized] = key
                        
                        # Match PNG images with objects
                        for file in os.listdir(slice_path):
                            if file.endswith(".png"):
                                item_name = file.split(".")[0]
                                normalized_item = re.sub(r'[^a-zA-Z\s]', '', item_name).strip().lower()
                                
                                if normalized_item in sname2name.keys():
                                    actual_name = sname2name[normalized_item]
                                    image_path = os.path.join(slice_path, file)
                                    
                                    items.append({
                                        'name': actual_name,
                                        'description': exist_objects[actual_name]['description'],
                                        'category': exist_objects[actual_name]['category'],
                                        'image_path': image_path,
                                        'slice_folder': slice_folder,
                                        'video_folder': folder
                                    })
                    except Exception as e:
                        print(f"Error processing {json_path}: {e}")
                        continue
    
    return items


def initialize_pinecone(api_key: str, index_name: str, dimension: int = 384):
    """
    Initialize Pinecone connection and create index if it doesn't exist.
    """
    pc = Pinecone(api_key=api_key)
    
    # Check if index exists
    existing_indexes = [idx.name for idx in pc.list_indexes()]
    
    if index_name not in existing_indexes:
        print(f"Creating new index: {index_name}")
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print(f"Index '{index_name}' created successfully!")
    else:
        print(f"Index '{index_name}' already exists")
    
    index = pc.Index(index_name)
    return index


def upload_to_pinecone(items: List[Dict], index, embedding_model, batch_size: int = 100):
    """
    Create embeddings for object names and upload to Pinecone with image paths as metadata.
    """
    vectors_to_upload = []
    
    print(f"\nCreating embeddings and uploading {len(items)} items...")
    
    for i, item in enumerate(items):
        # Create embedding from object name
        # Option: Use description for richer embeddings: f"{item['name']} {item['description']}"
        text_to_embed = item['name']
        embedding = embedding_model.encode(text_to_embed).tolist()
        
        # Create unique ID for this vector
        vector_id = hashlib.md5(item['image_path'].encode()).hexdigest()
        
        # Prepare metadata
        metadata = {
            'name': item['name'],
            'description': item['description'],
            'category': item['category'],
            'image_path': item['image_path'],
            'slice_folder': item['slice_folder'],
            'video_folder': item['video_folder']
        }
        
        vectors_to_upload.append({
            'id': vector_id,
            'values': embedding,
            'metadata': metadata
        })
        
        # Upload in batches
        if len(vectors_to_upload) >= batch_size:
            index.upsert(vectors=vectors_to_upload)
            print(f"Uploaded batch: {i+1}/{len(items)} items")
            vectors_to_upload = []
    
    # Upload remaining vectors
    if vectors_to_upload:
        index.upsert(vectors=vectors_to_upload)
        print(f"Uploaded final batch: {len(items)} items total")
    
    print(f"\n✓ Successfully uploaded {len(items)} vectors to Pinecone!")


def query_objects(query_text: str, index, embedding_model, top_k: int = 10) -> List[Dict]:
    """
    Query the vector database for objects matching the query text.
    Returns a list of results with image paths and metadata.
    """
    # Create embedding for query
    query_embedding = embedding_model.encode(query_text).tolist()
    
    # Query Pinecone
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )
    
    # Format results
    formatted_results = []
    for match in results.matches:
        formatted_results.append({
            'score': match.score,
            'name': match.metadata['name'],
            'description': match.metadata['description'],
            'category': match.metadata['category'],
            'image_path': match.metadata['image_path'],
            'slice_folder': match.metadata['slice_folder'],
            'video_folder': match.metadata['video_folder']
        })
    
    return formatted_results


def get_database_stats(index, items: List[Dict] = None):
    """
    Get statistics about the Pinecone index.
    """
    stats = index.describe_index_stats()
    print("\n" + "="*60)
    print("Pinecone Index Statistics:")
    print("="*60)
    print(f"  Total vectors: {stats.total_vector_count}")
    print(f"  Dimension: {stats.dimension}")
    print(f"  Index fullness: {stats.index_fullness}")
    
    if items:
        unique_objects = set(item['name'] for item in items)
        print(f"\nLocal Data Statistics:")
        print(f"  Total object-image pairs: {len(items)}")
        print(f"  Unique object names: {len(unique_objects)}")
        print(f"\nTop 10 most common objects:")
        from collections import Counter
        object_counts = Counter(item['name'] for item in items)
        for obj_name, count in object_counts.most_common(10):
            print(f"    {obj_name}: {count} images")
    print("="*60)


def main():
    """
    Main function to create and populate the vector database.
    """
    print("="*60)
    print("Vector Database Creation Script")
    print("="*60)
    
    # Step 1: Collect all objects and images
    print("\n[Step 1] Collecting objects and images...")
    all_items = collect_objects_and_images()
    print(f"✓ Found {len(all_items)} object-image pairs")
    
    if not all_items:
        print("No items found! Please check your directory path.")
        return
    
    # Step 2: Initialize embedding model
    print(f"\n[Step 2] Loading embedding model: {EMBEDDING_MODEL_NAME}")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    dimension = embedding_model.get_sentence_embedding_dimension()
    print(f"✓ Model loaded (dimension: {dimension})")
    
    # Step 3: Initialize Pinecone
    print(f"\n[Step 3] Initializing Pinecone...")
    if PINECONE_API_KEY == "your-pinecone-api-key-here":
        print("ERROR: Please set your Pinecone API key in the script!")
        print("Get your API key from: https://app.pinecone.io/")
        return
    
    index = initialize_pinecone(PINECONE_API_KEY, PINECONE_INDEX_NAME, dimension)
    
    # Step 4: Upload to Pinecone
    print(f"\n[Step 4] Uploading to Pinecone...")
    upload_to_pinecone(all_items, index, embedding_model)
    
    # Step 5: Get statistics
    get_database_stats(index, all_items)
    
    # Step 6: Example queries
    print("\n[Step 5] Testing queries...")
    test_queries = ["person", "stove", "bowl"]
    for query in test_queries:
        results = query_objects(query, index, embedding_model, top_k=3)
        if results:
            print(f"\nQuery: '{query}' - Found {len(results)} results")
            for i, result in enumerate(results[:3], 1):
                print(f"  {i}. {result['name']} (score: {result['score']:.4f})")
                print(f"     Image: {result['image_path']}")
    
    print("\n" + "="*60)
    print("Vector database creation complete!")
    print("="*60)
    print("\nYou can now query the database using:")
    print("  results = query_objects('your_query', index, embedding_model, top_k=10)")


if __name__ == "__main__":
    main()


