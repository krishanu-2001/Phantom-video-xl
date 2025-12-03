"""
Query Script for Object Images Vector Database
This script allows you to query the Pinecone vector database for objects and display results.
"""

import os
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
from matplotlib import gridspec

# Configuration
PINECONE_API_KEY = "your-pinecone-api-key-here"  # Replace with your actual API key
PINECONE_INDEX_NAME = "object-images-vdb"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def initialize_pinecone(api_key: str, index_name: str):
    """Initialize Pinecone connection."""
    pc = Pinecone(api_key=api_key)
    index = pc.Index(index_name)
    return index


def query_objects(query_text: str, index, embedding_model, top_k: int = 10) -> list:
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


def display_query_results(query_text: str, index, embedding_model, top_k: int = 5, show_images: bool = True):
    """
    Query the database and display results with images in a grid.
    """
    results = query_objects(query_text, index, embedding_model, top_k=top_k)
    
    if not results:
        print(f"No results found for query: '{query_text}'")
        return results
    
    print(f"\n{'='*80}")
    print(f"Query: '{query_text}' - Found {len(results)} results")
    print(f"{'='*80}\n")
    
    if show_images:
        # Create a grid to display images
        n_results = len(results)
        cols = min(3, n_results)
        rows = (n_results + cols - 1) // cols
        
        fig = plt.figure(figsize=(15, 5 * rows))
        gs = gridspec.GridSpec(rows, cols, figure=fig)
        
        for idx, result in enumerate(results):
            row = idx // cols
            col = idx % cols
            ax = fig.add_subplot(gs[row, col])
            
            # Load and display image
            if os.path.exists(result['image_path']):
                img = plt.imread(result['image_path'])
                ax.imshow(img)
                ax.axis('off')
                ax.set_title(f"{result['name']}\n(Score: {result['score']:.3f})", 
                            fontsize=10, fontweight='bold')
            else:
                ax.text(0.5, 0.5, f"Image not found:\n{result['image_path']}", 
                       ha='center', va='center', fontsize=8)
                ax.axis('off')
        
        plt.tight_layout()
        plt.show()
    
    # Print detailed information
    print("\nDetailed Results:")
    print("-" * 80)
    for i, result in enumerate(results, 1):
        print(f"\n{i}. Name: {result['name']}")
        print(f"   Description: {result['description']}")
        print(f"   Category: {result['category']}")
        print(f"   Similarity Score: {result['score']:.4f}")
        print(f"   Image Path: {result['image_path']}")
        print(f"   Video: {result['video_folder']} / {result['slice_folder']}")
    
    return results


def interactive_query(index, embedding_model):
    """
    Interactive query interface.
    """
    print("\n" + "="*80)
    print("Interactive Query Interface")
    print("="*80)
    print("Enter object names to search for (or 'quit' to exit)")
    print("Examples: 'person', 'stove', 'bowl', 'rolling-pin'")
    print("="*80 + "\n")
    
    while True:
        query = input("Enter query (or 'quit'): ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not query:
            continue
        
        try:
            top_k = input("Number of results (default 5): ").strip()
            top_k = int(top_k) if top_k else 5
            
            display_query_results(query, index, embedding_model, top_k=top_k)
        except Exception as e:
            print(f"Error: {e}")


def main():
    """Main function."""
    print("="*80)
    print("Vector Database Query Script")
    print("="*80)
    
    # Initialize
    if PINECONE_API_KEY == "your-pinecone-api-key-here":
        print("\nERROR: Please set your Pinecone API key in the script!")
        print("Get your API key from: https://app.pinecone.io/")
        return
    
    print("\n[1] Loading embedding model...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    print(f"✓ Model loaded")
    
    print("\n[2] Connecting to Pinecone...")
    index = initialize_pinecone(PINECONE_API_KEY, PINECONE_INDEX_NAME)
    print(f"✓ Connected to index: {PINECONE_INDEX_NAME}")
    
    # Get stats
    stats = index.describe_index_stats()
    print(f"  Total vectors in index: {stats.total_vector_count}")
    
    # Run interactive query
    interactive_query(index, embedding_model)


if __name__ == "__main__":
    main()


