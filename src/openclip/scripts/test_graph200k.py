#!/usr/bin/env python3
"""
Script to iterate over Graph200K dataset with DataLoader setup similar to training.

This script demonstrates how to:
1. Set up the Graph200K dataset using the existing Graph200KTripletDataset class
2. Create a DataLoader with appropriate settings
3. Iterate through batches and inspect the data structure
4. Print sample statistics and information
"""

import os
import sys
import argparse
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader

# Add the src directory to Python path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import open_clip
from src.graph200k import Graph200KTripletDataset
from src.data import collate_fn


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Iterate over Graph200K dataset")
    parser.add_argument(
        "--data_dir", 
        type=str, 
        default="/scratch1/users/v.castillo/cache",
        help="Directory where Graph200K dataset cache is stored"
    )
    parser.add_argument(
        "--model_name", 
        type=str, 
        default="ViT-B-32",
        help="Model name for tokenizer and transforms"
    )
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=32,
        help="Batch size for DataLoader"
    )
    parser.add_argument(
        "--num_batches", 
        type=int, 
        default=10,
        help="Number of batches to iterate through (0 for all)"
    )
    parser.add_argument(
        "--split", 
        type=str, 
        nargs='+',
        default=["train", "test"],
        help="Dataset split(s) to use"
    )
    parser.add_argument(
        "--num_workers", 
        type=int, 
        default=4,
        help="Number of worker processes for DataLoader"
    )
    parser.add_argument(
        "--show_samples", 
        action="store_true",
        help="Show sample captions and image info"
    )
    return parser.parse_args()


def setup_model_components(model_name):
    """Set up tokenizer and transforms using open_clip."""
    print(f"Setting up tokenizer and transforms for {model_name}...")
    
    tokenizer = open_clip.get_tokenizer(model_name)
    _, _, transform = open_clip.create_model_and_transforms(
        model_name=model_name,
        pretrained=None,  # We don't need pretrained weights for data iteration
        device="cpu",  # Use CPU for data loading
        precision="fp32"
    )
    
    return tokenizer, transform


def print_sample_info(batch, batch_idx, show_samples=False):
    """Print information about a batch."""
    pos_images, neg_images, pos_captions, neg_captions = batch
    
    print(f"\nBatch {batch_idx}:")
    print(f"  Batch size: {len(pos_images)}")
    print(f"  Positive images shape: {pos_images.shape}")
    print(f"  Negative images shape: {neg_images.shape}")
    print(f"  Positive captions shape: {pos_captions.shape}")
    print(f"  Negative captions shape: {neg_captions.shape}")
    
    if show_samples and len(pos_images) > 0:
        print(f"  Sample positive caption tokens: {pos_captions[0][:10].tolist()}...")
        print(f"  Sample negative caption tokens: {neg_captions[0][:10].tolist()}...")
        print(f"  Image pixel range: [{pos_images[0].min():.3f}, {pos_images[0].max():.3f}]")


def main():
    """Main function to iterate over Graph200K dataset."""
    args = parse_args()
    
    print("Graph200K Dataset Iterator")
    print("=" * 50)
    print(f"Data directory: {args.data_dir}")
    print(f"Model: {args.model_name}")
    print(f"Batch size: {args.batch_size}")
    print(f"Splits: {args.split}")
    print(f"Number of workers: {args.num_workers}")
    
    # Set up tokenizer and transforms
    try:
        tokenizer, transform = setup_model_components(args.model_name)
        print("✓ Successfully set up tokenizer and transforms")
    except Exception as e:
        print(f"✗ Error setting up model components: {e}")
        return
    
    # Create dataset
    try:
        print(f"\nCreating Graph200K dataset...")
        dataset = Graph200KTripletDataset(
            split=args.split,
            data_dir=args.data_dir,
            tokenizer=tokenizer,
            transform=transform
        )
        print(f"✓ Dataset created successfully")
        print(f"  Dataset length: {len(dataset)}")
    except Exception as e:
        print(f"✗ Error creating dataset: {e}")
        return
    
    # Create DataLoader
    try:
        print(f"\nCreating DataLoader...")
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            shuffle=True,
            drop_last=False
        )
        print(f"✓ DataLoader created successfully")
        print(f"  Number of batches: {len(dataloader)}")
    except Exception as e:
        print(f"✗ Error creating DataLoader: {e}")
        return
    
    # Iterate through batches
    print(f"\nIterating through dataset...")
    print("=" * 50)
    
    num_batches_to_process = args.num_batches if args.num_batches > 0 else len(dataloader)
    
    try:
        with tqdm(enumerate(dataloader), total=num_batches_to_process, desc="Processing batches") as pbar:
            for batch_idx, batch in pbar:
                if batch_idx >= num_batches_to_process:
                    break
                
                # Print batch information
                print_sample_info(batch, batch_idx, args.show_samples)
                
                # Update progress bar
                pbar.set_postfix({
                    'batch_size': len(batch[0]),
                    'img_shape': f"{batch[0].shape[2]}x{batch[0].shape[3]}"
                })
        
        print(f"\n✓ Successfully processed {min(num_batches_to_process, len(dataloader))} batches")
        
    except KeyboardInterrupt:
        print(f"\n⚠ Iteration interrupted by user")
    except Exception as e:
        print(f"\n✗ Error during iteration: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
