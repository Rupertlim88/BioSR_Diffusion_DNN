"""
Short visualization script that imports from main.py.
Run this to visualize forward diffusion without running the full training code.
"""

from main import (
    device,
    Diffusion,
    load_dataset,
    visualize_pre_training,
    create_unet
)

# Configuration
num_train_images = 2500
noise_steps = 201
beta_start = 0.0001
beta_end = 0.02
time_steps_range = (9, 201, 20)

# Load dataset (only need training dataset for visualization)
train_dataset, _ = load_dataset(num_train_images)

# Create diffusion model for visualization
diffusion = Diffusion(noise_steps=noise_steps, beta_start=beta_start, beta_end=beta_end, device=device)

# Create U-Net model
unet = create_unet()

# Run visualization
print("\nGenerating visualizations...")
visualize_pre_training(train_dataset, diffusion, device, time_steps_range, position_encoding_dim=256)
print("\nVisualization complete!")

