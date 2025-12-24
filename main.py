import os
import re
import torch
import tifffile
from torchvision import transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import deeplay as dl
import time
from datetime import timedelta, datetime
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure as MS_SSIM
from torchmetrics.image import StructuralSimilarityIndexMeasure as SSIM
from torchmetrics.image import PeakSignalNoiseRatio as PSNR
from torchmetrics import MeanAbsoluteError as MAE
import seaborn as sns
import argparse
import shutil


if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")

#Defining my two classes

class BioSRDataset(torch.utils.data.Dataset):
    """Dataset class for loading the BioSR dataset"""

    def __init__(self, low_res_dir, high_res_dir, transform=None):
        """Initialize dataset"""
        self.low_res_dir = low_res_dir
        self.high_res_dir = high_res_dir
        self.transform = transform

        # Filter for .tif files and validate they are readable TIFF files
        self.filename_list = []
        for filename in os.listdir(self.low_res_dir):
            if filename.endswith(".tif"):
                # Validate that the file is a readable TIFF
                file_path = os.path.join(self.low_res_dir, filename)
                try:
                    # Quick validation: try to open the file
                    with open(file_path, 'rb') as f:
                        header = f.read(4)
                        # Check for valid TIFF headers: 'II' (little-endian) or 'MM' (big-endian)
                        if header[:2] in [b'II', b'MM']:
                            self.filename_list.append(filename)
                        else:
                            print(f"Warning: Skipping invalid TIFF file: {filename}")
                except Exception as e:
                    print(f"Warning: Skipping file {filename} due to error: {e}")
            
    def __len__(self):
        """return the number of image pairs"""            
        return len(self.filename_list)

    def __getitem__(self, index):
        """Get next low-resolution--high-resolution image pair"""
        low_res_path = os.path.join(self.low_res_dir, self.filename_list[index])
        low_resolution_image = tifffile.imread(low_res_path)
        high_res_path = os.path.join(self.high_res_dir, self.filename_list[index])
        high_resolution_image = tifffile.imread(high_res_path)

        if self.transform:
            low_resolution_image = self.transform(low_resolution_image)
            high_resolution_image = self.transform(high_resolution_image)

        return low_resolution_image, high_resolution_image

class Diffusion:
    """Denoising diffusion probabilistic model (DDPM)."""

    def __init__(self, noise_steps=500, beta_start=1e-4, beta_end=0.02, device=device):
        """Initialize the diffusion model."""
        img_size=128
        self.noise_steps = noise_steps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.device = device
        self.img_size = img_size


        self.beta = self.prepare_noise_schedule().to(self.device)
        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

    def prepare_noise_schedule(self):
        """Prepare the noise schedule"""
        return torch.linspace(self.beta_start, self.beta_end, self.noise_steps)

    def forward_diffusion(self, xO, t):
        """Implement the forward diffusion process."""
        sqrt_alpha_bar = torch.sqrt(self.alpha_bar[t])[:, None, None, None]
        sqrt_one_minus_alpha_bar = \
            torch.sqrt(1 - self.alpha_bar[t])[:, None, None, None]
        noise = torch.rand_like(xO)

        return sqrt_alpha_bar * xO + sqrt_one_minus_alpha_bar * noise, noise     

    def reverse_diffusion(self, model, n_images, n_channels, position_encoding_dim, position_encoding_function, save_time_steps=None, input_image=None):
        """Reverse diffusion process"""
        with torch.no_grad():
            x = torch.randn((n_images, n_channels, self.img_size, self.img_size))
            x = x.to(self.device)

            denoised_images = []
            if save_time_steps is None:
                save_time_steps = []
            
            # Use only noise_steps/10 for faster inference
            inference_steps = max(1, self.noise_steps // 10)
            # Create evenly spaced step indices in reverse order (high to low)
            step_indices = torch.linspace(self.noise_steps - 1, 0, inference_steps).long().tolist()
            
            for i in tqdm(step_indices, desc="U-Net inference", total=inference_steps):
                t = (torch.ones(n_images) * i).long()
                t_pos_enc = position_encoding_function(
                    t.unsqueeze(1), position_encoding_dim
                ).to(self.device)

                predicted_noise = model(
                    torch.cat((input_image.to(self.device), x), dim=1),
                    t_pos_enc,
                )

                alpha = self.alpha[t][:, None, None, None]
                alpha_bar = self.alpha_bar[t][:, None, None, None]

                if i > 0:
                    noise = torch.randn_like(x)
                else:
                    noise = torch.zeros_like(x)
                x = (1 / torch.sqrt(alpha) * (x - ((1 - alpha) / torch.sqrt(1 - alpha_bar)) * predicted_noise) + torch.sqrt(1 - alpha) * noise)

                if i in save_time_steps:
                    denoised_images.append(x)
            
            if len(denoised_images) > 0:
                denoised_images = torch.stack(denoised_images)
                denoised_images = denoised_images.swapaxes(0, 1)
            else:
                # If no time steps were saved, return the final image
                denoised_images = x.unsqueeze(0)
            return denoised_images

def positional_encoding(t, enc_dim):
    """Encode position information with a sinusoid"""
    inv_freq = 1.0 / (10000 ** (torch.arange(0, enc_dim, 2).float() / enc_dim)).to(t.device)
    pos_enc_a = torch.sin(t.repeat(1, enc_dim // 2) * inv_freq)
    pos_enc_b = torch.cos(t.repeat(1, enc_dim // 2) * inv_freq)
    pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
    return pos_enc

def prepare_data(input_image, target_image, device=device, noise_steps=500, diffusion=None, position_encoding_dim=256):
    """Prepare data"""
    batch_size = input_image.shape[0]

    input_image = input_image.to(device)
    target_image = target_image.to(device)

    t = torch.randint(low=0, high=noise_steps, size=(batch_size,)).to(device)

    x_t, noise = diffusion.forward_diffusion(target_image, t)
    x_t = torch.cat((input_image, x_t), dim=1)

    t = positional_encoding(t.unsqueeze(1), position_encoding_dim)

    return x_t.to(device), t.to(device), noise.to(device)


def load_dataset(num_train_images=30000, num_test_images=200, dataset_root="biosr_dataset"):
    """Load and prepare the BioSR dataset (both training and test)
    
    Parameters
    ----------
    num_train_images : int, default=2500
        Number of training images to use. If None, uses all available.
    num_test_images : int, optional
        Number of test images to use. If None, uses all available.
    dataset_root : str, default="biosr_dataset"
        Root directory of the dataset
    """
    # Check if dataset exists, clone if needed
    if not os.path.exists(dataset_root):
        os.system(f"git clone https://github.com/DeepTrackAI/{dataset_root}")
    
    # Create transform
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    
    # Load datasets
    root = os.path.join(dataset_root, "BioSR", "Microtubules")
    train_dataset_full = BioSRDataset(
        low_res_dir=os.path.join(root, "training_gt"),
        high_res_dir=os.path.join(root, "training_wf"),
        transform=transform
    )
    test_dataset_full = BioSRDataset(
        low_res_dir=os.path.join(root, "test_wf", "level_09"),
        high_res_dir=os.path.join(root, "test_gt"),
        transform=transform
    )
    
    # Limit training to num_train_images
    train_indices = list(range(min(num_train_images, len(train_dataset_full))))
    train_dataset = Subset(train_dataset_full, train_indices)
    
    # Limit test to num_test_images if specified
    if num_test_images is not None:
        test_indices = list(range(min(num_test_images, len(test_dataset_full))))
        test_dataset = Subset(test_dataset_full, test_indices)
    else:
        test_dataset = test_dataset_full
    
    print(f"Loaded {len(train_dataset)} training images out of {len(train_dataset_full)} total")
    print(f"Loaded {len(test_dataset)} test images out of {len(test_dataset_full)} total")
    
    return train_dataset, test_dataset


def visualize_pre_training(train_dataset, diffusion, device, time_steps_range=(9, 201, 20), position_encoding_dim=256):
    """Visualize pre-training components: positional encodings, image pairs, and forward diffusion progression"""
    
    # Generate positional encodings (for row 3)
    pos_encs = []
    for i in range(0, 100):
        t = torch.tensor([i])
        pos_enc = positional_encoding(t, position_encoding_dim)
        pos_encs.append(pos_enc.squeeze())
    pos_encs = torch.stack(pos_encs)
    
    # Get random image pair
    low_res_image_ex, high_res_image_ex = train_dataset[np.random.randint(0, len(train_dataset))]

    # Generate forward diffusion progression
    time_steps = torch.arange(time_steps_range[0], time_steps_range[1], time_steps_range[2]).int()

    noisy_images = []
    for i in range(len(time_steps)):
        noisy_image, noise = diffusion.forward_diffusion(
            xO=high_res_image_ex[None, ...].to(device),
            t=torch.tensor([time_steps[i]]).to(device)
        )
        noisy_images.append(noisy_image)

    # Create single figure with 3 rows, centered layout
    max_cols = max(2, len(time_steps))
    fig, axes = plt.subplots(3, max_cols, figsize=(max_cols * 1.5, 9))
    fig.suptitle("Pre-Training Visualization", fontsize=14, fontweight='bold')

    # Row 1: Original image pair (centered)
    row1_start_col = (max_cols - 2) // 2
    axes[0, row1_start_col].imshow(low_res_image_ex.permute(1, 2, 0), cmap="gray")
    axes[0, row1_start_col].set_title("Low-resolution image", fontsize=10)
    axes[0, row1_start_col].axis("off")

    axes[0, row1_start_col + 1].imshow(high_res_image_ex.permute(1, 2, 0), cmap="gray")
    axes[0, row1_start_col + 1].set_title("High-resolution image", fontsize=10)
    axes[0, row1_start_col + 1].axis("off")

    # Hide unused subplots in row 1
    for col in range(max_cols):
        if col < row1_start_col or col > row1_start_col + 1:
            axes[0, col].axis("off")

    # Row 2: Forward diffusion progression (centered)
    row2_start_col = (max_cols - len(time_steps)) // 2
    for i in range(len(time_steps)):
        col_idx = row2_start_col + i
        axes[1, col_idx].imshow(noisy_images[i].cpu().numpy().squeeze(), cmap="gray")
        axes[1, col_idx].set_title(f"t = {time_steps[i]}", fontsize=10)
        axes[1, col_idx].axis("off")

    # Hide unused subplots in row 2
    for col in range(max_cols):
        if col < row2_start_col or col >= row2_start_col + len(time_steps):
            axes[1, col].axis("off")

    # Row 3: Positional encoding heatmap (spanning full width)
    # Hide all subplots in row 3 except the one we'll use
    for col in range(max_cols):
        axes[2, col].axis("off")
    
    # Use the center subplot in row 3 for the positional encoding heatmap
    main_pos_ax = axes[2, max_cols//2]
    main_pos_ax.imshow(pos_encs.cpu().numpy(), cmap="Blues", aspect='auto')
    main_pos_ax.set_xlabel("Encoding dimension", fontsize=10)
    main_pos_ax.set_ylabel("time step (t)", fontsize=10)
    main_pos_ax.set_title("Sinusoidal position encodings", fontsize=10)
    
    # Expand the positional encoding subplot to span more columns for better visibility
    if max_cols > 1:
        pos = main_pos_ax.get_position()
        # Expand horizontally to span more columns
        new_pos = [pos.x0 - 0.15, pos.y0, pos.width + 0.3, pos.height]
        main_pos_ax.set_position(new_pos)

    plt.tight_layout()
    plt.show()


def visualize_unet_performance(n_images, generated_images, test_input_images, 
                                test_target_images, train_loss, metrics):
    """
    Visualize UNet performance by displaying image comparisons, training loss, and metrics.
    
    Parameters
    ----------
    n_images : int
        Number of images to display
    generated_images : torch.Tensor
        Generated images from reverse diffusion
    test_input_images : torch.Tensor
        Input test images (low-resolution)
    test_target_images : torch.Tensor
        Target test images (high-resolution ground truth)
    train_loss : list
        List of training losses per epoch
    metrics : dict
        Dictionary containing metric results per epoch:
        - 'mae': List of MAE values
        - 'ms_ssim': List of MS-SSIM values
        - 'ssim': List of SSIM values
        - 'psnr': List of PSNR values
        - 'nrmse': List of NRMSE values
    """
    # Create all figures first
    fig = plt.figure(figsize=(5, 8))

    for i in range(n_images):
        image_diff_trajectory = generated_images[i]

        low_res_image = test_input_images[i]
        generated_high_res_image = image_diff_trajectory[-1]
        target_high_res_image = test_target_images[i]

        plt.subplot(n_images, 3, i * 3 + 1)
        plt.title("Input")
        plt.imshow(low_res_image.permute(1, 2, 0).cpu().numpy(), cmap="gray")
        plt.axis("off")

        plt.subplot(n_images, 3, i * 3 + 2)
        plt.title("Output")
        plt.imshow(generated_high_res_image.permute(1, 2, 0).cpu().numpy(), cmap="gray")
        plt.axis("off")

        plt.subplot(n_images, 3, i * 3 + 3)
        plt.title("Target")
        plt.imshow(target_high_res_image.permute(1, 2, 0).cpu().numpy(), cmap="gray")
        plt.axis("off")
    
    # Plot training loss and metrics after each epoch
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(train_loss, "g-o", label="Training loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    palette = sns.color_palette("Dark2")
    
    fig2, ax = plt.subplots(1, 3, figsize=(19,5))
    ax[0].plot(metrics['mae'], color=palette[0], marker="o", label="MAE")
    ax[0].plot(metrics['nrmse'], color=palette[1], marker="o", label="NRMSE")
    ax[0].set_xlabel("Epochs")
    ax[0].set_ylabel("MAE / NRMSE")
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)
    
    ax[1].plot(metrics['ms_ssim'], color=palette[3], marker="o", label="MS-SSIM")
    ax[1].plot(metrics['ssim'], color=palette[4], marker="o", label="SSIM")
    ax[1].set_xlabel("Epochs")
    ax[1].set_ylabel("MS-SSIM / SSIM")
    ax[1].legend()
    ax[1].grid(True, alpha=0.3)
    
    ax[2].plot(metrics['psnr'], color=palette[5], marker="o", label="PSNR")
    ax[2].set_xlabel("Epochs")
    ax[2].set_ylabel("PSNR")
    ax[2].legend()
    ax[2].grid(True, alpha=0.3)
    
    # Show all figures simultaneously
    try:
        # Explicitly show the figures we want to keep open
        fig1.show()
        fig2.show()
        plt.pause(0.1)  # Small pause to allow all figures to render
    except KeyboardInterrupt:
        pass
    finally:
        # Only close the image comparison figure, keep training loss and metrics plots open
        plt.close(fig)
        # fig1 (training loss) and fig2 (metrics) remain open for viewing


def create_unet(position_encoding_dim=256, device=device, **kwargs):
    """
    Create and configure a U-Net model for diffusion.
    
    Parameters
    ----------
    position_encoding_dim : int, default=256
        Dimension for positional encoding
    device : torch.device, default=global device
        Target device for the model
    **kwargs : dict
        Optional parameters to override default U-Net configuration
        (in_channels, channels, base_channels, channel_attention, out_channels)
    
    Returns
    -------
    torch.nn.Module
        Fully configured U-Net model ready for use
    """
    # Default U-Net configuration
    unet_config = {
        'in_channels': 2,
        'channels': [32, 64, 128],
        'base_channels': [256, 256],
        'channel_attention': [False, False, False],
        'out_channels': 1,
        'position_embedding_dim': position_encoding_dim
    }
    
    # Override with any provided kwargs
    unet_config.update(kwargs)
    
    # Create the U-Net
    unet = dl.AttentionUNet(**unet_config)
    
    # Build and move to device
    unet.build()
    unet.to(device)
    
    return unet


def train_batch(unet, input_images, target_images, optimizer, criterion, 
                device, noise_steps, diffusion, position_encoding_dim,
                batch_idx, num_batches, print_every=1):
    """
    Train the U-Net model on a single batch.
    
    Parameters
    ----------
    unet : torch.nn.Module
        The U-Net model to train
    input_images : torch.Tensor
        Low-resolution input images batch
    target_images : torch.Tensor
        High-resolution target images batch
    optimizer : torch.optim.Optimizer
        Optimizer for updating model weights
    criterion : torch.nn.Module
        Loss function (MSE)
    device : torch.device
        Target device for computation
    noise_steps : int
        Number of diffusion steps
    diffusion : Diffusion
        Diffusion model instance
    position_encoding_dim : int
        Dimension for positional encoding
    batch_idx : int
        Current batch index (for printing)
    num_batches : int
        Total number of batches (for printing)
    print_every : int, default=1
        Print progress every N batches
    
    Returns
    -------
    float
        Loss value for this batch
    """
    # Prepare data (forward diffusion, concatenate)
    x_t, t, noise = prepare_data(input_images, target_images, device=device, 
                                 noise_steps=noise_steps, diffusion=diffusion, 
                                 position_encoding_dim=position_encoding_dim)
    
    # Forward pass through U-Net
    outputs = unet(x_t, t=t)
    
    # Clear gradients
    optimizer.zero_grad()
    
    # Compute loss
    loss = criterion(outputs, noise)
    
    # Backpropagation
    loss.backward()
    
    # Update weights
    optimizer.step()
    
    # Print progress if needed
    if batch_idx % print_every == 1:
        print(f"Batch {batch_idx + 1}/{num_batches}: "
              + f"Train loss: {loss.item():.4f}")
    
    # Return loss value
    return loss.item()


def find_latest_checkpoint(checkpoint_dir="checkpoints"):
    """
    Find the most recent checkpoint based on rewrite_count (primary) and epoch (secondary).
    
    Parameters
    ----------
    checkpoint_dir : str, default="checkpoints"
        Directory containing checkpoint files
    
    Returns
    -------
    str or None
        Path to the most recent checkpoint file, or None if no checkpoints found
    """
    if not os.path.exists(checkpoint_dir):
        return None
    
    # Pattern to match checkpoint filenames: unet_epoch_{epoch}_rewrite_{rewrite_count}.pth
    pattern = re.compile(r'unet_epoch_(\d+)_rewrite_(\d+)\.pth')
    
    checkpoints = []
    for file in os.listdir(checkpoint_dir):
        match = pattern.match(file)
        if match:
            epoch = int(match.group(1))
            rewrite_count = int(match.group(2))
            filepath = os.path.join(checkpoint_dir, file)
            checkpoints.append((rewrite_count, epoch, filepath))
    
    if not checkpoints:
        return None
    
    # Sort by rewrite_count (descending, primary), then epoch (descending, secondary)
    checkpoints.sort(key=lambda x: (x[0], x[1]), reverse=True)
    
    return checkpoints[0][2]  # Return path of most recent checkpoint


def load_checkpoint(checkpoint_path, unet, optimizer=None):
    """
    Load a checkpoint and restore model (and optionally optimizer) state.
    
    Parameters
    ----------
    checkpoint_path : str
        Path to the checkpoint file
    unet : torch.nn.Module
        The U-Net model to load weights into
    optimizer : torch.optim.Optimizer, optional
        The optimizer to load state into (if provided)
    
    Returns
    -------
    dict
        Dictionary containing:
        - 'epoch': epoch number
        - 'loss': loss value
        - 'rewrite_count': rewrite counter value
        - Other checkpoint metadata
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Restore model state
    unet.load_state_dict(checkpoint['model_state_dict'])
    
    # Restore optimizer state if provided and available
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return {
        'epoch': checkpoint.get('epoch', 0),
        'loss': checkpoint.get('loss', 0.0),
        'rewrite_count': checkpoint.get('rewrite_count', 0),
    }


def save_checkpoint(unet, optimizer, epoch, loss, checkpoint_dir="checkpoints", 
                    save_optimizer=True, filename=None):
    """
    Save model checkpoint including weights, optimizer state, epoch, and loss.
    Checkpoint filename includes epoch and rewrite counter: unet_epoch_{epoch}_rewrite_{rewrite_count}.pth
    
    Parameters
    ----------
    unet : torch.nn.Module
        The U-Net model to save
    optimizer : torch.optim.Optimizer
        The optimizer (for full checkpoint)
    epoch : int
        Current epoch number
    loss : float
        Current loss value
    checkpoint_dir : str, default="checkpoints"
        Directory to save checkpoints
    save_optimizer : bool, default=True
        Whether to save optimizer state (full checkpoint)
    filename : str, optional
        Custom filename for the checkpoint. If None, uses default naming with rewrite counter.
    
    Returns
    -------
    str
        Path to the saved checkpoint file
    """
    # Create checkpoint directory if it doesn't exist
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Determine rewrite counter if using default naming
    rewrite_count = 0
    if filename is None:
        # Scan existing checkpoints to find highest rewrite count for this epoch
        pattern = re.compile(r'unet_epoch_(\d+)_rewrite_(\d+)\.pth')
        if os.path.exists(checkpoint_dir):
            for file in os.listdir(checkpoint_dir):
                match = pattern.match(file)
                if match:
                    file_epoch = int(match.group(1))
                    file_rewrite = int(match.group(2))
                    if file_epoch == epoch:
                        rewrite_count = max(rewrite_count, file_rewrite + 1)
    
    # Build checkpoint dictionary
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': unet.state_dict(),
        'loss': loss,
        'rewrite_count': rewrite_count,
    }
    
    # Add optimizer state if requested
    if save_optimizer:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    # Save checkpoint
    if filename is None:
        checkpoint_path = os.path.join(checkpoint_dir, f'unet_epoch_{epoch}_rewrite_{rewrite_count}.pth')
    else:
        checkpoint_path = os.path.join(checkpoint_dir, filename)
    torch.save(checkpoint, checkpoint_path)
    
    print(f"Checkpoint saved: {checkpoint_path}")
    
    # Delete old checkpoints with the same epoch but lower rewrite_count
    if filename is None and rewrite_count > 0:
        pattern = re.compile(r'unet_epoch_(\d+)_rewrite_(\d+)\.pth')
        if os.path.exists(checkpoint_dir):
            for file in os.listdir(checkpoint_dir):
                match = pattern.match(file)
                if match:
                    file_epoch = int(match.group(1))
                    file_rewrite = int(match.group(2))
                    # Delete if same epoch but lower rewrite count
                    if file_epoch == epoch and file_rewrite < rewrite_count:
                        old_checkpoint_path = os.path.join(checkpoint_dir, file)
                        try:
                            os.remove(old_checkpoint_path)
                            print(f"Deleted old checkpoint: {old_checkpoint_path}")
                        except OSError as e:
                            print(f"Warning: Failed to delete old checkpoint {old_checkpoint_path}: {e}")
    
    return checkpoint_path


def save_metrics(metrics_dict, metrics_file="metrics.pth"):
    """
    Save metrics dictionary to disk using torch.save format.
    
    Parameters
    ----------
    metrics_dict : dict
        Dictionary containing metric lists:
        {'mae': [...], 'ms_ssim': [...], 'ssim': [...], 'psnr': [...], 'nrmse': [...], 'train_loss': [...]}
    metrics_file : str, default="metrics.pth"
        Path to the metrics file
    """
    torch.save(metrics_dict, metrics_file)
    print(f"Metrics saved: {metrics_file}")


def load_metrics(metrics_file="metrics.pth"):
    """
    Load metrics dictionary from disk.
    
    Parameters
    ----------
    metrics_file : str, default="metrics.pth"
        Path to the metrics file
    
    Returns
    -------
    dict
        Dictionary containing metric lists (may include 'train_loss'), or empty dict if file doesn't exist
    """
    if os.path.exists(metrics_file):
        metrics = torch.load(metrics_file, map_location=device)
        print(f"Metrics loaded from: {metrics_file}")
        return metrics
    else:
        return {}


def reset_application_memory(archive_base="archive"):
    """
    Reset application memory by archiving checkpoints and metrics to a timestamped folder.
    
    Parameters
    ----------
    archive_base : str, default="archive"
        Base name for archive folders
    
    Returns
    -------
    str
        Path to the created archive folder
    """
    # Create timestamped archive folder
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    archive_folder = f"{archive_base}_{timestamp}"
    os.makedirs(archive_folder, exist_ok=True)
    
    # Move checkpoints folder if it exists
    if os.path.exists("checkpoints") and os.path.isdir("checkpoints"):
        archive_checkpoints = os.path.join(archive_folder, "checkpoints")
        shutil.move("checkpoints", archive_checkpoints)
        print(f"Moved checkpoints/ to {archive_checkpoints}")
    
    # Move metrics file if it exists
    if os.path.exists("metrics.pth"):
        archive_metrics = os.path.join(archive_folder, "metrics.pth")
        shutil.move("metrics.pth", archive_metrics)
        print(f"Moved metrics.pth to {archive_metrics}")
    # Note: metrics.pth will be automatically created when save_metrics() is first called
    
    # Create fresh empty checkpoints directory
    os.makedirs("checkpoints", exist_ok=True)
    
    print(f"Application memory reset. Archive created at: {archive_folder}")
    return archive_folder


if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Train U-Net diffusion model")
    parser.add_argument("--reset", action="store_true", 
                       help="Reset application memory by archiving checkpoints and metrics")
    args = parser.parse_args()
    
    # Handle reset flag
    if args.reset:
        reset_application_memory()
        print("Reset complete. Exiting.")
        exit(0)
    
    num_train_images = 30000
    num_test_images = 200  # Set to a number (e.g., 100) to limit test images, or None to use all
    batch_size = 200

    # Load datasets
    train_dataset, test_dataset = load_dataset(num_train_images, num_test_images=num_test_images)


    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    diffusion_viz = Diffusion(noise_steps=201, beta_start=0.0001, beta_end=0.02)

    position_encoding_dim = 256

    unet = create_unet(position_encoding_dim=position_encoding_dim)
    print(unet)

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(unet.parameters(), lr=1e-4)
    noise_steps = 500
    diffusion = Diffusion(
        noise_steps=noise_steps,
        beta_start=1e-6,
        beta_end=0.01
    )


    #Initializing metrics
    ms_ssim_metric = MS_SSIM(data_range=2.0, kernel_size=7, betas=(0.0448, 0.2856, 0.3001)).to(device)
    ssim_measure = SSIM(data_range=2.0).to(device)
    psnr_measure = PSNR(data_range=2.0).to(device)
    mae_measure = MAE().to(device)

    #Lists to store results - load from disk if available
    loaded_metrics = load_metrics("metrics.pth")
    if loaded_metrics:
        mae_results = loaded_metrics.get('mae', [])
        ms_ssim_results = loaded_metrics.get('ms_ssim', [])
        ssim_results = loaded_metrics.get('ssim', [])
        psnr_results = loaded_metrics.get('psnr', [])
        nrmse_results = loaded_metrics.get('nrmse', [])
        print(f"Loaded {len(mae_results)} previous metric entries")
    else:
        mae_results = []
        ms_ssim_results = []
        ssim_results = []
        psnr_results = []
        nrmse_results = []
        print("Starting with empty metrics (no previous data found)")

    #Unet Training and Evaluation
    epochs = 20
    train_loss = []
    
    # Checkpoint directory (will be created by save_checkpoint if needed)
    checkpoint_dir = "checkpoints"
    
    # Try to load the most recent checkpoint
    latest_checkpoint_path = find_latest_checkpoint(checkpoint_dir=checkpoint_dir)
    start_epoch = 0
    
    if latest_checkpoint_path is not None:
        print(f"\nFound checkpoint: {latest_checkpoint_path}")
        checkpoint_info = load_checkpoint(latest_checkpoint_path, unet, optimizer)
        start_epoch = checkpoint_info['epoch'] + 1
        print(f"Resuming training from epoch {start_epoch} (loaded epoch {checkpoint_info['epoch']}, "
              f"rewrite_count {checkpoint_info['rewrite_count']}, loss {checkpoint_info['loss']:.4f})")
    else:
        print("\nNo checkpoint found. Starting training from scratch.")

    for epoch in range(start_epoch, epochs):
        start_time = time.time()
        num_batches = len(train_loader)
        print("\n" + f"Epoch {epoch + 1}/{epochs}" + "\n" + "_" * 10)

        #Training the U-Net
        unet.train()
        running_loss = 0.0
        for batch_idx, (input_images, target_images) in enumerate(tqdm(train_loader, desc=f"Training epoch {epoch + 1}/{epochs}", total=num_batches), start=0):
            loss = train_batch(unet, input_images, target_images, optimizer, criterion,
                              device, noise_steps, diffusion, position_encoding_dim,
                              batch_idx, num_batches, print_every=1)
            running_loss += loss
        
        train_loss.append(running_loss / num_batches)
        end_time = time.time()

        print("-" * 10 + "\n" + f"Epoch {epoch + 1}/{epochs}: "
                + f"Train loss: {train_loss[-1]:.4f}, "
                + f"Time taken: {timedelta(seconds=end_time - start_time)}")
        
        # Save checkpoint after each epoch
        save_checkpoint(unet, optimizer, epoch, train_loss[-1], checkpoint_dir=checkpoint_dir)


        #Evaluating the U-Net
        unet.eval()
        n_images = 4

        running_mae = 0.0
        running_ms_ssim = 0.0
        running_ssim = 0.0
        running_psnr = 0.0
        running_nrmse = 0.0

        for batch_idx, (test_input_images, test_target_images) in enumerate(test_loader):
            num_batches = len(test_loader)
            test_input_images = test_input_images.to(device)
            test_target_images = test_target_images.to(device)
            
            generated_images = diffusion.reverse_diffusion (
                model=unet,
                n_images=test_input_images.shape[0],
                n_channels=1,
                position_encoding_function=positional_encoding,
                position_encoding_dim=position_encoding_dim,
                input_image=test_input_images,
                save_time_steps=[0]
            )
            
            generated_images_reshaped = generated_images.swapaxes(0,1)[0]

            #Calculating the metrics for each batch
            batch_mae = mae_measure(generated_images_reshaped, test_target_images)
            batch_ms_ssim = ms_ssim_metric(generated_images_reshaped, test_target_images)
            batch_ssim = ssim_measure(generated_images_reshaped, test_target_images)
            batch_psnr = psnr_measure(generated_images_reshaped, test_target_images)
            batch_nrmse = torch.sqrt(
                torch.mean((generated_images_reshaped - test_target_images) ** 2)
            ) / (test_target_images.max() - test_target_images.min())

            #"Accumulating the metrics
            running_mae += batch_mae.item()
            running_ms_ssim += batch_ms_ssim.item()
            running_ssim += batch_ssim.item()
            running_psnr += batch_psnr.item()
            running_nrmse += batch_nrmse.item()

        #Storing the mean and metric values per epoch to the empty lists
        mae_results.append(running_mae / num_batches)
        ms_ssim_results.append(running_ms_ssim / num_batches)
        ssim_results.append(running_ssim / num_batches)
        psnr_results.append(running_psnr / num_batches)
        nrmse_results.append(running_nrmse / num_batches)

        # Build metrics dictionary and save to disk
        metrics = {
            'mae': mae_results,
            'ms_ssim': ms_ssim_results,
            'ssim': ssim_results,
            'psnr': psnr_results,
            'nrmse': nrmse_results,
            'train_loss': train_loss
        }
        save_metrics(metrics, "metrics.pth")

        # Visualize UNet performance
        visualize_unet_performance(n_images, generated_images, test_input_images,
                                    test_target_images, train_loss, metrics)
    
    # Save final model after all epochs
    save_checkpoint(unet, optimizer, epochs-1, train_loss[-1], 
                    checkpoint_dir=checkpoint_dir, filename='unet_final.pth')

    # Visualization
    visualize_pre_training(train_dataset, diffusion_viz, device, position_encoding_dim=position_encoding_dim)
