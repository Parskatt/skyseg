"""Test sky segmentation on a sample image."""
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import imageio.v2 as imageio
from skyseg import load_skyseg_model, segment_sky_mask


def test_segment_sky_mask():
    """Test sky segmentation on sample image with default parameters."""
    # Load model
    print("Loading skyseg model...")
    model = load_skyseg_model()
    # Paths
    repo_root = Path(__file__).parent.parent
    for image_path in repo_root.glob("assets/**/*.jpg"):
        output_dir = repo_root / "tests" / "outputs" / image_path.stem
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Output paths
        mask_output_path = output_dir / "sky_mask.png"
        overlay_output_path = output_dir / "sky_overlay.png"
            
        
        # Run segmentation
        print(f"Segmenting sky in {image_path}...")
        mask = segment_sky_mask(image_path, model)
        
        # Save mask
        print(f"Saving mask to {mask_output_path}...")
        imageio.imwrite(mask_output_path, mask)
        
        # Create overlay visualization: original image with mask overlay
        print(f"Creating overlay visualization...")
        original_image = imageio.imread(image_path)
        
        # Create overlay: show original image with red tint on non-sky regions
        overlay = original_image.copy()
        # Convert mask to boolean (255 = non-sky, 0 = sky)
        non_sky_mask = mask > 127
        # Apply red tint to non-sky regions
        overlay[non_sky_mask] = overlay[non_sky_mask] * 0.6 + np.array([255, 0, 0], dtype=np.uint8) * 0.4
        
        print(f"Saving overlay to {overlay_output_path}...")
        imageio.imwrite(overlay_output_path, overlay)
        
        print("Test completed successfully!")
        print(f"  - Mask saved to: {mask_output_path}")
        print(f"  - Overlay saved to: {overlay_output_path}")
        
        # Basic assertions
        assert mask.shape[:2] == original_image.shape[:2], "Mask shape should match image shape"
        assert mask.dtype == np.uint8, "Mask should be uint8"
        assert mask.min() >= 0 and mask.max() <= 255, "Mask values should be in [0, 255]"


if __name__ == "__main__":
    test_segment_sky_mask()

