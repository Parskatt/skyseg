from tqdm import tqdm
import argparse
from onnxruntime import SessionOptions, InferenceSession  # type: ignore
import numpy as np
import torch
import imageio.v2 as imageio
import requests
from requests.exceptions import RequestException
import cv2
import copy
import os
from pathlib import Path
from typing import Union


def load_skyseg_model(
    model_path: Union[str, Path, None] = None,
    num_threads: int = 16
) -> InferenceSession:
    """
    Load the sky segmentation ONNX model.
    
    Args:
        model_path: Path to the ONNX model file. If None, looks for "skyseg.onnx" in current directory.
                   If file doesn't exist, downloads it from Hugging Face.
        num_threads: Number of threads for ONNX runtime. Default 16.
    
    Returns:
        InferenceSession: Loaded ONNX runtime session
    """
    if model_path is None:
        model_path = Path("skyseg.onnx")
    else:
        model_path = Path(model_path)
    
    if not model_path.exists():
        print(f"Model not found at {model_path}. Downloading...")
        _download_file_from_url(
            "https://huggingface.co/JianyuanWang/skyseg/resolve/main/skyseg.onnx",
            str(model_path)
        )
    
    sess_options = SessionOptions()
    sess_options.intra_op_num_threads = num_threads
    return InferenceSession(str(model_path), sess_options=sess_options)


def segment_sky_mask(
    image_path: Union[str, Path],
    model: InferenceSession,
    refine: bool = True,
    device: Union[str, None] = None,
    sky_prior_threshold: float = 0.25,
    min_sky_pixels: int = 100_000,
    color_threshold: float = 32.0,
    dilation_kernel_size: int = 3,
    dilation_iterations: int = 9,
    model_input_size: tuple[int, int] = (320, 320),
    num_minimal: int = 8_000,
    num_eval: int = 16_000,
) -> np.ndarray:
    """
    Segment sky from an image using the sky segmentation model.
    
    Args:
        image_path: Path to input image
        model: ONNX runtime session with loaded skyseg model (from load_skyseg_model)
        refine: If True, applies advanced refinement using sky color modeling. Default True.
        device: PyTorch device ("cuda" or "cpu"). If None, auto-detects.
        sky_prior_threshold: Threshold for initial sky detection (0-1). Default 0.25.
        min_sky_pixels: Minimum number of sky pixels required to apply refinement. Default 100000.
        color_threshold: Threshold for color matching in refinement. Default 32.0.
        dilation_kernel_size: Size of dilation kernel for morphological operations. Default 3.
        dilation_iterations: Number of dilation iterations. Default 9.
        model_input_size: Input size for ONNX model (width, height). Default (320, 320).
        num_minimal: Number of minimal sets for RANSAC in sky modeling. Default 8000.
        num_eval: Number of evaluation points for RANSAC. Default 16000.
    
    Returns:
        np.ndarray: Binary mask where 255 indicates non-sky regions, 0 indicates sky
                   (COLMAP format: non-sky = 255, sky = 0)
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Get initial sky mask from ONNX model
    sky_mask_prior = _segment_sky_prior(image_path, model, model_input_size)
    is_sky_prior = sky_mask_prior > sky_prior_threshold * 255
    
    if not refine:
        # Return simple mask: invert so 255 = non-sky, 0 = sky
        not_sky_mask = 255 - sky_mask_prior
        return not_sky_mask.astype(np.uint8)
    
    # Advanced refinement using sky color modeling
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    im = torch.tensor(np.array(imageio.imread(image_path))).to(device)
    H, W, C = im.shape
    
    if is_sky_prior.sum() > min_sky_pixels:
        rgb_top = im[is_sky_prior]
        xy = torch.stack(
            torch.meshgrid(torch.arange(W), torch.arange(H), indexing='xy'),
            dim=-1
        ).to(device).float()
        xy_top = xy[is_sky_prior]
        best_theta = _model_sky(
            xy_top.reshape(-1, 2),
            rgb_top.reshape(-1, 3).float(),
            color_threshold,
            num_minimal=num_minimal,
            num_eval=num_eval,
        )
        X = _to_feats(xy.reshape(-1, 2))
        preds_3_HW = torch.einsum("np, cp", X, best_theta)
        preds_H_W_3 = preds_3_HW.reshape(3, H, W).permute(1, 2, 0)
        mask = (
            (preds_H_W_3 - im).square().sum(dim=-1)
            .le(color_threshold**2).int().mul(255)
            .reshape(H, W).cpu().numpy().astype(np.uint8)
        )
        dilated_sky_prior = cv2.dilate(
            src=is_sky_prior.astype(np.uint8) * 255,
            kernel=cv2.getStructuringElement(cv2.MORPH_RECT, ksize=(dilation_kernel_size, dilation_kernel_size)),
            iterations=dilation_iterations
        )
        sky_posterior = 255 * ((mask > 0) * (dilated_sky_prior > 0)).astype(np.uint8)
        not_sky_posterior = 255 - sky_posterior  # invert as COLMAP wants it the other way...
    else:
        not_sky_posterior = 255 * np.ones((H, W)).astype(np.uint8)
    
    return not_sky_posterior


def _segment_sky_prior(
    image_path: Union[str, Path],
    onnx_session: InferenceSession,
    input_size: tuple[int, int] = (320, 320)
) -> np.ndarray:
    """
    Segments sky from an image using an ONNX model (prior step).
    Thanks for the great model provided by https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing

    Args:
        image_path: Path to input image
        onnx_session: ONNX runtime session with loaded model
        input_size: Input size for ONNX model (width, height)

    Returns:
        np.ndarray: Initial segmentation mask
    """
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    result_map = _run_skyseg(onnx_session, list(input_size), image)
    # resize the result_map to the original image size
    result_map_original = cv2.resize(result_map, (image.shape[1], image.shape[0]))
    return result_map_original


def _run_skyseg(onnx_session: InferenceSession, input_size: list, image: np.ndarray) -> np.ndarray:
    """
    Runs sky segmentation inference using ONNX model.

    Args:
        onnx_session: ONNX runtime session
        input_size: Target size for model input (width, height)
        image: Input image in BGR format

    Returns:
        np.ndarray: Segmentation mask
    """
    # Pre process: Resize, BGR->RGB, Transpose, PyTorch standardization, float32 cast
    temp_image = copy.deepcopy(image)
    resize_image = cv2.resize(temp_image, dsize=(input_size[0], input_size[1]))
    x = cv2.cvtColor(resize_image, cv2.COLOR_BGR2RGB)
    x = np.array(x, dtype=np.float32)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    x = (x / 255 - mean) / std
    x = x.transpose(2, 0, 1)
    x = x.reshape(-1, 3, input_size[0], input_size[1]).astype("float32")

    # Inference
    input_name = onnx_session.get_inputs()[0].name
    output_name = onnx_session.get_outputs()[0].name
    onnx_result = onnx_session.run([output_name], {input_name: x})

    # Post process
    onnx_result = np.array(onnx_result).squeeze()
    min_value = 0.0  # np.min(onnx_result)
    max_value = 1.0  # np.max(onnx_result)
    onnx_result = (onnx_result - min_value) / (max_value - min_value)
    onnx_result *= 255
    onnx_result = onnx_result.astype("uint8")

    return onnx_result


def _download_file_from_url(url: str, filename: str) -> None:
    """Downloads a file from a Hugging Face model repo, handling redirects."""
    try:
        # Get the redirect URL
        response = requests.get(url, allow_redirects=False)
        response.raise_for_status()  # Raise HTTPError for bad requests (4xx or 5xx)

        if response.status_code == 302:  # Expecting a redirect
            redirect_url = response.headers["Location"]
            response = requests.get(redirect_url, stream=True)
            response.raise_for_status()
        else:
            print(f"Unexpected status code: {response.status_code}")
            return

        # os.makedirs(os.path.dirname(filename), exist_ok=True)
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        with open(filename, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Downloaded {filename} successfully.")

    except RequestException as e:
        print(f"Error downloading file: {e}")
        raise


def _to_feats(xy: torch.Tensor) -> torch.Tensor:
    """Convert xy coordinates to feature vectors with bias term."""
    return torch.cat(
        (
            xy,
            torch.ones_like(xy[..., :1]),
        ),
        dim=-1,
    )


def _model_sky(
    xy: torch.Tensor,
    rgb: torch.Tensor,
    thr: float,
    num_minimal: int = 8_000,
    num_eval: int = 16_000,
) -> torch.Tensor:
    """
    Model sky color using robust linear regression.
    
    Args:
        xy: Pixel coordinates (N, 2)
        rgb: RGB values (N, 3)
        thr: Threshold for robust estimation
        num_minimal: Number of minimal sets for RANSAC
        num_eval: Number of evaluation points
    
    Returns:
        torch.Tensor: Best model parameters (3, 3) for RGB channels
    """
    # x input, y target, estimate ax+b = y robustly
    minimal_size = 3
    minimal_set = torch.multinomial(
        torch.ones_like(xy[..., 0]),
        num_samples=min(num_minimal * minimal_size, len(xy)),
        replacement=False
    )
    xy_minimal = xy[minimal_set].reshape(num_minimal, minimal_size, 2)
    rgb_minimal = rgb[minimal_set].reshape(num_minimal, minimal_size, 3).permute(2, 0, 1)

    X = _to_feats(xy_minimal)  # num_minimal, minimal_size, minimal_size
    reg = torch.eye(minimal_size)[None].to(X)
    X_reg = (X + 1e-6 * reg)
    X_reg_inv = torch.linalg.inv(X_reg)
    theta: torch.Tensor = X_reg_inv[None] @ rgb_minimal[..., None]  # rgb x num_minimal x num_params x 1
    eval_set = torch.multinomial(
        torch.ones_like(xy[..., 0]),
        num_samples=num_eval,
        replacement=False
    )
    xy_eval = xy[eval_set]  # num_eval x 2
    rgb_eval = rgb[eval_set].permute(1, 0)  # rgb x num_eval
    X_eval = _to_feats(xy_eval)  # n_eval x num_params
    r = torch.einsum("cmp, ep -> cem", theta[..., 0], X_eval) - rgb_eval[..., None]  # rgb x num_eval x num_minimal
    scores = (thr**2 - r.square().sum(dim=0).clamp(0.0, thr**2))  # num_eval x num_minimal
    tot_scores = scores.sum(dim=0)  # num_minimal
    assert tot_scores.amax() > 0.
    best_ind = tot_scores.argmax()
    best_theta = theta[:, best_ind, :, 0]  # type: ignore
    return best_theta


def _scene_name_to_scene_info_path(scene_name: str) -> str:
    """Convert scene name to scene info file path."""
    return scene_name.replace("/", "_") + ".npy"


def main():
    """CLI entry point for batch processing scenes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", type=Path, default="data/megadepth_v2")
    parser.add_argument("--scene", "-s", type=str, required=True)
    parser.add_argument("--model_path", type=Path, default="skyseg.onnx")
    args = parser.parse_args()

    root_path = args.root_path
    scene_info_root = root_path / "prep_scene_info"
    scene_info_rel_path = _scene_name_to_scene_info_path(args.scene)
    scene_info_path = scene_info_root / scene_info_rel_path

    scene_info = np.load(scene_info_path, allow_pickle=True).item()
    images = scene_info["image_paths"]

    # Load model
    skyseg_session = load_skyseg_model(args.model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for i, (img_id, img_path) in enumerate(tqdm(images.items())):
        mask_filepath = (root_path / img_path).as_posix().replace("images", "sky_masks") + ".png"
        if Path(mask_filepath).exists():
            continue
        image_filepath = root_path / img_path
        
        # Use public API
        not_sky_posterior = segment_sky_mask(image_filepath, skyseg_session, refine=True, device=device)
        imageio.imwrite(mask_filepath, not_sky_posterior)


if __name__ == "__main__":
    main()
