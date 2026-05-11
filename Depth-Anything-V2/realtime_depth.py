import cv2
import torch
import numpy as np
import time

from PIL import Image
from diffusers import AutoPipelineForImage2Image
from depth_anything_v2.dpt import DepthAnythingV2

# =========================================================
# PERFORMANCE
# =========================================================

torch.set_num_threads(1)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

print("Using device:", DEVICE)

# =========================================================
# DEPTH MODEL
# =========================================================

model_configs = {
    'vits': {
        'encoder': 'vits',
        'features': 64,
        'out_channels': [48, 96, 192, 384]
    }
}

print("Loading Depth Model...")

depth_model = DepthAnythingV2(**model_configs['vits'])

depth_model.load_state_dict(
    torch.load(
        'checkpoints/depth_anything_v2_vits.pth',
        map_location='cpu'
    )
)

depth_model = depth_model.to(DEVICE).eval()

print("Depth model loaded")

# =========================================================
# SD TURBO
# =========================================================

print("Loading Local SD Turbo...")

pipe = AutoPipelineForImage2Image.from_pretrained(
    "./models/sd-turbo",
    torch_dtype=torch.float32, # float16 is unstable on some MPS versions for img2img
    local_files_only=True
)

pipe = pipe.to(DEVICE)

# Attention slicing is still good for memory
pipe.enable_attention_slicing()

print("Local SD Turbo loaded")

# =========================================================
# CAMERA
# =========================================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 180)
cap.set(cv2.CAP_PROP_FPS, 15)

# =========================================================
# WINDOWS
# =========================================================

cv2.namedWindow("Depth", cv2.WINDOW_NORMAL)
cv2.namedWindow("Warped 3D", cv2.WINDOW_NORMAL)

# =========================================================
# SAFE TRANSFORMER RESOLUTION
# divisible by 14
# =========================================================

WIDTH = 336
HEIGHT = 196

DISPLAY_WIDTH = 1008
DISPLAY_HEIGHT = 588

# =========================================================
# GLOBALS
# =========================================================

last_depth = None

camera_x = 0
camera_y = 0

enhance_every = 60
frame_index = 0

# Pre-calculate coordinate grids for vectorized warping
grid_x, grid_y = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
grid_x = grid_x.astype(np.float32)
grid_y = grid_y.astype(np.float32)

last_enhanced = None

# =========================================================
# MOUSE CAMERA CONTROL
# =========================================================

def mouse_callback(event, x, y, flags, param):

    global camera_x, camera_y

    camera_x = (x - DISPLAY_WIDTH / 2) / (DISPLAY_WIDTH / 2)
    camera_y = (y - DISPLAY_HEIGHT / 2) / (DISPLAY_HEIGHT / 2)

cv2.setMouseCallback("Warped 3D", mouse_callback)

# =========================================================
# MAIN LOOP
# =========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera failed")
        break

    frame_index += 1

    # =====================================================
    # RESIZE INPUT
    # =====================================================

    frame = cv2.resize(frame, (WIDTH, HEIGHT))

    original_frame = frame.copy()

    # =====================================================
    # PREPROCESS
    # =====================================================

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    frame_rgb = frame_rgb.astype(np.float32) / 255.0

    frame_rgb = np.transpose(frame_rgb, (2, 0, 1))

    tensor = torch.from_numpy(frame_rgb).unsqueeze(0)

    tensor = tensor.to(DEVICE)

    # =====================================================
    # DEPTH INFERENCE
    # =====================================================

    start = time.time()

    with torch.inference_mode(): # Faster than no_grad

        depth = depth_model(tensor)

        depth = torch.nn.functional.interpolate(
            depth[:, None],
            (HEIGHT, WIDTH),
            mode="bilinear",
            align_corners=False
        )[0, 0]

    depth = depth.detach().cpu().numpy()

    # =====================================================
    # NORMALIZE DEPTH
    # =====================================================

    depth = (depth - depth.min()) / (
        depth.max() - depth.min() + 1e-6
    )

    depth = (depth * 255).astype(np.uint8)

    # =====================================================
    # TEMPORAL SMOOTHING
    # =====================================================

    if last_depth is not None:

        depth = cv2.addWeighted(
            depth,
            0.7,
            last_depth,
            0.3,
            0
        )

    last_depth = depth

    # =====================================================
    # VECTORIZED DEPTH WARP (Optimized for M1)
    # =====================================================

    shift_amount = 35

    displacement = (
        depth.astype(np.float32) / 255.0
    ) * shift_amount

    # Vectorized mapping calculation
    map_x = grid_x + displacement * camera_x
    map_y = grid_y + displacement * camera_y

    # Using remap is significantly faster than Python loops
    warped = cv2.remap(
        original_frame,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )

    # =====================================================
    # HOLE FILLING
    # =====================================================

    mask = (
        warped.sum(axis=2) == 0
    ).astype(np.uint8) * 255

    warped = cv2.inpaint(
        warped,
        mask,
        3,
        cv2.INPAINT_TELEA
    )

    # =====================================================
    # SD TURBO ENHANCEMENT
    # =====================================================

    if frame_index % enhance_every == 0:

        try:

            # ==========================================
            # UPSCALE BEFORE SD TURBO
            # ==========================================

            # Use the warped image (which contains the 3D structure)
            # Increase strength for more "reimagining"
            sd_input = cv2.resize(
                warped,
                (512, 512),
                interpolation=cv2.INTER_LINEAR
            )

            pil_img = Image.fromarray(
                cv2.cvtColor(sd_input, cv2.COLOR_BGR2RGB)
            )

            # Reimagining the scene with higher strength and depth awareness
            enhanced = pipe(
                prompt="a cinematic high-quality masterpiece, reimagined scene, ultra realistic, detailed textures",
                image=pil_img,
                strength=0.5, # Increased for more reimagining
                num_inference_steps=2, # 2 steps often better for reimagining on MPS
                guidance_scale=0.0
            ).images[0]

            # Convert back and resize to display dimensions to "fit the window"
            warped = cv2.cvtColor(
                np.array(enhanced),
                cv2.COLOR_RGB2BGR
            )

            last_enhanced = cv2.resize(
                warped,
                (WIDTH, HEIGHT),
                interpolation=cv2.INTER_LINEAR
            )
            
            warped = last_enhanced.copy()

            # Clear MPS cache
            if DEVICE == "mps":
                torch.mps.empty_cache()

        except Exception as e:

            print("SD Turbo Error:", e)

            if last_enhanced is not None:
                warped = last_enhanced.copy()

    else:

        if last_enhanced is not None:
            warped = last_enhanced.copy()

    # =====================================================
    # FPS
    # =====================================================

    end = time.time()

    fps = 1 / (end - start)

    cv2.putText(
        depth,
        f"FPS: {fps:.1f}",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        255,
        1
    )

    # =====================================================
    # UPSCALE DISPLAY
    # =====================================================

    display_depth = cv2.resize(
        depth,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT),
        interpolation=cv2.INTER_NEAREST
    )

    display_warped = cv2.resize(
        warped,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT),
        interpolation=cv2.INTER_LINEAR
    )

    # =====================================================
    # SHOW WINDOWS
    # =====================================================

    cv2.imshow("Depth", display_depth)

    cv2.imshow("Warped 3D", display_warped)

    # =====================================================
    # EXIT
    # =====================================================

    key = cv2.waitKey(1)

    if key == 27:
        break

# =========================================================
# CLEANUP
# =========================================================

cap.release()
cv2.destroyAllWindows()