import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import gradio as gr

# ==========================================
# 1. ZERO-DCE ARCHITECTURE & ALGORITHM
# ==========================================
class DCENet(nn.Module):
    def __init__(self):
        super(DCENet, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(3, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 32, 3, 1, 1)
        self.conv3 = nn.Conv2d(32, 32, 3, 1, 1)
        self.conv4 = nn.Conv2d(32, 32, 3, 1, 1)
        self.conv5 = nn.Conv2d(64, 32, 3, 1, 1)
        self.conv6 = nn.Conv2d(64, 32, 3, 1, 1)
        self.conv7 = nn.Conv2d(64, 24, 3, 1, 1)

    def forward(self, x):
        # Full-resolution Zero-DCE++ trick: estimate curves smoothly, apply at full native resolution
        _, _, H, W = x.shape
        x_down = F.interpolate(x, size=(256, 256), mode='bilinear', align_corners=False)
        
        x1 = self.relu(self.conv1(x_down))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(x2))
        x4 = self.relu(self.conv4(x3))
        x5 = self.relu(self.conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.conv6(torch.cat([x2, x5], 1)))
        x_r_low = torch.tanh(self.conv7(torch.cat([x1, x6], 1)))
        
        # Upsample the 24 curve parameter maps to the exact original photo resolution
        x_r = F.interpolate(x_r_low, size=(H, W), mode='bilinear', align_corners=False)
        
        # Iterative Light-Enhancement Curve Algorithm (8 iterations)
        enhanced = x
        for i in range(8):
            alpha = x_r[:, i*3:(i+1)*3, :, :]
            enhanced = enhanced + alpha * enhanced * (1 - enhanced)
            
        return torch.clamp(enhanced, 0.0, 1.0), x_r

# ==========================================
# 2. HARDWARE & WEIGHTS INITIALIZATION
# ==========================================
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = DCENet().to(device)

# Automatically load the perfected FiveK weights (or fallback to baseline)
weights_path = 'zero_dce_fivek_perfected.pth' if os.path.exists('zero_dce_fivek_perfected.pth') else 'zero_dce_baseline.pth'
model.load_state_dict(torch.load(weights_path, map_location=device))
model.eval()
print(f"Loaded weights from '{weights_path}' on device: {device}")

# ==========================================
# 3. UPLOAD & ENHANCEMENT PIPELINE
# ==========================================
def enhance_uploaded_photo(input_pil_image):
    if input_pil_image is None:
        return None, None, "Please upload an image."
    
    # Ensure RGB format
    img_rgb = input_pil_image.convert('RGB')
    orig_w, orig_h = img_rgb.size
    
    # Convert to Tensor [1, 3, H, W]
    to_tensor = transforms.ToTensor()
    input_tensor = to_tensor(img_rgb).unsqueeze(0).to(device)
    
    # Run trained model & curve algorithm
    with torch.no_grad():
        enhanced_tensor, curve_maps = model(input_tensor)
        
    # Convert enhanced tensor back to PIL Image
    to_pil = transforms.ToPILImage()
    enhanced_pil = to_pil(enhanced_tensor.squeeze(0).cpu())
    
    # Visualize the average learned illumination curve map
    mean_curve = torch.mean(torch.abs(curve_maps), dim=1, keepdim=True)
    mean_curve_norm = (mean_curve - mean_curve.min()) / (mean_curve.max() - mean_curve.min() + 1e-8)
    curve_vis_pil = to_pil(mean_curve_norm.squeeze(0).cpu())
    
    # Save a copy automatically to disk
    os.makedirs('custom_uploads_output', exist_ok=True)
    save_path = os.path.join('custom_uploads_output', 'latest_enhanced.png')
    enhanced_pil.save(save_path)
    
    # Calculate brightness gain stats
    orig_brightness = np.mean(np.array(img_rgb)) / 255.0 * 100
    enh_brightness = np.mean(np.array(enhanced_pil)) / 255.0 * 100
    stats_text = (
        f"Model Weights: {weights_path}\n"
        f"Native Resolution Preserved: {orig_w} x {orig_h} px\n"
        f"Original Mean Brightness: {orig_brightness:.1f}%\n"
        f"Enhanced Mean Brightness: {enh_brightness:.1f}%\n"
        f"Saved to: {save_path}"
    )
    
    return enhanced_pil, curve_vis_pil, stats_text

# ==========================================
# 4. LAUNCH WEB UI
# ==========================================
with gr.Blocks(title="Low-Light Image Enhancer (Model 1: Zero-DCE)") as demo:
    gr.Markdown("## Low-Light Image Enhancement — Perfected Zero-DCE (MIT-Adobe FiveK)")
    gr.Markdown("Upload any dark/low-light photo below. The trained CNN predicts 24 pixel-wise curve maps and applies 8 iterative quadratic transformations at full resolution.")
    
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="1. Upload Low-Light Photo")
            run_btn = gr.Button("Enhance Photo", variant="primary")
        with gr.Column():
            output_img = gr.Image(type="pil", label="2. Enhanced Output Photo")
            
    with gr.Row():
        curve_img = gr.Image(type="pil", label="3. Predicted Illumination Curve Map (Alpha)")
        stats_box = gr.Textbox(label="Enhancement Diagnostics", lines=5)
        
    run_btn.click(
        fn=enhance_uploaded_photo,
        inputs=input_img,
        outputs=[output_img, curve_img, stats_box]
    )

if __name__ == '__main__':
    demo.launch()