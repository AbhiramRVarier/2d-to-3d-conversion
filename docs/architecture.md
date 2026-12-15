# Architecture — Stages 1–4

Stages 1–3 remain as previously documented: strict RGB input, 224x224 preprocessing to float32 NCHW in [-1,1], and a six-block VGG-like encoder retaining blocks 3–6.

## Stage 4: random initial point cloud
Interface:
- RandomPointCloudGenerator(num_points=250, seed=None, depth_range=(1.0,2.0)).generate(image_size=224, camera_intrinsics=None) -> torch.Tensor
- generate_random_point_cloud(...) -> same output using a fresh generator.

Output: CPU float32 tensor [N,3], XYZ coordinates in camera coordinates, positive depth.

Paper-confirmed (Nguyen et al., 2024, Section IV-A.1):
- At every training iteration, initialize a random point cloud so that, under fixed camera intrinsics, its projection covers the whole image plane.
- Use 250 points for the default PCDNetv2-URG upsampling variant; 2,000 points are used for variants without point-cloud upsampling.

Explicit project assumptions because the paper does not give the sampling formula or numeric camera values:
- Sample projected pixel coordinates uniformly over the full image rectangle.
- Sample positive depth uniformly from [1.0,2.0] by default; configurable.
- Unproject (u,v,z) through a pinhole camera matrix.
- If intrinsics are omitted, assume fx=fy=max(H,W), with the principal point at image center. Supply the actual fixed camera matrix when known.
- A configurable seed provides reproducibility.

This is an engineering interpretation, not a claim that the paper specifies this exact distribution or depth range. Stage 4 ends at XYZ initialization; projection onto feature maps and point-specific feature extraction are later modules.
