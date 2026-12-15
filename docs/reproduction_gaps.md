# Reproduction Gaps

## Stage 1
- The 2024 paper's Section III-A and Figure 2 describe the image encoder, not image file decoding or a public image input API.
- Exact accepted image file modes, color conversion policy, data container, resizing, normalization, and tensor layout are not specified there.
- Stage 1 therefore defines a strict engineering boundary: RGB only, HWC uint8, [0,255], no implicit conversion, no size changes.
- This contract is a documented implementation choice, not a claim about the authors' complete training preprocessing.

## Stage 2
- The inspected PCDNet reference implementation at ywcmaike/pcdnet, dataset/custom_shapenet.py, applies torchvision Resize([224, 224]) followed by ToTensor() to rendered images. This supports a 224 x 224 resize and conversion to [0,1] in that reference implementation.
- The inspected GraphX-conv reference loader was previously found to use [-1,1] scaling, but that is adjacent source evidence, not conclusive proof that the 2024 PCDNetv2 authors used the same normalization.
- The user explicitly approved [-1,1] scaling for this reproduction. It is therefore implemented as a transparent project choice, not represented as a paper-confirmed fact.
- The pipeline uses direct fixed-size resize; aspect ratio is not preserved. This matches the fixed [224,224] reference transform but may geometrically distort non-square source images.
- The paper/source evidence reviewed so far does not fully establish the complete preprocessing used for every experiment. Revisit if the authors' exact training configuration or official implementation becomes available.

## Not implemented
Stage 3 image encoder and all later modules remain out of scope until Stage 2 is reviewed and explicitly approved.
