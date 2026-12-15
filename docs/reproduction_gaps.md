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

## Stage 3
- The 2024 paper confirms six blocks, channel widths [16,32,64,128,256,512], 3 x 3 convolution kernels, and retention of feature maps from block 3 onward.
- The paper text does not fully specify convolution counts per block, activation, normalization, or the exact downsampling operator/stride for every block.
- The implementation adopts the inspected historical PCDNet VGGNet layout as reference guidance: [2,3,3,3,3,4] convolutions per block, BatchNorm2d, ReLU, and stride 2 in the first convolution of blocks 2–6. Unlike that historical code, this implementation uses 3 x 3 kernels in every block to follow the 2024 paper.
- The encoder returns native-resolution feature maps at 1/4, 1/8, 1/16, and 1/32 input resolution for a 224 x 224 input. This resolution schedule is a consequence of the documented stride choice, not an independently quoted paper specification.
- The exact 2024 author implementation/configuration should be checked if it becomes available; these assumptions may need revision.

## Not implemented
Point-cloud input, point-cloud encoder, projection, feature fusion, AdaIN, embedding modules, MLP, graph deformation, decoder, and training remain out of scope.
