# Reproduction Gaps

## Stage 1
- The 2024 paper's Section III-A and Figure 2 describe the image encoder, not image file decoding or a public image input API.
- Exact accepted image file modes, color conversion policy, data container, resizing, normalization, and tensor layout are not specified there.
- Stage 1 therefore defines a strict engineering boundary: RGB only, HWC uint8, [0,255], no implicit conversion, no size changes.
- This contract is a documented implementation choice, not a claim about the authors' complete training preprocessing.
- Stage 2 must investigate the paper's experiment setup and original source evidence before choosing resize and normalization. If the evidence is inconclusive, parameters must remain configurable and explicitly labeled assumptions.

## Not implemented
Stages 2 and 3 and all later branches/modules remain out of scope until explicitly approved.
