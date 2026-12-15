# Source Attribution — Stage 1

## Primary paper
Nguyen et al., “Single-Image 3-D Reconstruction: Rethinking Point Cloud Deformation,” IEEE TNNLS, vol. 35, no. 5, May 2024, Section III-A, Figure 2 (PDF page 4 / journal page 6616). The paper describes the image encoder at a high level; it does not define this input-loader API.

## Repositories inspected (not copied into Stage 1)

### justanhduc/graphx-conv
- URL: https://github.com/justanhduc/graphx-conv
- Author/owner: Anh-Duc Nguyen (repository owner: justanhduc)
- Files inspected: `src/networks.py`, `src/data_loader.py`, `LICENSE`
- Licence: MIT, copyright notice identifies ICCV19 (2019).
- Relevant implementation: `ShapeNet.__getitem__` in `src/data_loader.py` loads image data and scales/transposes it; `CNN18Encoder` in `src/networks.py` describes an older CNN encoder.
- Modifications: none; source was inspected only. Stage 1 loader is independently written.
- Relevance: older related implementation, not authoritative over the 2024 paper.

### ywcmaike/pcdnet
- URL: https://github.com/ywcmaike/pcdnet
- Owner: ywcmaike
- Files inspected: `model/image_model.py`, `model/pcdnet.py`, `README.md`
- Licence: no licence file or licence declaration was identified in the repository tree inspected.
- Relevant implementation: `VGGNet` and helper functions `conv`/`downconv` in `model/image_model.py`.
- Modifications: none; source was inspected only. No code copied.
- Relevance: historical pure-PyTorch implementation of a related earlier PCDNet architecture; it is not treated as proof of the 2024 PCDNetv2 preprocessing contract.

## Stage 1 reuse
No third-party source code has been reused or adapted.
