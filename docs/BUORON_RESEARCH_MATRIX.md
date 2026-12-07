# BUORON mobile video research matrix

Reviewed: 2026-12-07. This is a research index, not an endorsement or compatibility claim.

| Project | What to study | Reported platform / constraints | BUORON takeaway |
|---|---|---|---|
| MobileI2V (HUST) | 270M image-to-video diffusion, hybrid linear/softmax attention, time-step distillation, mobile attention kernels | Paper reports mobile generation; public repo training uses Python/CUDA; documented deployment includes Core ML/iOS. Not a ready Android/MediaTek package. | Study architecture, distillation and memory/attention choices. Re-implement Android path and test operators. |
| MOVD | Leap-based denoising, temporal token merging, dynamic loading of model segments | Published implementation targets iPhone 15 Pro-class hardware and Apple tooling. | Study compute reduction and staged loading; do not assume code ports directly to Android. |
| MobileWan | Recurrent/chunk-wise video processing, constant-memory and causal linear attention, pruning and distillation | Demonstrated on a high-end Snapdragon platform; CUDA/PyTorch-oriented research setup. | Study bounded temporal chunks and memory-aware inference. |
| Saient | On-device Wan2.1 pipeline, CPU/GPU split, disk-backed weights, VAE tiling | Demonstrated on Galaxy S24; model pack is multi-GB. App-specific licensing needs careful review. | Study system integration and staged loading, not the assumption that Wan fits our phone. |
| Wan2.1 | Video DiT architecture and model pipeline | Large model family; checkpoint and component terms must be checked separately. | Architecture reference only; not our initial device model. |
| stable-diffusion.cpp | Native C/C++, tensor kernels, Vulkan backend and Android build | CPU ARM64 baseline build already produced; no evidence yet of Android Vulkan video inference. | Use as an optional runtime study, not BUORON's model identity or final architecture. |

## Primary sources

- MobileI2V paper: https://arxiv.org/abs/2511.21475
- MobileI2V project: https://hustvl.github.io/MobileI2V/
- MobileI2V source: https://github.com/hustvl/MobileI2V
- MOVD paper: https://openaccess.thecvf.com/content/WACV2026/papers/Kim_Mobile-Oriented_Video_Diffusion_Enabling_Text-to-Video_Generation_on_Mobile_Devices_Without_WACV_2026_paper.pdf
- MOVD source: https://github.com/eai-lab/MOVD
- MobileWan: https://qualcomm-ai-research.github.io/MobileWan/
- Saient: https://github.com/SaientAI/saient
- Saient video pipeline: https://github.com/SaientAI/saient/blob/main/docs/VIDEO_PIPELINE.md
- Wan2.1: https://github.com/Wan-Video/Wan2.1
- stable-diffusion.cpp: https://github.com/leejet/stable-diffusion.cpp

## Licensing checklist

For every external component, record the repository licence, exact commit, file-level notices, model-weight terms, tokenizer/text-encoder terms, dataset terms and redistribution rules. A code repository's licence does not automatically cover its model checkpoints or training data.
