# Local verification record

- Environment: CPU, Python 3.13.5, torch 2.10.0+cpu, torchvision 0.25.0+cpu.
- Automated test run: ..................                                                       [100%]  
18 passed in 4.07s
- Full-profile random forward check: 256x256; segmentation `(1,6,256,256)`, depth `(1,1,256,256)`, hazard heads `(1,5,32,32)`, `(1,5,16,16)`, `(1,5,8,8)`; 12,241,848 parameters.
- Smoke: generated data, one epoch training, real checkpoint, validation calibration, held-out evaluation, stereo WAV and plots. Passed.
- Ablation and robustness matrices on fixture: passed. CPU benchmark: passed. Both sensing modes validation calibration: passed.
- Optional external baseline packages, ONNX/TensorRT, full SANPO/SurDis, five-seed full training, GPU/Jetson and human validation: not executed.
