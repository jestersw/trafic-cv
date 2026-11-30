| method | ms p50 | ms p95 | max diff vs cv2 |
| --- | --- | --- | --- |
| cv2 CPU + H2D float32 | 6.599 | 6.932 | 0.0 |
| torch ops on GPU | 0.797 | 0.896 | 0.00245 |
| custom CUDA kernel | 0.55 | 0.629 | 0.00245 |
| custom CUDA kernel FP16 | 0.549 | 0.613 | 0.00269 |
| batch16 torch ops, uint8 already on GPU | 3.777 (0.236/frame) | - | - |
| batch16 CUDA kernel, uint8 already on GPU | 0.492 (0.031/frame) | - | - |
