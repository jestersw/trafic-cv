| pipeline | FPS | frame ms p50 | frame ms p95 | detector ms p50 | tracker ms p50 | peak RSS MB | binary MB | line in/out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| python (ultralytics + onnxruntime) | 25.6 | 38.3 | 41.0 | 37.6 | 0.30 | 715 | - | 23/16 |
| rust (ort + opencv) | 118.7 | 8.4 | 8.6 | 8.0 | 0.00 | 326 | 19.0 | 23/16 |

detections on 300 frames: 99.6% of python boxes matched (IoU>=0.5, same class), mean IoU 0.9825, max coord diff 4.71 px; line counts identical: True
