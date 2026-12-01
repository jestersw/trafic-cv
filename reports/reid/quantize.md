| model | MB | ms, 6 crops | ms, 64 crops | rank-1 | rank-5 | mAP | cls acc | bal. acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 | 6.84 | 16.342 | 169.11 | 0.3892 | 0.5764 | 0.3551 | 0.9097 | 0.7893 |
| int8 | 2.62 | 10.898 | 107.538 | 0.3849 | 0.5726 | 0.3502 | 0.9039 | 0.7915 |

embedding cosine FP32 vs INT8: mean 0.9853, min 0.939; class agreement 0.9841
