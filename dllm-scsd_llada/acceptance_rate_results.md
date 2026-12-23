# SCSD v3 接受率测试结果

测试了test.jsonl前5道题的平均接受率

接受率 = (gen_length - forward次数) / gen_length × 100%

## Gen Length = 64

### Block Length = 4

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 30.8 | 51.88% |
| 2 | greedy_with_alternatives(alt=2) | 30.6 | 52.19% |
| 2 | greedy_with_alternatives(alt=3) | 30.6 | 52.19% |
| 3 | greedy | 25.8 | 59.69% |
| 3 | greedy_with_alternatives(alt=2) | 25.8 | 59.69% |
| 3 | greedy_with_alternatives(alt=3) | 25.8 | 59.69% |
| 4 | greedy | 25.0 | 60.94% |
| 4 | greedy_with_alternatives(alt=2) | 25.0 | 60.94% |
| 4 | greedy_with_alternatives(alt=3) | 25.0 | 60.94% |
| 5 | greedy | 24.8 | 61.25% |
| 5 | greedy_with_alternatives(alt=2) | 24.8 | 61.25% |
| 5 | greedy_with_alternatives(alt=3) | 24.8 | 61.25% |
| 6 | greedy | 23.6 | 63.12% |
| 6 | greedy_with_alternatives(alt=2) | 23.6 | 63.12% |
| 6 | greedy_with_alternatives(alt=3) | 23.6 | 63.12% |

### Block Length = 8

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 30.0 | 53.12% |
| 2 | greedy_with_alternatives(alt=2) | 30.0 | 53.12% |
| 2 | greedy_with_alternatives(alt=3) | 30.0 | 53.12% |
| 3 | greedy | 26.8 | 58.12% |
| 3 | greedy_with_alternatives(alt=2) | 26.8 | 58.12% |
| 3 | greedy_with_alternatives(alt=3) | 26.8 | 58.12% |
| 4 | greedy | 25.4 | 60.31% |
| 4 | greedy_with_alternatives(alt=2) | 25.4 | 60.31% |
| 4 | greedy_with_alternatives(alt=3) | 25.4 | 60.31% |
| 5 | greedy | 25.2 | 60.62% |
| 5 | greedy_with_alternatives(alt=2) | 25.2 | 60.62% |
| 5 | greedy_with_alternatives(alt=3) | 25.2 | 60.62% |
| 6 | greedy | 25.2 | 60.62% |
| 6 | greedy_with_alternatives(alt=2) | 25.2 | 60.62% |
| 6 | greedy_with_alternatives(alt=3) | 25.2 | 60.62% |

### Block Length = 16

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 30.8 | 51.88% |
| 2 | greedy_with_alternatives(alt=2) | 30.8 | 51.88% |
| 2 | greedy_with_alternatives(alt=3) | 30.8 | 51.88% |
| 3 | greedy | 26.2 | 59.06% |
| 3 | greedy_with_alternatives(alt=2) | 26.2 | 59.06% |
| 3 | greedy_with_alternatives(alt=3) | 26.2 | 59.06% |
| 4 | greedy | 26.0 | 59.38% |
| 4 | greedy_with_alternatives(alt=2) | 26.0 | 59.38% |
| 4 | greedy_with_alternatives(alt=3) | 26.0 | 59.38% |
| 5 | greedy | 26.0 | 59.38% |
| 5 | greedy_with_alternatives(alt=2) | 26.0 | 59.38% |
| 5 | greedy_with_alternatives(alt=3) | 26.0 | 59.38% |
| 6 | greedy | 26.0 | 59.38% |
| 6 | greedy_with_alternatives(alt=2) | 26.0 | 59.38% |
| 6 | greedy_with_alternatives(alt=3) | 26.0 | 59.38% |

### Block Length = 32

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 30.4 | 52.50% |
| 2 | greedy_with_alternatives(alt=2) | 30.4 | 52.50% |
| 2 | greedy_with_alternatives(alt=3) | 30.4 | 52.50% |
| 3 | greedy | 25.6 | 60.00% |
| 3 | greedy_with_alternatives(alt=2) | 25.6 | 60.00% |
| 3 | greedy_with_alternatives(alt=3) | 25.6 | 60.00% |
| 4 | greedy | 25.4 | 60.31% |
| 4 | greedy_with_alternatives(alt=2) | 25.4 | 60.31% |
| 4 | greedy_with_alternatives(alt=3) | 25.4 | 60.31% |
| 5 | greedy | 25.4 | 60.31% |
| 5 | greedy_with_alternatives(alt=2) | 25.4 | 60.31% |
| 5 | greedy_with_alternatives(alt=3) | 25.4 | 60.31% |
| 6 | greedy | 25.2 | 60.62% |
| 6 | greedy_with_alternatives(alt=2) | 25.2 | 60.62% |
| 6 | greedy_with_alternatives(alt=3) | 25.2 | 60.62% |

## Gen Length = 128

### Block Length = 4

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 54.6 | 57.34% |
| 2 | greedy_with_alternatives(alt=2) | 54.6 | 57.34% |
| 2 | greedy_with_alternatives(alt=3) | 54.6 | 57.34% |
| 3 | greedy | 48.2 | 62.34% |
| 3 | greedy_with_alternatives(alt=2) | 48.2 | 62.34% |
| 3 | greedy_with_alternatives(alt=3) | 48.2 | 62.34% |
| 4 | greedy | 44.4 | 65.31% |
| 4 | greedy_with_alternatives(alt=2) | 44.4 | 65.31% |
| 4 | greedy_with_alternatives(alt=3) | 44.4 | 65.31% |
| 5 | greedy | 42.8 | 66.56% |
| 5 | greedy_with_alternatives(alt=2) | 42.8 | 66.56% |
| 5 | greedy_with_alternatives(alt=3) | 42.8 | 66.56% |
| 6 | greedy | 42.2 | 67.03% |
| 6 | greedy_with_alternatives(alt=2) | 42.2 | 67.03% |
| 6 | greedy_with_alternatives(alt=3) | 42.2 | 67.03% |

### Block Length = 8

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 59.2 | 53.75% |
| 2 | greedy_with_alternatives(alt=2) | 59.2 | 53.75% |
| 2 | greedy_with_alternatives(alt=3) | 59.2 | 53.75% |
| 3 | greedy | 54.4 | 57.50% |
| 3 | greedy_with_alternatives(alt=2) | 54.4 | 57.50% |
| 3 | greedy_with_alternatives(alt=3) | 54.4 | 57.50% |
| 4 | greedy | 51.2 | 60.00% |
| 4 | greedy_with_alternatives(alt=2) | 51.2 | 60.00% |
| 4 | greedy_with_alternatives(alt=3) | 51.2 | 60.00% |
| 5 | greedy | 51.0 | 60.16% |
| 5 | greedy_with_alternatives(alt=2) | 51.0 | 60.16% |
| 5 | greedy_with_alternatives(alt=3) | 51.0 | 60.16% |
| 6 | greedy | 50.2 | 60.78% |
| 6 | greedy_with_alternatives(alt=2) | 50.2 | 60.78% |
| 6 | greedy_with_alternatives(alt=3) | 50.2 | 60.78% |

### Block Length = 16

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 60.4 | 52.81% |
| 2 | greedy_with_alternatives(alt=2) | 60.4 | 52.81% |
| 2 | greedy_with_alternatives(alt=3) | 60.4 | 52.81% |
| 3 | greedy | 54.8 | 57.19% |
| 3 | greedy_with_alternatives(alt=2) | 54.8 | 57.19% |
| 3 | greedy_with_alternatives(alt=3) | 54.8 | 57.19% |
| 4 | greedy | 51.8 | 59.53% |
| 4 | greedy_with_alternatives(alt=2) | 51.8 | 59.53% |
| 4 | greedy_with_alternatives(alt=3) | 51.8 | 59.53% |
| 5 | greedy | 50.8 | 60.31% |
| 5 | greedy_with_alternatives(alt=2) | 50.8 | 60.31% |
| 5 | greedy_with_alternatives(alt=3) | 50.8 | 60.31% |
| 6 | greedy | 49.4 | 61.41% |
| 6 | greedy_with_alternatives(alt=2) | 49.4 | 61.41% |
| 6 | greedy_with_alternatives(alt=3) | 49.4 | 61.41% |

### Block Length = 32

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 62.0 | 51.56% |
| 2 | greedy_with_alternatives(alt=2) | 62.0 | 51.56% |
| 2 | greedy_with_alternatives(alt=3) | 62.0 | 51.56% |
| 3 | greedy | 57.8 | 54.84% |
| 3 | greedy_with_alternatives(alt=2) | 57.8 | 54.84% |
| 3 | greedy_with_alternatives(alt=3) | 57.8 | 54.84% |
| 4 | greedy | 55.6 | 56.56% |
| 4 | greedy_with_alternatives(alt=2) | 55.6 | 56.56% |
| 4 | greedy_with_alternatives(alt=3) | 55.6 | 56.56% |
| 5 | greedy | 53.2 | 58.44% |
| 5 | greedy_with_alternatives(alt=2) | 53.2 | 58.44% |
| 5 | greedy_with_alternatives(alt=3) | 53.2 | 58.44% |
| 6 | greedy | 53.8 | 57.97% |
| 6 | greedy_with_alternatives(alt=2) | 53.8 | 57.97% |
| 6 | greedy_with_alternatives(alt=3) | 53.8 | 57.97% |

## Gen Length = 256

### Block Length = 4

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 107.2 | 58.12% |
| 2 | greedy_with_alternatives(alt=2) | 107.2 | 58.12% |
| 2 | greedy_with_alternatives(alt=3) | 107.2 | 58.12% |
| 3 | greedy | 90.2 | 64.77% |
| 3 | greedy_with_alternatives(alt=2) | 90.2 | 64.77% |
| 3 | greedy_with_alternatives(alt=3) | 90.2 | 64.77% |
| 4 | greedy | 83.0 | 67.58% |
| 4 | greedy_with_alternatives(alt=2) | 83.0 | 67.58% |
| 4 | greedy_with_alternatives(alt=3) | 83.0 | 67.58% |
| 5 | greedy | 77.0 | 69.92% |
| 5 | greedy_with_alternatives(alt=2) | 77.0 | 69.92% |
| 5 | greedy_with_alternatives(alt=3) | 77.0 | 69.92% |
| 6 | greedy | 75.8 | 70.39% |
| 6 | greedy_with_alternatives(alt=2) | 75.8 | 70.39% |
| 6 | greedy_with_alternatives(alt=3) | 75.8 | 70.39% |

### Block Length = 8

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 114.4 | 55.31% |
| 2 | greedy_with_alternatives(alt=2) | 114.4 | 55.31% |
| 2 | greedy_with_alternatives(alt=3) | 114.4 | 55.31% |
| 3 | greedy | 100.4 | 60.78% |
| 3 | greedy_with_alternatives(alt=2) | 100.4 | 60.78% |
| 3 | greedy_with_alternatives(alt=3) | 100.4 | 60.78% |
| 4 | greedy | 92.2 | 63.98% |
| 4 | greedy_with_alternatives(alt=2) | 92.2 | 63.98% |
| 4 | greedy_with_alternatives(alt=3) | 92.2 | 63.98% |
| 5 | greedy | 89.8 | 64.92% |
| 5 | greedy_with_alternatives(alt=2) | 89.8 | 64.92% |
| 5 | greedy_with_alternatives(alt=3) | 89.8 | 64.92% |
| 6 | greedy | 87.4 | 65.86% |
| 6 | greedy_with_alternatives(alt=2) | 87.4 | 65.86% |
| 6 | greedy_with_alternatives(alt=3) | 87.4 | 65.86% |

### Block Length = 16

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 116.6 | 54.45% |
| 2 | greedy_with_alternatives(alt=2) | 116.6 | 54.45% |
| 2 | greedy_with_alternatives(alt=3) | 116.6 | 54.45% |
| 3 | greedy | 101.0 | 60.55% |
| 3 | greedy_with_alternatives(alt=2) | 101.0 | 60.55% |
| 3 | greedy_with_alternatives(alt=3) | 101.0 | 60.55% |
| 4 | greedy | 94.6 | 63.05% |
| 4 | greedy_with_alternatives(alt=2) | 94.6 | 63.05% |
| 4 | greedy_with_alternatives(alt=3) | 94.6 | 63.05% |
| 5 | greedy | 89.8 | 64.92% |
| 5 | greedy_with_alternatives(alt=2) | 89.8 | 64.92% |
| 5 | greedy_with_alternatives(alt=3) | 89.8 | 64.92% |
| 6 | greedy | 87.4 | 65.86% |
| 6 | greedy_with_alternatives(alt=2) | 87.4 | 65.86% |
| 6 | greedy_with_alternatives(alt=3) | 87.4 | 65.86% |

### Block Length = 32

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 117.2 | 54.22% |
| 2 | greedy_with_alternatives(alt=2) | 117.2 | 54.22% |
| 2 | greedy_with_alternatives(alt=3) | 117.2 | 54.22% |
| 3 | greedy | 103.2 | 59.69% |
| 3 | greedy_with_alternatives(alt=2) | 103.2 | 59.69% |
| 3 | greedy_with_alternatives(alt=3) | 103.2 | 59.69% |
| 4 | greedy | 96.6 | 62.27% |
| 4 | greedy_with_alternatives(alt=2) | 96.6 | 62.27% |
| 4 | greedy_with_alternatives(alt=3) | 96.6 | 62.27% |
| 5 | greedy | 92.2 | 63.98% |
| 5 | greedy_with_alternatives(alt=2) | 92.2 | 63.98% |
| 5 | greedy_with_alternatives(alt=3) | 92.2 | 63.98% |
| 6 | greedy | 91.0 | 64.45% |
| 6 | greedy_with_alternatives(alt=2) | 91.0 | 64.45% |
| 6 | greedy_with_alternatives(alt=3) | 91.0 | 64.45% |

## Gen Length = 512

### Block Length = 4

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 208.8 | 59.22% |
| 2 | greedy_with_alternatives(alt=2) | 208.8 | 59.22% |
| 2 | greedy_with_alternatives(alt=3) | 208.8 | 59.22% |
| 3 | greedy | 174.8 | 65.86% |
| 3 | greedy_with_alternatives(alt=2) | 174.8 | 65.86% |
| 3 | greedy_with_alternatives(alt=3) | 174.8 | 65.86% |
| 4 | greedy | 158.8 | 68.98% |
| 4 | greedy_with_alternatives(alt=2) | 158.8 | 68.98% |
| 4 | greedy_with_alternatives(alt=3) | 158.8 | 68.98% |
| 5 | greedy | 145.4 | 71.60% |
| 5 | greedy_with_alternatives(alt=2) | 145.4 | 71.60% |
| 5 | greedy_with_alternatives(alt=3) | 145.4 | 71.60% |
| 6 | greedy | 139.0 | 72.85% |
| 6 | greedy_with_alternatives(alt=2) | 139.2 | 72.81% |
| 6 | greedy_with_alternatives(alt=3) | 139.2 | 72.81% |

### Block Length = 8

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 220.2 | 56.99% |
| 2 | greedy_with_alternatives(alt=2) | 220.2 | 56.99% |
| 2 | greedy_with_alternatives(alt=3) | 220.2 | 56.99% |
| 3 | greedy | 191.0 | 62.70% |
| 3 | greedy_with_alternatives(alt=2) | 191.0 | 62.70% |
| 3 | greedy_with_alternatives(alt=3) | 191.0 | 62.70% |
| 4 | greedy | 175.6 | 65.70% |
| 4 | greedy_with_alternatives(alt=2) | 175.6 | 65.70% |
| 4 | greedy_with_alternatives(alt=3) | 175.6 | 65.70% |
| 5 | greedy | 164.0 | 67.97% |
| 5 | greedy_with_alternatives(alt=2) | 164.0 | 67.97% |
| 5 | greedy_with_alternatives(alt=3) | 164.0 | 67.97% |
| 6 | greedy | 160.8 | 68.59% |
| 6 | greedy_with_alternatives(alt=2) | 161.2 | 68.52% |
| 6 | greedy_with_alternatives(alt=3) | 161.2 | 68.52% |

### Block Length = 16

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 226.2 | 55.82% |
| 2 | greedy_with_alternatives(alt=2) | 226.2 | 55.82% |
| 2 | greedy_with_alternatives(alt=3) | 226.2 | 55.82% |
| 3 | greedy | 197.4 | 61.45% |
| 3 | greedy_with_alternatives(alt=2) | 197.4 | 61.45% |
| 3 | greedy_with_alternatives(alt=3) | 197.4 | 61.45% |
| 4 | greedy | 183.4 | 64.18% |
| 4 | greedy_with_alternatives(alt=2) | 183.4 | 64.18% |
| 4 | greedy_with_alternatives(alt=3) | 183.4 | 64.18% |
| 5 | greedy | 173.4 | 66.13% |
| 5 | greedy_with_alternatives(alt=2) | 173.4 | 66.13% |
| 5 | greedy_with_alternatives(alt=3) | 173.4 | 66.13% |
| 6 | greedy | 166.6 | 67.46% |
| 6 | greedy_with_alternatives(alt=2) | 166.4 | 67.50% |
| 6 | greedy_with_alternatives(alt=3) | 166.4 | 67.50% |

### Block Length = 32

| Draft Length | Strategy | Forward Passes | Acceptance Rate (%) |
|-------------|----------|----------------|--------------------|
| 2 | greedy | 226.0 | 55.86% |
| 2 | greedy_with_alternatives(alt=2) | 226.0 | 55.86% |
| 2 | greedy_with_alternatives(alt=3) | 226.0 | 55.86% |
| 3 | greedy | 197.0 | 61.52% |
| 3 | greedy_with_alternatives(alt=2) | 197.0 | 61.52% |
| 3 | greedy_with_alternatives(alt=3) | 197.0 | 61.52% |
| 4 | greedy | 184.2 | 64.02% |
| 4 | greedy_with_alternatives(alt=2) | 184.2 | 64.02% |
| 4 | greedy_with_alternatives(alt=3) | 184.2 | 64.02% |
| 5 | greedy | 173.6 | 66.09% |
| 5 | greedy_with_alternatives(alt=2) | 173.6 | 66.09% |
| 5 | greedy_with_alternatives(alt=3) | 173.6 | 66.09% |
| 6 | greedy | 170.2 | 66.76% |
| 6 | greedy_with_alternatives(alt=2) | 170.0 | 66.80% |
| 6 | greedy_with_alternatives(alt=3) | 170.0 | 66.80% |

