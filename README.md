# BS_PIDNET
BSnet version of PIDNet for semantic image segmentation

Look at the original PIDNet github

[Github](https://github.com/XuJiacong/PIDNet)

My one is the modification of the original.
My network is convex and has error correction abilities during training.
In some cases, Polyak averaging is needed to stabilise the training and get full convergence. Turn off weight decay and other regularizations. My BSnet does not work well with regularizations.

Please read my paper for more details.

[My paper]
(https://zenodo.org/records/19496155)

[Other paper]
(https://zenodo.org/records/19402689)

![Achievements](Screenshot_20260424_000925_com_linkedin_android_MainActivity.jpg )

![Achievements](Screenshot_20260424_000937_com_linkedin_android_MainActivity.jpg)

# License to use

Custom Attribution and Citation License (CACL) v1.0

Copyright (c) 2026 Sing Kuang Tan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, subject to the following conditions:

1. Attribution Requirement
   Any use, reproduction, or distribution of the Software or derived works
   must include clear attribution to the original author:
   "Sing Kuang Tan".

2. Citation Requirement
   Any academic, research, or commercial use of this Software must cite
   the following paper:
   
   Tan, Sing Kuang. [Boolean Strutured Neurons for Image Segmentation (BS-PIDNet].
   Available at: https://zenodo.org/records/19496155

3. Notice Preservation
   The above copyright notice and this permission notice shall be included
   in all copies or substantial portions of the Software.

4. No Warranty
   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
   OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
   THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
   OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
   ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
   OTHER DEALINGS IN THE SOFTWARE.
