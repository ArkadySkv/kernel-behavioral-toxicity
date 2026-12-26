# Bidirectional K-shot calibration

```
K= 0 (bidir≈0) calm   linux ->win10  AUC=0.5236 TPR=0.905 FPR=0.860
K= 4 (bidir≈8) calm   linux ->win10  AUC=0.8657 TPR=0.899 FPR=0.143
K= 8 (bidir≈16) calm   linux ->win10  AUC=0.9201 TPR=1.000 FPR=0.235
K=16 (bidir≈32) calm   linux ->win10  AUC=1.0000 TPR=1.000 FPR=0.222
K= 0 (bidir≈0) calm   win10 ->linux  AUC=0.9931 TPR=0.993 FPR=0.511
K= 4 (bidir≈8) calm   win10 ->linux  AUC=0.9972 TPR=0.993 FPR=0.098
K= 8 (bidir≈16) calm   win10 ->linux  AUC=0.9966 TPR=0.993 FPR=0.041
K=16 (bidir≈32) calm   win10 ->linux  AUC=0.9946 TPR=0.993 FPR=0.052
K= 0 (bidir≈0) stress linux ->win10  AUC=0.4474 TPR=0.895 FPR=1.000
K= 4 (bidir≈8) stress linux ->win10  AUC=0.3684 TPR=0.895 FPR=0.667
K= 0 (bidir≈0) stress win10 ->linux  AUC=1.0000 TPR=1.000 FPR=0.333
K= 4 (bidir≈8) stress win10 ->linux  AUC=1.0000 TPR=1.000 FPR=0.286
```
