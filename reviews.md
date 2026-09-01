# Reviewer #1
## Questions
### 1. Paper Summary. 

In a few sentences, describe the key ideas, results, findings, and significance as claimed by the paper’s authors.
The idea of comparing FT strategies, including their computational cost in relation to their performance, is very relevant. While this has been indeed considerably explored for natural images (RGB images from smartphones and/or cameras), this literature for medical images is still relatively scarce.

The paper is overall well written, with no major concerns regarding spelling, grammar, etc. However, the reviewer strongly suggests that authors include a Generative AI disclaimer, pointing to where GAI was used for writing, grammar/spelling review, translation, coding, etc.

### 2. Clarity of exposition, bibliographical references and quality of written language
Good

### 3. Technical quality and experimental evaluation
Reasonable

### 5. Strengths. Consider, among others, the significance of critical ideas, validation, writing quality, and data contribution. Explain clearly why these aspects of the paper are valuable.

The idea of comparing FT strategies, including their computational cost in relation to their performance, is very relevant. While this has been indeed considerably explored for natural images (RGB images from smartphones and/or cameras), this literature for medical images is still relatively scarce.


The paper is overall well written, with no major concerns regarding spelling, grammar, etc. However, the reviewer strongly suggests that authors include a Generative AI disclaimer, pointing to where GAI was used for writing, grammar/spelling review, translation, coding, etc.

### 6. Weaknesses. Clearly explain why these are weak aspects of the paper.

“Images, originally 28 × 28 pixels, were resized to 224 × 224 and normalized using ImageNet statistics [11].”
- This, apart from being highly inefficient, will artificially introduce a lot of smoothing artifacts to the MedMNIST data, potentially interfering with the performance of all models. While this was done so that authors could use the pretrained weights from ImageNet, this interpolation may severely limit the conclusions drawn from this work.


“To conduct the experiments, this study employed three benchmarks from the MedMNIST v2 collection: PathMNIST (107,180 colorectal histopathology distributed across 9 classes), BloodMNIST (17,092 peripheral blood cell microscopy images distributed across 8 classes), and DermaMNIST (10,015 dermatoscopic skin lesion images distributed across 7 classes, notable for its strong class imbalance) [10]. These datasets allow the comparison to be assessed under heterogeneous data regimes and difficulty levels.”
- The choice of only PathMNIST, BloodMNIST and DermaMNIST represents only naturally RGB tasks. In order to really test the generalization capabilities of the architectures, authors could have included non-RGB tasks of MedMNIST (e.g. OrganAMNIST, PneumoniaMNIST, etc) and considerably improved the relevance of results in more challenging scenarios where RGB pretraining has the chance of resulting in negative transfer.

- One natural comparison that is not included in the comparisons and only mentioned in the future works is the use of PEFT methods, which could improve both performance and fine-tuning costs in all architectures. The reviewer strongly suggests that authors read a very comprehensive survey in PEFT¹ for visual models.

- Instead of starting from ImageNet-1k supervised pretraining, the reviewer strongly suggests taking pretrained weights from self-supervised methods applied to ImageNet. Such features have been proved to be more generalizable to out-of-distribution tasks than features trained directly on the supervised tasks of ImageNet, probably due to the lack of real classes during pretraining. Therefore, SimCLR or DINO/DINOv2 features may be better suited to fine-tuning in medical RGB tasks.

- Authors should consider including shallow learning methods in LP for future works. The original idea of Linear Probing is to test the discrimination capabilities of the pretraining in the downstream task, but when the idea is testing top raw performance in these downstream tasks, one can and should use SOTA shallow classifiers as Random Forests, SVMs, XGBoost, etc.

“The first fixes each dataset–architecture pair and compares the three fine-tuning strategies across the three seeds, isolating the effect of adaptation depth.”
- This low number of repetitions is justified for a Works in Progress paper, however authors may consider running at least 5 or 10 random seeds in future iterations of this work. In these scenarios, a cross-validation scenario with 5 or 10 folds would be preferable when compared to random samples. These modifications could improve the statistical power of the results and, therefore, lead to more trustworthy conclusions.

- Authors should consider showing in bold the best results for all metrics (individually), not only for F1.

- Text in Fig. 4 should be enlarged for better readability.

### References:
¹ https://arxiv.org/pdf/2402.02242

### 7. Recommendation.
Accept

---

# Reviewer #2

## Questions

### 1. Paper Summary. 

In a few sentences, describe the key ideas, results, findings, and significance as claimed by the paper’s authors.
The paper studies fine-tuning depth as an explicit design variable rather than an implementation detail. It runs a full-factorial design over three adaptation strategies (Linear Probing, Partial Fine-Tuning, Full Fine-Tuning) × three architectural families (ResNet-18, ViT-Small/16, CoAtNet-Nano) × three MedMNIST v2 benchmarks (PathMNIST, BloodMNIST, DermaMNIST), with 3 seeds per cell for 81 runs. Predictive metrics (macro F1 prioritized over accuracy) are analyzed jointly with cost metrics (training time, inference latency, peak VRAM), and differences are assessed with one-way ANOVA plus Welch post-hoc tests. The headline claim is that PFT gives the best accuracy-per-compute trade-off: it recovers most of the LP→FFT gain in 7 of 8 significant dataset–architecture pairs, while FFT costs up to 11× peak VRAM and 2.5× training time. A secondary finding is that the benefit of deeper adaptation is architecture-dependent (CoAtNet-Nano, weakest under LP, gains most from unfreezing); ViT-S/16, strongest under LP, gains least and on PathMNIST is significantly hurt by FFT. On the imbalanced DermaMNIST, the authors argue class imbalance, not adaptation depth, is the dominant bottleneck.

### 2. Clarity of exposition, bibliographical references and quality of written language
Good

### 3. Technical quality and experimental evaluation
Reasonable

### 5. Strengths. Consider, among others, the significance of critical ideas, validation, writing quality, and data contribution. Explain clearly why these aspects of the paper are valuable.
- The factorial design is the right instrument for the question. Prior comparisons of fine-tuning depth are confined to a single architectural family; crossing depth with three distinct families is a real contribution and does isolate something those studies could not.
- Cost is treated as a first-class outcome, not an afterthought. Reporting peak VRAM, per-epoch and total time, and inference latency alongside F1 is what makes the paper actionable for the deployment scenario it motivates. The observation that latency is essentially invariant to fine-tuning strategy (<0.1 ms/sample) is small but useful and correctly explained.
- Macro F1 is correctly prioritized over accuracy. The DermaMNIST contrast (accuracy 0.71-0.76 against macro F1 0.32-0.51) is a clean demonstration of why accuracy misleads on imbalanced clinical data.
- Internally consistent reporting. The trainable-parameter counts, VRAM figures, and strategy definitions cohere; the LP parameter counts verify exactly against a linear head.
- The negative result is reported rather than buried. FFT being significantly worse than PFT for ViT-S/16 on PathMNIST is stated plainly, and the radar plots make the cost/benefit asymmetry legible per axis.

### 6. Weaknesses. Clearly explain why these are weak aspects of the paper.

6.1. A single learning rate across all three strategies confounds the central comparison. LR = 1×10⁻³ with AdamW is applied identically to LP, PFT and FFT. That is reasonable for LP and roughly an order of magnitude too aggressive for full fine-tuning of a pretrained ViT-S (typical: 1e-5–1e-4). Section II-C claims that holding the optimizer constant "isolates the effect of the amount of adapted capacity," but the opposite is true: it confounds adaptation depth with learning-rate appropriateness, in a direction systematically biased against FFT. The ViT/PathMNIST result is interpreted as ViTs being data-hungry; catastrophic forgetting from a 10⁻³ update applied to all 21.7M pretrained weights is the simpler explanation. Listing "strategy-aware hyper-parameter search" under future work concedes the point. At minimum, a per-strategy LR sweep on one dataset, or an explicit statement that the conclusion is conditional on this choice.

6.2. The abstract misstates the direction of the key result. It reports that FFT provided "a statistically significant performance improvement in only one of nine architecture–dataset combinations." Per Table II, the single significant PFT-vs-FFT cell (ViT-S/16 on PathMNIST) has PFT ahead, 0.912 vs 0.858. FFT significantly improved on PFT in zero of nine. Reading "improvement" as relative to LP does not rescue it either — that would be 8 of 9. This needs correction. Relatedly, the conclusion's claim that FFT achieved the numerically highest macro F1 "in two of the three datasets (BloodMNIST and DermaMNIST)" is true only under the reading best single cell on that dataset; on DermaMNIST, FFT is best for one of three architectures (LP wins for ViT, PFT for CoAtNet). Worth disambiguating.

6.3. A factorial design analyzed as eighteen separate one-way ANOVAs. The paper's own claim is that fine-tuning depth is architecture-dependent — that is an interaction term, and none is ever fitted. Slicing the design into per-cell one-way tests and comparing which came out significant is the Gelman & Stern (2006) fallacy: the difference between significant and non-significant is not itself significant. A two-way ANOVA (depth × architecture, with dataset as a block) or a mixed model over the same 81 runs would test the claim directly at zero additional compute.

6.4. n = 3 with no effect sizes and no multiplicity control. Three seeds gives df_error = 6 for the omnibus and df ≈ 4 for Welch; the SDs in Table I have df = 2 and are correspondingly unstable, and normality/homoscedasticity are unverifiable at that size. Reporting p = 0.0005 is false precision. No effect sizes (partial η², or mean differences with CIs) appear anywhere, so the reader cannot tell whether a significant gap is practically meaningful. Separately, ~42 tests are run at α = 0.05 with no correction across families — gating post-hocs on the omnibus controls error within a family, not across eighteen of them. Two false positives is the expected yield, which is the size of the key finding.

6.5. Welch post-hoc after a pooled-variance omnibus is internally inconsistent. If variances are unequal enough to require Welch's t-test, the omnibus should be Welch's ANOVA. And pairwise Welch tests are not a post-hoc procedure; Games-Howell is the unequal-variance analogue with proper familywise control.

6.6. The benchmarks do not match the stated motivation. The paper argues from hardware-constrained clinical settings, then evaluates on 28×28 images upsampled 8× to 224×224 — 784 pixels of real information, an odd regime for a ViT tiling 16×16 patches, and one that may distort the very architecture comparison being made. MedMNIST+ (Doerrich et al., 2024) provides the same source datasets at native 64/128/224 and would address this without changing benchmarks or acquiring new data. Note also that the 11× VRAM ratio is a function of batch size 128 at 224², and should not be expected to transfer to WSI or volumetric pipelines.

6.7. The classification head and several protocol details are unspecified. The head is never described in the text; it is recoverable only by reverse-engineering Table IV. Two omissions that materially affect the numbers: (a) for ResNet-18 under LP/PFT, are frozen BatchNorm layers in eval() mode, or are running statistics still updating? This is a common source of degraded LP performance. (b) Was AMP used? Reference [22] is cited but mixed precision never appears in the training protocol, and it would change every VRAM figure in Table IV.

6.8. Reported variance does not capture test-set uncertainty. Seeds vary initialization, shuffling, augmentation, and the 70/30 train–val resplit, while the test partition is fixed. The error bars therefore describe rerun variability, not uncertainty in the test estimate — the claims generalize over reruns, not over data.

6.9. Time metrics are hardware-dependent in a way the paper does not acknowledge, and total time confounds cost with convergence. Per-epoch, LP is 2.30× faster than FFT for ViT-S/16 and 2.39× for CoAtNet-Nano (consistent with skipping the backward pass) but only 1.17× for ResNet-18. The likely explanation is that the smallest model is bound by the input pipeline (28×28 → 224×224 upsampling plus augmentation, batch 128, single consumer CPU) rather than by gradient computation, so freezing the backbone yields almost no wall-clock saving. Unlike peak VRAM, the time columns therefore measure this particular CPU/GPU balance as much as the strategy, and the "up to 2.5× training time" claim should be caveated accordingly; reporting the number of dataloader workers would help. Separately, total training time mixes per-epoch cost with epochs-to-convergence: ResNet-18 LP shows a higher total than PFT (523.5 s vs 407.2 s) purely because early stopping let it run roughly four more epochs. Epochs-to-stop should be reported so the two effects can be read apart. Also, if possible, isolate the forward+backward passes itself from dataloaders!


### 7. Recommendation.
Accept