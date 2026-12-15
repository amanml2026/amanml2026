<div align="center">

<sub><i>"What I cannot create, I do not understand."</i> — Richard Feynman</sub>

<br/><br/>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0d1117,50:161b22,100:1f2937&height=175&section=header&text=Aman%20Khanal&fontSize=44&fontColor=F0F6FC&fontAlignY=38&desc=Machine%20Learning%20Systems%20%C2%B7%20Transformers%20%C2%B7%20Mechanistic%20Interpretability&descAlignY=62&descSize=15&descColor=58A6FF&animation=fadeIn" width="100%" alt="Aman Khanal Header" />

<a href="https://github.com/amanml2026"> <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=500&size=15&duration=3200&pause=1100&color=58A6FF&center=true&vCenter=true&width=720&height=34&lines=First-Principles+Math+%E2%86%92+From-Scratch+Implementations+%E2%86%92+Controlled+Ablations;Autograd+%C2%B7+Decoder-Only+Transformers+%C2%B7+Numerical+Stability;Activation+Hooks+%C2%B7+Causal+Interventions+%C2%B7+Empirical+Rigor" alt="Research focus typing banner" /> </a>

<br/>

    

</div>

<br/>

## Research Profile

I work on **machine learning systems, neural architectures, and mechanistic interpretability** from first principles. Every layer of my stack—from matrix-calculus derivations and numerical stability to reverse-mode autodiff, decoder-only Transformers, and activation-level ablations—is derived analytically, implemented from scratch, and verified empirically against reference baselines.

```toml
# profile.toml
[researcher]
name        = "Aman Khanal"
location    = "India"
affiliation = "IIT Madras (BS in Data Science)"

[focus]
primary     = ["Mechanistic Interpretability", "Transformer Architectures", "AI Alignment"]
foundations = ["Real Analysis", "Linear Algebra & SVD", "Matrix Calculus", "Statistical Inference"]
systems     = ["From-Scratch ML/DL", "Numerical Stability (fp16/bf16)", "Controlled Ablations"]

[methodology]
derivation  = "Analytic gradients, Jacobians, and probabilistic objectives before library abstractions"
validation  = "Finite-difference gradient checks (1e-6 float64), logit parity, paired-seed error bars"
reporting   = "Falsifiable hypotheses, explicit controls, raw seed logs, and stated limitations"
```

<div align="center">

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V \qquad \Longleftrightarrow \qquad \min_{\theta}\; \mathbb{E}_{\hat{p}}[-\log q_\theta(x)] = H(\hat{p}) + D_{\text{KL}}(\hat{p} \,\|\, q_\theta)
$$

</div>

<br/>

## Technical Domains & Architecture

<details open> <summary><b>01 · Deep Learning, Transformers & Mechanistic Interpretability</b></summary> <br/>

* **Autograd & Manual Backpropagation:** Scalar reverse-mode autodiff engine (`Value` graph, topological backward pass, MLP training) and full manual tensor backprop through cross-entropy, linear layers, `tanh`, and BatchNorm verified against PyTorch autograd to `1e-6` in `float64`.
* **Decoder-Only Transformers & GPT-2 Validation:** Independent from-scratch implementation of scaled dot-product attention, causal masking, multi-head projections, residual streams, LayerNorm, and MLP blocks (ARENA 1.1 & `nanoGPT` pipelines). Implemented GPT-2 Small (124M: 12L / 12H / 768d) with full logit-tensor parity validated against pretrained Hugging Face reference weights across varying batch sizes and sequence lengths.
* **Tokenization & Training Systems:** Byte-level BPE trainer/encoder/decoder with UTF-8 merge learning and multilingual Unicode round-trip validation. Benchmarked `TF32`, `bf16`/`fp16`, `torch.compile`, FlashAttention, fused AdamW, cosine warmup schedules, and mathematically equivalent gradient accumulation.
* **Mechanistic Interpretability:** Native PyTorch forward hooks and `TransformerLens` instrumentation to inspect residual-stream, attention-head, and MLP activations; controlled component ablations separating descriptive attention patterns from cautious causal claims.

</details>

<details> <summary><b>02 · Classical ML, Optimization & Numerical Stability</b></summary> <br/>

* **From-Scratch NumPy Models:** Closed-form OLS, Ridge & Lasso (derived via Gaussian and Laplace MAP equivalence), numerically stable Logistic Regression (log-sum-exp / log-sigmoid), PCA via both covariance eigendecomposition and SVD, and Lloyd's $k$-means—all validated via finite-difference gradient checks and parity tests against `scikit-learn`.
* **Optimization & Conditioning:** Analytic step-size and convergence-rate bounds on SPD quadratics ($0 < \eta < 2/\lambda_{\max}$, condition-number dependence $\kappa = \lambda_{\max}/\lambda_{\min}$); NumPy implementations of SGD, Momentum, RMSProp, Adam (with bias correction), and decoupled weight decay (AdamW) with global-norm gradient clipping.
* **Floating-Point Numerics:** Empirical analysis of `fp32`, `fp16`, and `bf16` dynamic range vs. significand precision, overflow mitigation, and stable softmax / log-sum-exp formulations.

</details>

<details> <summary><b>03 · Mathematical Foundations</b></summary> <br/>

| Area | Core Proofs & Derivations |
| :--- | :--- |
| **Linear Algebra** | Orthogonality of the four subspaces, Gram–Schmidt / $QR$, finite-dimensional real Spectral Theorem, general SVD (including rank-deficient cases), Eckart–Young low-rank approximation, pseudoinverse, matrix norms & condition numbers |
| **Real Analysis & Proofs** | Direct, contrapositive, contradiction, and strong induction; Cantor diagonalization; $\varepsilon\text{–}N$ & $\varepsilon\text{–}\delta$ proofs; Monotone Convergence, Bolzano–Weierstrass, Heine–Borel compactness, Extreme Value & Intermediate Value Theorems |
| **Multivariable & Matrix Calculus** | Taylor remainder bounds, Hessians & second-order expansions, Lagrange multipliers, Jacobian change of variables, vector chain rule, and index-notation backpropagation |
| **Probability & Information Theory** | Conditioning, Bayes, MGFs, joint/marginal/conditional distributions, Multivariate Normal, Markov & Chebyshev inequalities, finite-variance Weak LLN, CLT & paired-seed standard error, Shannon entropy, cross-entropy, and $D_{\text{KL}} \ge 0$ via Jensen's inequality |

</details>

<details> <summary><b>04 · CS Systems, Algorithms & Research Workflow</b></summary> <br/>

* **Algorithms & Data Structures:** From-scratch implementations with invariant unit tests—amortized dynamic arrays, chained & open-addressed hash tables (linear probing, double hashing), BSTs, AVL trees, binary heaps, merge sort, randomized quicksort, BFS/DFS, topological sort, Dijkstra, and dynamic programming (SRTBOT formulation).
* **Reproducible Engineering:** Pinned environments (`uv`), automated `pytest` suites, `git bisect` debugging, shell automation, LaTeX typesetting, and seeded CSV/JSON experiment logging.

</details>

<br/>

## Selected Repositories & Research Artifacts

| Repository / Workstream | Focus | Stack |
| :--- | :--- | :--- |
| **[ML-Algorithms-From-Scratch](https://github.com/amanml2026/ML-Algorithms-From-Scratch)** | Ground-up NumPy implementations of regression, regularization, linear classifiers, PCA (eigendecomposition & SVD), $k$-means, and gradient-descent variants with analytical derivations and finite-difference checks | `Python` `NumPy` |
| **[ml-decision-surface-visualizer](https://github.com/amanml2026/ml-decision-surface-visualizer)** | Interactive visualization tool rendering live SGD decision boundaries and optimization dynamics under hyperparameter perturbations | `Python` `Streamlit` `Plotly` |
| **[Field-notes](https://github.com/amanml2026/Field-notes)** | Technical research log covering experimental ablations, debugging traces, mathematical derivations, and paper critiques | `Markdown` `LaTeX` |
| **Transformer & GPT-2 Systems** | Decoder-only GPT from scratch, ARENA 1.1 parity, byte-level BPE tokenizer, `nanoGPT` character-LM training, GPT-2 (124M) pretrained logit validation, and forward-hook ablation labs | `PyTorch` `einops` `TransformerLens` |

<details> <summary><b>Empirical Ablation Memos (R0) & Paper Critiques</b></summary> <br/>

**Controlled Experimental Memos** *(hypothesis, controls, paired seeds, error bars, falsifier, limitations)*:

* Hash table probe counts vs. theoretical load-factor bounds (linear probing vs. double hashing)
* Quicksort pivot strategies (first, random, median-of-3) under adversarial inputs
* Newton's method quadratic convergence and basin-of-attraction sensitivity
* Empirical verification of Monte Carlo standard error scaling ($\sigma / \sqrt{n}$)
* Ridge $\lambda$ bias–variance decomposition and generalization curves across sample sizes
* Character-LM architecture comparisons (bigram vs. MLP vs. hierarchical WaveNet) & tiny-GPT head/context/residual ablations
* $k$-means++ initialization variance (100 seeds) and PCA eigendecomposition vs. SVD numerical agreement

**Technical Paper Summaries & Critiques:**

* Bengio et al. (2003) — *A Neural Probabilistic Language Model*
* Ioffe & Szegedy (2015) — *Batch Normalization*
* Kingma & Ba (2015) / Loshchilov & Hutter (2017) — *Adam & Decoupled Weight Decay (AdamW)*
* Ba et al. (2016) — *Layer Normalization*
* Amodei et al. (2016) — *Concrete Problems in AI Safety*
* Vaswani et al. (2017) — *Attention Is All You Need*
* Radford et al. (2019) — *Language Models are Unsupervised Multitask Learners (GPT-2)*

</details>

<details> <summary><b>Earlier Applied ML & Data Pipelines</b></summary> <br/>

* **[titanic-survival-ml](https://github.com/amanml2026/titanic-survival-ml)** — End-to-end tabular pipeline: cleaning, feature engineering, cross-validation, and model comparison (`Python`, `Pandas`, `scikit-learn`).
* **[sales-analysis-dashboard](https://github.com/amanml2026/sales-analysis-dashboard)** — Exploratory data analysis and visual reporting pipeline (`Python`, `Pandas`, `Matplotlib`).

</details>

<br/>

## Technical Stack

<div align="center">

| Layer | Technologies |
| :--- | :--- |
| **Languages** |  |
| **Deep Learning & Interpretability** |  |
| **Numerical & Classical ML** |  |
| **Visualization & Tooling** |  |
| **Systems & Reproducibility** |  |

</div>

<br/>

## Formal Foundations & Credentials

| Program / Credential | Institution |
| :--- | :--- |
| **BS in Data Science and Applications** | Indian Institute of Technology Madras (IITM) |
| **Technical AI Alignment Fundamentals** | BlueDot Impact |
| [CS50x: Introduction to Computer Science](https://www.google.com/search?q=./Certificates/CS50x.pdf) | Harvard University |
| [Supervised Machine Learning: Regression and Classification](https://www.google.com/search?q=./Certificates/supervised_ml_certificate_coursera.pdf) | DeepLearning.AI & Stanford University |
| [Google Cloud AI](https://www.google.com/search?q=./Certificates/Google_Cloud_AI.pdf) | Google Cloud |
| [Microsoft Generative AI](https://www.google.com/search?q=./Certificates/Microsoft_GenerativeAI.pdf) | Microsoft |
| [Mathematics for Data Science](https://www.google.com/search?q=./Certificates/SkillUp_Math_for_DS.pdf) | SkillUp by Simplilearn |

<br/>

## GitHub Telemetry

<div align="center">

<img src="https://github-readme-stats.vercel.app/api?username=amanml2026&show_icons=true&hide_border=true&count_private=true&bg_color=0d1117&title_color=58a6ff&icon_color=58a6ff&text_color=c9d1d9" alt="GitHub Stats" height="165" /> <img src="https://github-readme-stats.vercel.app/api/top-langs/?username=amanml2026&layout=compact&hide_border=true&bg_color=0d1117&title_color=58a6ff&text_color=c9d1d9" alt="Top Languages" height="165" />

<br/>

<img src="https://github-readme-activity-graph.vercel.app/graph?username=amanml2026&bg_color=0d1117&color=58a6ff&line=1f6feb&point=f0f6fc&area=true&area_color=1f6feb&hide_border=true" alt="Contribution Activity Graph" width="100%" />

</div>

<br/>

<div align="center">

<sub>Open to research collaborations, mechanistic interpretability discussions, and open-source ML systems work.</sub>

<br/>

   

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1f2937,50:161b22,100:0d1117&height=95&section=footer" width="100%" alt="Footer Wave" />

</div>