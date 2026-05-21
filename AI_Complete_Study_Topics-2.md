# AI / Generative AI / Agentic AI — Complete Study Topics Reference
> Every topic and subtopic you need to study, read, and make notes on. Organized by phase and subject area.

---

## HOW TO USE THIS FILE
- Work through each section in order — each phase builds on the previous
- For each topic, read about it, understand it, then make notes in your own words
- Topics marked 🔴 are **non-negotiable critical** — understand these deeply
- Topics marked 🟡 are **strongly important** for a well-rounded understanding
- Topics marked 🟢 are **advanced** — come back to these after the basics are solid

---

---

# PHASE 0 — PYTHON & TOOLS

## 0.1 Python Language Fundamentals
- Variables, data types (int, float, str, list, tuple, dict, set)
- Control flow: if/elif/else, for loops, while loops
- Functions: defining, calling, return values
- Lambda functions (anonymous functions)
- Decorators — how they work, writing your own
- List comprehensions, dict comprehensions, set comprehensions
- Generators and iterators — `yield`, `next()`, lazy evaluation
- `*args` and `**kwargs` — flexible function signatures
- Context managers — `with` statement, `__enter__` / `__exit__`
- f-strings and string formatting methods
- Exception handling — `try / except / finally`, creating custom exceptions
- Difference in exception handling between Python and Java

## 0.2 Python Data Utilities
- File I/O — reading and writing CSV, JSON, plain text files at scale
- `pathlib` — modern file system operations (vs `os.path`)
- `collections` module: `Counter`, `defaultdict`, `OrderedDict`, `deque`
- `itertools` module: `chain`, `product`, `combinations`, `permutations`, `groupby`
- `functools` module: `partial`, `reduce`, `lru_cache`
- Type hints — `int`, `str`, `List[X]`, `Dict[K,V]`, `Optional[X]`, `Union`
- Dataclasses — `@dataclass` decorator, replacing Java POJOs

## 0.3 Python Performance & Concurrency
- Why Python is slow but AI workloads are fast (NumPy/CUDA offload)
- The GIL (Global Interpreter Lock) — what it is, why it matters
- Profiling tools: `cProfile`, `line_profiler`, `memory_profiler`
- Multiprocessing vs multithreading in Python — when to use which
- `asyncio` — async/await syntax, event loop, coroutines, async data loading

## 0.4 Python Ecosystem & Environment
- `pip`, `conda`, `virtualenv`, `pyenv` — what each does, when to use which
- `requirements.txt` vs `pyproject.toml`
- Jupyter notebooks — what they are, keyboard shortcuts, best practices
- JupyterLab vs classic Jupyter
- Google Colab — free GPU access, how to mount Drive, runtime types
- Magic commands: `%timeit`, `%prun`, `%matplotlib inline`, `%%time`
- Papermill — parameterized notebook execution

## 0.5 Development Tools & Code Quality
- Black — auto code formatter
- isort — import sorting
- flake8 / pylint — linting tools
- mypy — static type checking
- pre-commit hooks — what they are and how to set up
- VS Code extensions for Python: Pylance, Jupyter, Python
- Remote development via SSH on GPU servers
- DVC (Data Version Control) — versioning datasets and models like code
- Git LFS — storing large files in Git

---

---

# PHASE 1 — MATHEMATICS

## 1.1 Linear Algebra 🔴

### Vectors
- Vector representation and geometric interpretation
- Vector addition and scalar multiplication
- Dot product — algebraic definition and geometric meaning (angle, projection)
- Vector norms: L1 norm, L2 norm (Euclidean), L∞ norm
- Unit vectors and normalization
- Orthogonality — when two vectors are orthogonal, orthonormal sets
- Vector projections

### Matrices
- Matrix notation and representation
- Matrix addition, scalar multiplication
- Matrix multiplication — row × column rule (NOT element-wise)
- Element-wise (Hadamard) product — when it is used
- Matrix transpose and its properties
- Symmetric matrices — definition and where they appear
- Identity matrix
- Matrix inverse — when it exists, how to compute
- Determinant — geometric meaning as area/volume scaling factor
- Rank of a matrix — definition and how to find it
- Trace of a matrix

### Systems of Linear Equations
- Writing a system as Ax = b
- Gaussian elimination algorithm
- Row echelon form and reduced row echelon form
- Null space (kernel) of a matrix
- Column space (image) of a matrix
- Row space of a matrix
- Linear independence — definition and how to check
- Basis and dimension of a vector space

### Eigenvalues and Eigenvectors 🔴
- Definition: Av = λv
- Geometric interpretation — directions unchanged by transformation
- Characteristic polynomial: det(A - λI) = 0
- Eigendecomposition: A = QΛQ⁻¹
- Diagonalization — when a matrix is diagonalizable
- Why this matters in AI: PCA, covariance matrices, understanding attention patterns

### Singular Value Decomposition (SVD) 🔴
- SVD formula: A = UΣVᵀ — what U, Σ, V each represent
- Singular values vs eigenvalues — the difference
- Relationship between SVD and eigendecomposition
- Low-rank approximation using SVD
- Applications: PCA, matrix compression, LoRA (low-rank adaptation of LLMs)
- Why LoRA works — explained through the lens of SVD

### Special Matrices
- Orthogonal matrices — Q where QᵀQ = I
- Positive definite matrices — xᵀAx > 0 for all non-zero x
- Covariance matrices — structure, why they are positive semi-definite
- Sparse matrices — storing and computing with mostly-zero matrices

### Tensor Algebra
- Tensors as generalization: scalar (0D), vector (1D), matrix (2D), tensor (3D+)
- Tensor reshaping and transposing
- Broadcasting rules — how NumPy/PyTorch extend operations across dimensions
- Einsum notation (`np.einsum`) — the Swiss Army knife of tensor operations
- Batch dimensions — how neural networks process batches simultaneously

---

## 1.2 Calculus & Optimization 🔴

### Single-Variable Calculus
- Limits and continuity
- Derivatives — definition as a limit
- Differentiation rules: power rule, product rule, quotient rule, chain rule
- Higher-order derivatives (second derivative and its meaning)
- Taylor series expansion — why it matters for approximations in AI
- Integration — basic anti-derivatives (less critical but needed)

### Multivariable Calculus 🔴
- Partial derivatives — derivative with respect to one variable, holding others fixed
- Gradient vector — collects all partial derivatives, points in direction of steepest ascent
- Directional derivative — rate of change in an arbitrary direction
- Jacobian matrix — matrix of all partial derivatives (maps inputs to outputs)
- Hessian matrix — second-order partial derivatives, used in second-order optimization
- Critical points: local minima, local maxima, saddle points
- How to classify critical points using the Hessian

### The Chain Rule & Backpropagation 🔴
- Chain rule for single-variable: d/dx[f(g(x))] = f'(g(x))·g'(x)
- Chain rule for multivariable functions — generalized form
- Computational graphs — representing expressions as directed acyclic graphs
- Forward pass — computing the output
- Backward pass — computing gradients using the chain rule
- Automatic differentiation (autograd) — how PyTorch implements this
- Implementing backpropagation by hand on a simple 2-layer network

### Gradient Descent & Optimizers 🔴
- Gradient descent algorithm — update rule: θ ← θ - α∇L
- Learning rate α — effect of too high, too low, Goldilocks zone
- Batch Gradient Descent vs Stochastic Gradient Descent (SGD) vs Mini-batch SGD
- Momentum (Polyak) — accumulating velocity to smooth updates
- Nesterov Accelerated Gradient (NAG) — look-ahead momentum
- AdaGrad — per-parameter adaptive learning rates (problem: learning rate vanishes)
- RMSProp — fixes AdaGrad's vanishing learning rate using exponential moving average
- Adam optimizer 🔴 — combines momentum + RMSProp (most widely used)
- AdamW — Adam with decoupled weight decay (used in GPT, BERT, LLaMA)
- AdaFactor — memory-efficient Adam (used in T5, Gemini)
- Learning rate schedules: step decay, cosine annealing, linear warmup + cosine decay
- OneCycleLR schedule

### Loss Landscapes
- Why neural network loss landscapes are high-dimensional
- Local minima vs global minima — less of a problem in practice than thought
- Saddle points — the actual obstacle in deep learning optimization
- Loss surface visualization techniques (2D slices, random direction plots)
- Sharpness-Aware Minimization (SAM) — finding flatter minima

### Convex Optimization
- Convex sets — definition and geometric intuition
- Convex functions — definition, Jensen's inequality
- Why convex optimization is "easy" (any local minimum is global)
- Why deep learning is non-convex — and why it still works
- Lagrangians and constrained optimization
- KKT (Karush-Kuhn-Tucker) conditions

---

## 1.3 Probability & Statistics 🔴

### Probability Fundamentals
- Sample space, events, probability axioms (non-negativity, normalization, additivity)
- Conditional probability: P(A|B) = P(A∩B)/P(B)
- Bayes' theorem 🔴: P(A|B) = P(B|A)·P(A) / P(B)
- Law of total probability
- Independence: P(A∩B) = P(A)·P(B)
- Conditional independence — critical for graphical models
- Joint, marginal, and conditional distributions

### Random Variables
- Discrete vs continuous random variables
- Probability mass function (PMF) for discrete variables
- Probability density function (PDF) for continuous variables
- Cumulative distribution function (CDF)
- Expected value E[X] — definition and properties
- Variance Var(X) = E[(X - μ)²]
- Standard deviation
- Covariance Cov(X,Y) — measuring linear relationship between two variables
- Correlation coefficient ρ — normalized covariance in [-1, 1]

### Key Probability Distributions 🔴
- Bernoulli — single binary outcome, parameter p
- Binomial — number of successes in n trials
- Multinomial — generalization to k outcomes (softmax outputs are multinomial)
- Gaussian / Normal distribution 🔴 — bell curve, defined by μ and σ²
- Multivariate Gaussian — correlations between features, covariance matrix
- Poisson — count data, events per unit time/area
- Exponential — waiting time between events
- Beta distribution — distribution over probabilities p ∈ [0,1]
- Dirichlet distribution — distribution over categorical distributions (used in topic models)
- Cauchy distribution — heavy tails, no mean or variance

### Information Theory 🔴
- Entropy: H(X) = -Σ p(x) log p(x) — measures uncertainty/information content
- Cross-entropy: H(P,Q) = -Σ P(x) log Q(x) — this IS the standard loss for classification and language modeling
- KL Divergence: D_KL(P||Q) = Σ P(x) log[P(x)/Q(x)] — asymmetric measure of distribution difference, used in VAEs and RLHF
- Mutual Information: I(X;Y) = H(X) - H(X|Y) — shared information between variables
- Bits vs nats (log base 2 vs natural log)
- Why language modeling = minimizing cross-entropy = maximizing log-likelihood

### Statistical Estimation
- Maximum Likelihood Estimation (MLE) 🔴 — training a neural network IS MLE
- Maximum A Posteriori (MAP) estimation — MLE with a prior
- Bayesian inference — updating beliefs with evidence
- Bias-variance tradeoff — systematic error vs sensitivity to training data
- Overfitting: low training error, high test error (high variance)
- Underfitting: high training error, high test error (high bias)

### Hypothesis Testing
- Null hypothesis H₀ and alternative hypothesis H₁
- p-values — probability of seeing data at least this extreme under H₀
- Confidence intervals — range of plausible values for a parameter
- A/B testing — how to evaluate AI systems and model changes
- Multiple testing corrections — Bonferroni correction, FDR

### Sampling Methods
- Monte Carlo methods — approximating expectations via random samples
- Markov Chain Monte Carlo (MCMC) — sampling from complex distributions
- Importance sampling — re-weighting samples from a different distribution
- Connection to diffusion models and probabilistic inference

---

## 1.4 Discrete Math & Algorithms (AI-relevant)
- Graph theory fundamentals — nodes, edges, directed vs undirected, weighted graphs
- Knowledge graphs — representing structured knowledge as graphs
- Graph Neural Networks (GNNs) — brief overview of why graphs matter
- Combinatorics — counting, permutations, combinations (used in beam search)
- Big-O complexity — understanding the cost of training and inference operations
- Hash tables and approximate nearest neighbor (ANN) search
- Dynamic programming — applied to sequence models, CTC loss
- Tree structures — parse trees, decision trees, hierarchical structures

---

---

# PHASE 2 — CLASSICAL MACHINE LEARNING

## 2.1 The Machine Learning Paradigm

### Core Concepts
- Definition of machine learning — systems that learn patterns from data
- The three ingredients: data, model (hypothesis class), loss function + optimizer
- Generalization — the central goal: doing well on unseen data
- Training set, validation set, test set — purpose of each split
- Distribution shift — when test data comes from a different distribution than training
- i.i.d. assumption — independent and identically distributed samples

### Types of Learning
- Supervised learning — labeled data → prediction
- Unsupervised learning — finding structure in unlabeled data
- Self-supervised learning 🔴 — creating labels from the data itself (powers LLMs)
- Reinforcement learning — agents learning via rewards and penalties
- Semi-supervised learning — few labels + many unlabeled examples
- Zero-shot and few-shot learning — generalizing with minimal examples

### Bias-Variance Tradeoff
- Bias — systematic error from overly simplistic model assumptions
- Variance — sensitivity to fluctuations in training data
- Underfitting (high bias) — model too simple
- Overfitting (high variance) — model memorizes training data
- How model complexity relates to bias and variance
- Double descent phenomenon — why deep learning seems to violate the tradeoff

### Model Evaluation
- Classification metrics: accuracy, precision, recall, F1-score, AUC-ROC
- Regression metrics: MSE, RMSE, MAE, R²
- Confusion matrix — TP, FP, TN, FN
- K-fold cross-validation, stratified k-fold, leave-one-out (LOOCV)
- Calibration — do predicted probabilities match actual frequencies?

---

## 2.2 Linear Models

### Linear Regression
- Ordinary least squares (OLS) objective
- Closed-form solution (normal equations): θ = (XᵀX)⁻¹Xᵀy
- Gradient descent solution — when to prefer over closed form
- Model assumptions: linearity, homoscedasticity, normality of residuals
- Multiple linear regression with several features
- Polynomial features — modeling nonlinearity with a linear model
- Feature scaling: standardization (z-score) vs min-max normalization

### Regularization
- Why regularization is needed — preventing overfitting
- L2 regularization (Ridge) — adds λ‖θ‖² to loss, shrinks weights toward zero
- L1 regularization (Lasso) — adds λ‖θ‖₁ to loss, produces sparse solutions
- Elastic Net — combination of L1 and L2
- Geometric interpretation: constraining weights to a ball
- Bias-variance view: regularization increases bias, decreases variance

### Logistic Regression
- Binary classification problem — predicting probabilities
- Sigmoid function σ(x) = 1/(1+e⁻ˣ) — squashes output to (0,1)
- Binary cross-entropy loss (log-loss)
- Decision boundary — hyperplane in feature space
- Multi-class: softmax function, categorical cross-entropy

### Support Vector Machines (SVMs)
- Maximum margin classifier — finding the widest separation between classes
- Support vectors — the training examples that define the margin
- Hard margin vs soft margin (allowing misclassifications with penalty C)
- Kernel trick — projecting to higher dimensions without computing the projection
- Common kernels: linear, polynomial, RBF (radial basis function)
- When SVMs are still competitive vs deep learning

---

## 2.3 Tree-Based Methods

### Decision Trees
- How a decision tree splits data — information gain, Gini impurity
- Entropy and information gain — the math behind splitting criteria
- Gini impurity — faster to compute, often similar results to entropy
- Building a tree: recursive binary splitting
- Stopping criteria: max depth, min samples per leaf, min impurity decrease
- Pruning — post-hoc simplification to reduce overfitting
- Feature importance from decision trees

### Ensemble Methods
- Bagging (Bootstrap Aggregating) — train many trees on bootstrapped subsets, aggregate
- Random Forest — bagging + random feature selection at each split
- Feature importance in Random Forests
- Out-of-bag (OOB) error estimation
- Boosting — iteratively fit models to residuals of previous models
- AdaBoost — adaptive boosting, re-weights misclassified examples
- Gradient Boosting — gradient descent in function space
- XGBoost — regularized gradient boosting, used in competitive ML
- LightGBM — histogram-based, memory-efficient gradient boosting
- When gradient boosting beats neural networks (tabular data)

---

## 2.4 Unsupervised Learning

### Clustering
- K-Means algorithm — iterative assignment + centroid update
- K-Means initialization: random vs K-Means++ (better initialization)
- Choosing K — elbow method, silhouette score
- DBSCAN — density-based clustering, handles arbitrary shapes and noise
- Hierarchical clustering — agglomerative (bottom-up) and divisive (top-down)
- Gaussian Mixture Models (GMM) — soft clustering with probabilistic assignments

### Dimensionality Reduction
- The curse of dimensionality — why high dimensions are hard
- Principal Component Analysis (PCA) 🔴 — finding directions of maximum variance
  - Derivation via SVD
  - Explained variance ratio
  - Choosing number of components
  - Visualizing high-dimensional data in 2D/3D
- t-SNE — non-linear dimensionality reduction for visualization
- UMAP — faster, better-preserving topology than t-SNE
- Autoencoders — neural network approach to dimensionality reduction

---

## 2.5 Probabilistic Models & Bayesian Learning

### Naive Bayes
- Bayes' theorem for classification
- Naive independence assumption — why it's "naive"
- Gaussian Naive Bayes for continuous features
- Multinomial Naive Bayes for text (bag-of-words)
- Bernoulli Naive Bayes for binary features
- Laplace smoothing — handling unseen features

### Gaussian Processes (brief overview)
- Non-parametric probabilistic approach
- Kernel functions define similarity between points
- Useful for small datasets and uncertainty quantification

---

---

# PHASE 3 — DEEP LEARNING FUNDAMENTALS

## 3.1 Neural Network Basics

### The Perceptron & Multilayer Perceptrons
- The perceptron — single neuron, step activation function
- Limitations of single perceptron — cannot solve XOR
- Multilayer Perceptron (MLP) — stacking layers to solve non-linear problems
- Input layer, hidden layers, output layer
- Feedforward computation (forward pass)
- Universal approximation theorem — a single hidden layer with enough neurons can approximate any function

### Activation Functions 🔴
- Sigmoid σ(x) = 1/(1+e⁻ˣ) — squashes to (0,1), used in output for binary classification
- Tanh — squashes to (-1,1), zero-centered unlike sigmoid
- ReLU (Rectified Linear Unit) f(x) = max(0,x) — most widely used hidden activation
- Dying ReLU problem — neurons that get stuck at zero gradient
- Leaky ReLU — small slope for negative values, fixes dying ReLU
- ELU (Exponential Linear Unit)
- GELU (Gaussian Error Linear Unit) 🔴 — used in BERT, GPT, modern transformers
- SiLU / Swish — self-gated activation
- SwiGLU 🔴 — used in LLaMA, Mistral, Gemma
- Softmax — converts raw scores (logits) to probabilities that sum to 1

### Loss Functions
- MSE (Mean Squared Error) — regression tasks
- Cross-entropy loss — classification tasks
- Binary cross-entropy (BCE) — binary classification
- Categorical cross-entropy — multi-class classification (with softmax)
- Hinge loss — SVM-style margin loss
- Huber loss — robust regression, less sensitive to outliers

### Backpropagation 🔴
- Backpropagation algorithm — applying chain rule through computational graph
- Forward pass: compute activations layer by layer
- Backward pass: compute gradients from output back to input
- Gradient flow — how gradients travel through activations, weights
- Implementing backpropagation manually for a 2-layer network
- How PyTorch autograd handles this automatically

---

## 3.2 Training Neural Networks

### Weight Initialization
- Why initialization matters — affect gradient flow at the start
- Zero initialization — why it fails (symmetry problem)
- Random initialization — variance scales
- Xavier / Glorot initialization — designed for sigmoid/tanh activations
- He / Kaiming initialization 🔴 — designed for ReLU activations
- Orthogonal initialization — for RNNs

### Normalization Techniques 🔴
- Batch Normalization (BatchNorm) — normalize activations per mini-batch
  - Training behavior vs inference behavior
  - Learnable parameters γ and β (scale and shift)
  - Why it helps: smoother loss landscape, allows higher learning rates
  - Problem: depends on batch size
- Layer Normalization (LayerNorm) 🔴 — normalize across features (not batch)
  - Used in transformers and any sequence model
  - Works correctly with any batch size, including batch size = 1
- RMSNorm — simplified LayerNorm without mean subtraction (used in LLaMA)
- Group Normalization — normalize over groups of channels (used in vision)
- Pre-norm vs Post-norm in transformers — difference in stability

### Regularization Techniques
- Dropout — randomly zero out units during training, reduces co-adaptation
  - Inverted dropout — scale remaining units at training time
  - Dropout at inference time — use full network
- L1 and L2 weight regularization applied to deep networks
- Data augmentation — artificially expanding training data
- Early stopping — stopping training when validation loss stops improving
- Label smoothing — replacing hard 0/1 labels with soft targets

### Training Tricks
- Gradient clipping — capping gradient norm to prevent exploding gradients
- Learning rate warmup — gradually increase LR at the start of training
- Gradient accumulation — simulate larger batch sizes with limited GPU memory
- Mixed precision training (FP16 / BF16) — faster training, less memory
- Curriculum learning — start with easy examples, progress to hard

---

## 3.3 Convolutional Neural Networks (CNNs)

### Convolution Operation
- 2D convolution — sliding filter over image, computing dot products
- Kernel / filter — the learned weights
- Stride — step size of the sliding window
- Padding — zero-pad borders to control output size (SAME vs VALID)
- Feature maps — output of applying a filter to an input
- Receptive field — the input region that influences a given output neuron

### CNN Architecture Components
- Convolutional layer — learns local features
- Pooling layers — Max Pooling, Average Pooling — spatial downsampling
- Flattening — converting feature maps to a vector for fully-connected layers
- Fully connected (dense) layers at the end

### Classic CNN Architectures 🔴
- LeNet — first CNN, handwritten digit recognition
- AlexNet — deep learning's "ImageNet moment" (2012)
- VGG — very deep networks with small 3×3 filters
- GoogLeNet / Inception — inception modules, parallel convolutions of different sizes
- ResNet 🔴 — residual connections, enabled training of 100+ layer networks
  - Residual connection: y = F(x) + x — adding input to output
  - Why it works: gradient highway through the skip connection
  - ResNet-18, ResNet-50, ResNet-101 variants
- DenseNet — every layer connected to every subsequent layer

### Transfer Learning with CNNs
- Pretrained ImageNet models as feature extractors
- Fine-tuning — unfreeze later layers, train on new task
- When to fine-tune all layers vs only the head

---

## 3.4 Recurrent Neural Networks (RNNs)

### Vanilla RNNs
- Sequential processing — hidden state carried forward in time
- Unrolling an RNN through time
- Weight sharing across time steps
- Forward pass and BPTT (Backpropagation Through Time)
- Vanishing gradient problem — gradients shrink exponentially over time steps
- Exploding gradient problem — gradients grow exponentially (fixed with clipping)

### LSTM (Long Short-Term Memory) 🔴
- Cell state — long-term memory
- Hidden state — short-term / working memory
- Forget gate — what to erase from cell state
- Input gate — what new information to write to cell state
- Output gate — what to read from cell state
- Peephole connections (variant)

### GRU (Gated Recurrent Unit)
- Simplified LSTM with two gates (update gate, reset gate)
- Often competitive with LSTM with fewer parameters
- Update gate — how much of old state to keep
- Reset gate — how much of old state to use for new candidate

### Sequence-to-Sequence Models and Attention
- Encoder-decoder RNN architecture for translation / summarization
- Bottleneck problem — entire input compressed into one fixed vector
- Attention mechanism (Bahdanau, 2015) — let decoder look at all encoder states
- Bahdanau (additive) attention
- Luong (dot-product) attention
- How attention solved the information bottleneck — direct predecessor of transformers

---

## 3.5 The Transformer Architecture 🔴🔴🔴
> The most important architecture in all of modern AI.

### Self-Attention Mechanism 🔴
- Query (Q), Key (K), Value (V) — three projections of the input
- Attention score: QKᵀ — how much each position attends to every other
- Scaled dot-product attention: softmax(QKᵀ / √dₖ) · V
- Why we scale by √dₖ — prevents large dot products from pushing softmax to near-zero gradients
- Attention as information retrieval — query looks up keys, retrieves values
- Attention weights (maps) — interpretable view of what attends to what

### Multi-Head Attention 🔴
- Why multiple heads — different heads can attend to different representation subspaces
- Splitting input into h heads, attend independently, concatenate outputs
- Head dimension = model_dim / num_heads
- Projection matrices Wq, Wk, Wv per head, Wo for output

### Positional Encoding 🔴
- Problem: self-attention is permutation-invariant — order is lost
- Sinusoidal positional encoding (original "Attention Is All You Need" paper)
- Learned positional embeddings (used in BERT)
- Relative positional encoding — encoding relative distances, not absolute positions
- RoPE (Rotary Position Embedding) 🔴 — rotating Q and K vectors by position angle
  - Mathematical derivation
  - Why RoPE enables better length extrapolation
  - Used in LLaMA, Mistral, GPT-NeoX
- ALiBi (Attention with Linear Biases) — used in BLOOM
- YaRN — technique to extend context length beyond training length

### Feed-Forward Network (FFN) in Transformer 🔴
- Position-wise FFN: two linear layers with an activation in between
- Typical expansion ratio: hidden_dim = 4 × model_dim
- Interpretation: FFN as a key-value memory store
- SwiGLU variant used in LLaMA, Mistral, Gemma

### Layer Normalization in Transformers
- Pre-norm vs Post-norm 🔴
  - Original transformer: post-norm (after residual)
  - Modern LLMs (GPT-3, LLaMA, Mistral): pre-norm (more training stable)
- RMSNorm — simplified LayerNorm, no mean subtraction, only scale

### Residual Connections 🔴
- Formula: output = x + Sublayer(x)
- Why they help: gradient highway, enables very deep networks
- Connection to ResNet — same idea applied to sequential architectures

### Full Transformer Block
- Pre-norm variant: LayerNorm → Multi-Head Attention → Residual → LayerNorm → FFN → Residual
- How multiple blocks stack to form the full model

### Encoder-Only Transformers (BERT family)
- Bidirectional attention — every position sees every other position
- Masked Language Modeling (MLM) pretraining objective — predict [MASK] tokens
- Next Sentence Prediction (NSP) pretraining task
- Applications: classification, NER, question answering, embeddings
- Key models: BERT, RoBERTa (no NSP, better training), ALBERT (parameter sharing), DeBERTa

### Decoder-Only Transformers (GPT family) 🔴
- Causal (autoregressive) attention — each position only sees past positions
- Causal attention mask implementation — upper-triangular mask
- Pretraining objective: next token prediction
- Autoregressive text generation — how tokens are generated one by one
- Key models: GPT-2, GPT-3, GPT-4, LLaMA, Mistral, Claude, Gemini

### Encoder-Decoder Transformers (T5 family)
- Encoder processes the input with bidirectional attention
- Decoder generates output, attending to encoder states via cross-attention
- Cross-attention — decoder queries attend to encoder keys and values
- Applications: translation, summarization, question answering
- Key models: T5, BART, mT5

### Attention Efficiency & Variants 🔴
- Full attention: O(n²) memory and compute — quadratic in sequence length
- Sparse attention — attend to only a subset of positions (Big Bird, Longformer)
- Linear attention approximations — replacing softmax with kernel functions
- FlashAttention 🔴 — IO-aware exact attention
  - Memory tiling: recomputes attention in blocks to avoid storing full n×n matrix
  - Kernel fusion: combines multiple operations into one GPU kernel
  - Result: same mathematical output, 2–4× faster, less memory
  - FlashAttention-2 and FlashAttention-3 variants
- Multi-Query Attention (MQA) — single shared K,V heads across all Q heads
- Grouped-Query Attention (GQA) 🔴 — groups of Q heads share K,V heads
  - Used in LLaMA 2, LLaMA 3, Mistral
- Sliding Window Attention — attend only to nearby tokens (used in Mistral)

---

## 3.6 PyTorch 🔴

### Tensors & Autograd
- Tensor creation: `torch.tensor`, `torch.zeros`, `torch.ones`, `torch.randn`
- Tensor operations: arithmetic, reshaping, slicing, indexing
- `requires_grad=True` — enabling gradient tracking
- `.backward()` — computing gradients
- `.grad` — accessing computed gradients
- Computation graph — dynamic (PyTorch) vs static (TensorFlow 1.x)
- `torch.no_grad()` — disabling gradient tracking for inference

### Building Models with `nn.Module`
- `nn.Module` — base class for all neural networks
- `__init__` and `forward` methods
- Common layers: `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`
- Container modules: `nn.ModuleList`, `nn.ModuleDict`, `nn.Sequential`
- Custom layers by subclassing `nn.Module`
- Weight sharing between layers

### Training Loop
- `torch.utils.data.Dataset` — custom dataset class (`__len__`, `__getitem__`)
- `torch.utils.data.DataLoader` — batching, shuffling, parallel loading
- Collate functions for variable-length sequences
- Optimizer setup: `optim.Adam(model.parameters(), lr=...)`
- Training loop structure: zero grad → forward → loss → backward → step
- `model.train()` vs `model.eval()` — enabling/disabling dropout and batchnorm

### Performance & Memory
- Automatic Mixed Precision (AMP) with `torch.cuda.amp` 🔴
  - `autocast` context manager
  - `GradScaler` for loss scaling
  - FP16 vs BF16 — why BF16 is preferred for LLM training (better numerical range)
- `torch.compile()` — PyTorch 2.0+ compilation for faster execution
- Gradient checkpointing 🔴 — trade compute for memory by recomputing activations
- `torch.cuda.memory_summary()` — profiling GPU memory

### Distributed Training 🔴
- `DataParallel` — simple multi-GPU (deprecated, avoid)
- `DistributedDataParallel (DDP)` — correct multi-GPU approach, gradient synchronization
- `FSDP` (Fully Sharded Data Parallelism) 🔴 — shard model weights, gradients, optimizer states across GPUs
- Data parallelism vs model parallelism vs tensor parallelism — definitions and tradeoffs
- DeepSpeed ZeRO stages 0, 1, 2, 3 — progressive sharding

---

---

# PHASE 4 — LARGE LANGUAGE MODELS (LLMs)

## 4.1 Language Modeling Theory 🔴

### What is a Language Model?
- A probability distribution over sequences of tokens
- Chain rule factorization: P(w₁,...,wₙ) = Π P(wᵢ | w₁,...,wᵢ₋₁)
- Next token prediction as the pretraining objective
- Why next-token prediction leads to general intelligence — emergent capabilities

### Tokenization 🔴
- Why we don't use raw characters or whitespace-split words
- Byte Pair Encoding (BPE) algorithm 🔴
  - Start with character vocabulary
  - Iteratively merge most frequent adjacent pairs
  - Until vocabulary reaches target size
  - Used in GPT-2, GPT-3, LLaMA
- WordPiece — BERT's tokenization method (similar to BPE but different merge criterion)
- SentencePiece — language-agnostic, no pre-tokenization required
- Unigram Language Model tokenization — probabilistic approach
- Vocabulary size tradeoffs: 32K vs 64K vs 128K
- Special tokens: [BOS] (beginning of sequence), [EOS] (end), [PAD], [SEP], [CLS], [MASK]
- Implement BPE from scratch — Andrej Karpathy's `minbpe` tutorial

### Evaluation Metrics for Language Models
- Perplexity — e^(cross-entropy), lower is better
- Relationship between perplexity and bits-per-character
- BLEU score — precision-based metric for translation quality
- ROUGE score — recall-based metric for summarization quality
- BERTScore — semantic similarity using embeddings
- Human evaluation — gold standard, but expensive
- Benchmark suites: MMLU, HellaSwag, TruthfulQA, HumanEval, GSM8K, BigBench, MATH

---

## 4.2 Scaling Laws 🔴

### Kaplan et al. Scaling Laws (OpenAI, 2020)
- Paper: "Scaling Laws for Neural Language Models"
- Loss scales as a power law with: N (parameters), D (dataset tokens), C (compute)
- Key finding: more parameters + more data = predictably better models
- Optimal compute allocation: split roughly equally between N and D

### Chinchilla Scaling Laws (DeepMind, 2022) 🔴
- Paper: "Training Compute-Optimal Large Language Models"
- Finding: Kaplan's models were undertrained — increase data, not just parameters
- Chinchilla optimal ratio: approximately 20 tokens per parameter
- Example: 7B model → train on ≥ 140B tokens minimum
- Impact: every modern open model (LLaMA, Mistral) now follows Chinchilla scaling

### Emergent Capabilities
- Paper: "Emergent Abilities of Large Language Models" (Google, 2022)
- Capabilities that appear suddenly at scale — not predicted by extrapolation
- Examples: few-shot learning, chain-of-thought reasoning, arithmetic
- Debate: are emergence effects real or artifacts of evaluation metrics?

### Inference-Time Scaling (Test-Time Compute) 🔴
- Paper: "Scaling LLM Test-Time Compute" (DeepMind, 2024)
- More compute at inference = better answers (not just training)
- OpenAI o1/o3, DeepSeek-R1 — thinking models leveraging this
- Chain-of-thought as inference-time compute allocation
- Best-of-N sampling with a reward model
- Process Reward Models (PRMs) vs Outcome Reward Models (ORMs)

---

## 4.3 Pretraining at Scale

### Data Collection and Curation 🔴
- Common Crawl — the foundation of most LLM training data
- Web data quality filtering pipeline:
  - Language identification (fasttext)
  - Deduplication: MinHash (near-duplicate), exact dedup
  - Quality filters: perplexity-based, classifier-based
  - Safety/toxicity filters
- High-quality data sources: books, Wikipedia, academic papers, code
- Data mixing ratios — how much web vs books vs code
- Key open datasets: The Pile (EleutherAI), RedPajama, Dolma, FineWeb
- Data contamination — training data containing benchmark answers

### Pretraining Objectives
- Causal language modeling (CLM) — GPT-style, predict next token
- Masked language modeling (MLM) — BERT-style, predict [MASK] tokens
- Prefix language modeling — T5-style span masking
- Which objective is best for which downstream use

### Training Infrastructure 🔴
- Mixed precision training: BF16 weights, FP32 optimizer states
- Gradient checkpointing — trade compute for memory
- Tensor parallelism — split weight matrices across GPUs (within a node)
- Pipeline parallelism — split layers across nodes
- Data parallelism — split batches across replicas
- 3D parallelism — all three combined (used for 100B+ models)
- Megatron-LM — tensor and pipeline parallel framework
- DeepSpeed ZeRO — memory-efficient distributed training
- Context parallelism — for long-context training

### Training Stability 🔴
- Loss spikes during training — causes and recovery strategies
- Gradient norm monitoring — detecting instability
- Checkpoint averaging — weight averaging over multiple checkpoints
- µP (maximal update parameterization) — transferring hyperparameters from small to large models

### Key Modern LLM Architectures 🔴
- **LLaMA architecture**:
  - RMSNorm instead of LayerNorm
  - SwiGLU activation function
  - RoPE positional embeddings
  - Grouped-Query Attention (LLaMA 2+)
  - No bias terms in linear layers
- **Mistral 7B**:
  - Sliding Window Attention
  - Grouped-Query Attention
  - Very compute-efficient for its size
- **Gemma (Google)**: multi-query attention, logit soft-capping
- **Phi series (Microsoft)**: small models, high-quality synthetic training data

---

## 4.4 Post-Training: Alignment & Fine-Tuning 🔴

### Instruction Fine-Tuning (IFT / SFT) 🔴
- Supervised Fine-Tuning on (instruction, response) pairs
- Common instruction data formats: Alpaca, ShareGPT, OpenChat
- LIMA paper finding: 1,000 high-quality examples beat 50,000 noisy ones
- Creating instruction datasets:
  - Human-written examples
  - Self-instruct (LLM-generated + filtered)
  - Distillation from stronger teacher models

### RLHF (Reinforcement Learning from Human Feedback) 🔴
- Paper: "Training language models to follow instructions" (OpenAI, 2022)
- Three-step process:
  1. Supervised Fine-Tuning (SFT) on human demonstrations
  2. Reward Model training from human preference pairs (chosen vs rejected)
  3. PPO (Proximal Policy Optimization) to optimize the LLM against the reward model
- Reward model architecture: LLM + scalar head → scalar reward
- KL penalty — preventing the policy from drifting too far from SFT model
- Reward hacking — model finds ways to maximize reward without improving quality
- Mode collapse — loss of response diversity

### DPO (Direct Preference Optimization) 🔴
- Paper: "Direct Preference Optimization" (Rafailov et al., 2023)
- Bypasses the explicit reward model
- Directly optimizes policy on preference pairs (chosen, rejected)
- Mathematical equivalence to RLHF under certain conditions
- Simpler, more stable than PPO — now dominant alignment approach
- DPO loss derivation from scratch

### Other Alignment Algorithms
- KTO (Kahneman-Tversky Optimization) — uses single feedback, no preference pairs needed
- ORPO — combined SFT and preference optimization in one loss
- SimPO — simplified preference optimization without reference model
- Constitutional AI (Anthropic) 🔴 — using AI feedback instead of human feedback
  - Red-teaming with AI, revising with AI, training on AI feedback
- RLAIF (RL from AI Feedback) — scalable alternative to human labelers

### Parameter-Efficient Fine-Tuning (PEFT) 🔴
- Problem: full fine-tuning a 70B model requires ~840GB GPU RAM
- **LoRA (Low-Rank Adaptation)** 🔴
  - Freeze base model weights, add low-rank matrices A and B
  - Weight update: ΔW = B·A, where B ∈ ℝ^(d×r), A ∈ ℝ^(r×k), r ≪ min(d,k)
  - Why it works — connection to SVD: model weight updates are low-rank in practice
  - Rank r hyperparameter — controls number of trainable parameters
  - Typical ranks: 4, 8, 16, 64
  - Target modules: which weight matrices to apply LoRA to
- **QLoRA** 🔴
  - LoRA applied to a 4-bit quantized base model
  - Enables fine-tuning 65B models on a single 48GB GPU
  - NF4 (NormalFloat4) quantization — optimized for normally-distributed weights
  - Double quantization — quantizing the quantization constants themselves
- DoRA — Weight-Decomposed LoRA (magnitude + direction decomposition)
- Prefix tuning — prepend trainable tokens to input
- Prompt tuning — learnable soft prompts at embedding level
- Adapter layers — small bottleneck modules inserted between transformer sub-layers

### Model Quantization 🔴
- Why quantize: reduce memory footprint, speed up inference
- Precision levels: FP32 → FP16 → BF16 → INT8 → INT4 → INT2
- Post-Training Quantization (PTQ):
  - GPTQ — row-wise quantization with second-order error minimization
  - AWQ (Activation-aware Weight Quantization) — identifies and preserves salient weights
- Quantization-Aware Training (QAT) — simulate quantization during training
- `bitsandbytes` library — 8-bit and 4-bit quantization in PyTorch

---

## 4.5 Retrieval-Augmented Generation (RAG) 🔴

### Core Motivation
- LLMs have knowledge cutoffs — stale facts
- Hallucination on specific factual queries
- Document-grounded responses for enterprise use cases
- RAG vs fine-tuning — when to use which approach

### Text Embeddings 🔴
- Dense vector representations of semantic meaning
- How they are trained: contrastive learning (positive/negative pairs)
- Cosine similarity and dot product similarity
- Key embedding models: OpenAI text-embedding-3, E5, BGE, Sentence-BERT
- Multilingual embeddings: LaBSE, mE5

### Vector Databases 🔴
- FAISS — Facebook AI Similarity Search, in-memory ANN
- Chroma — developer-friendly, open source, great for prototyping
- Pinecone — managed, production-grade
- Weaviate — hybrid keyword + vector search
- Qdrant — Rust-based, efficient
- pgvector — vector search as a PostgreSQL extension
- Approximate Nearest Neighbor (ANN) algorithms: HNSW, IVF, Product Quantization (PQ)

### RAG Pipeline Components
- Document loading and parsing
- Chunking strategies: fixed-size, recursive character text splitter, semantic chunking, document-structure-aware chunking
- Metadata filtering — filter before semantic search
- Dense retrieval — embed query, search vector DB
- Sparse retrieval (BM25) — keyword-based retrieval
- Hybrid retrieval — combine dense and sparse, reciprocal rank fusion
- Re-ranking — cross-encoder models to re-score retrieved chunks

### Advanced RAG Techniques 🟢
- HyDE (Hypothetical Document Embeddings) — generate a fake answer, embed it, retrieve similar real documents
- RAG Fusion — multiple query variants + reciprocal rank fusion
- Contextual compression — extract only relevant parts of retrieved chunks
- Multi-hop retrieval — iterative retrieval to answer complex questions
- Self-RAG — LLM decides when and what to retrieve
- CRAG (Corrective RAG) — web search fallback when retrieval quality is low
- GraphRAG (Microsoft) — knowledge graph-based retrieval

---

## 4.6 Prompting Techniques 🔴

### Basic Prompting
- Zero-shot prompting — no examples given
- One-shot prompting — one example given
- Few-shot prompting — multiple examples demonstrate the task
- System prompts — setting context and behavior for the model
- User / assistant turn structure in chat models

### Chain-of-Thought (CoT) 🔴
- Paper: "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"
- "Let's think step by step" — zero-shot CoT
- Few-shot CoT with worked examples
- Why CoT works: allocates inference-time compute to reasoning steps
- Internal vs external CoT

### Advanced Prompting Strategies
- Tree of Thoughts (ToT) — explore multiple reasoning paths, backtrack
- ReAct — interleave Reasoning and Acting (tool calls)
- Self-consistency — sample multiple CoT paths, take majority vote
- Generated Knowledge Prompting — generate relevant knowledge then answer
- Automatic Prompt Engineering (APE) — using LLMs to write prompts
- Meta-prompting — prompts that generate prompts

### Prompt Engineering Best Practices
- Role prompting — "You are an expert in..."
- Output format specification — JSON, XML, markdown tables
- XML tags for structure (widely used with Claude)
- Few-shot example selection and ordering effects
- Negative examples — showing what NOT to do
- Chain-of-thought in system prompts

---

## 4.7 LLM Inference & Deployment 🔴

### Text Generation Algorithms
- Greedy decoding — always pick the highest probability token
- Beam search — explore top-k beams simultaneously
- Temperature sampling — divide logits by T before softmax (T<1 = sharper, T>1 = more random)
- Top-k sampling — sample only from top k tokens
- Top-p / nucleus sampling — sample from smallest set whose cumulative probability ≥ p
- Min-p sampling — newer alternative to top-p
- Repetition penalty — penalize recently generated tokens

### KV Cache 🔴
- What the KV cache is — storing computed K and V tensors to avoid recomputation
- Memory cost of KV cache vs model weights
- Prefill phase vs decode phase — different compute characteristics
- KV cache management in production — paged attention (vLLM)

### Serving Frameworks 🔴
- vLLM — production LLM serving, PagedAttention, continuous batching
- Text Generation Inference (TGI) — HuggingFace serving
- Ollama — running models locally
- llama.cpp — CPU inference with quantized models
- SGLang — structured generation and batching

---

---

# PHASE 5 — GENERATIVE AI

## 5.1 Generative Model Landscape

### Types of Generative Models
- GANs (Generative Adversarial Networks) — generator vs discriminator game
- VAEs (Variational Autoencoders) — latent space learning with probabilistic encoder
- Normalizing Flows — exact likelihood computation, invertible transformations
- Diffusion Models 🔴 — current state of the art for image/audio/video generation
- Autoregressive models — used for text and also images (VQ-VAE + GPT)

---

## 5.2 Diffusion Models 🔴

### Denoising Diffusion Probabilistic Models (DDPMs)
- Forward process — gradually adding Gaussian noise to data over T timesteps
- Reverse process — learning to denoise step by step
- Noise schedule — β schedule controlling how much noise is added at each step
- Training objective — predicting the noise added at each step
- ELBO (Evidence Lower Bound) — mathematical justification
- Score matching interpretation

### DDIM (Denoising Diffusion Implicit Models)
- Deterministic sampling — same noise → same image
- 10–50× faster sampling than DDPM (skip timesteps)
- Semantic latent space — DDIM inversion for editing

### Latent Diffusion Models (LDMs) 🔴
- Perform diffusion in the latent space of a VAE, not pixel space
- Orders of magnitude more memory-efficient
- Foundation of Stable Diffusion architecture

### Text-to-Image Systems
- **CLIP** 🔴 — Contrastive Language-Image Pretraining
  - Image encoder + text encoder trained with contrastive loss
  - Zero-shot image classification via text similarity
  - Foundation for text-guided image generation
- **Stable Diffusion** architecture:
  - VAE encoder/decoder — compress/decompress images
  - U-Net denoiser with cross-attention — conditions on text embeddings
  - CLIP text encoder — encodes the text prompt
  - Classifier-free guidance (CFG) — strength of text conditioning
- ControlNet — conditional generation from extra inputs (edges, depth, pose)
- SDXL, FLUX.1 — modern successors

### Image Generation Techniques
- Classifier-free guidance scale — higher = more text adherence, less diversity
- Negative prompting — specifying what NOT to generate
- LoRA for image models — personalizing image generators
- DreamBooth — fine-tuning image models to learn a specific subject

---

## 5.3 Vision-Language Models 🔴

### Visual Question Answering (VQA)
- Early approaches: CNN features + LSTM fusion
- Modern: Vision Transformer + LLM

### Vision Transformers (ViT)
- Patch embedding — divide image into patches, linearly embed each, treat as sequence tokens
- ViT-Base, ViT-Large, ViT-Huge variants
- DINO — self-supervised ViT pretraining with knowledge distillation

### Multimodal LLMs 🔴
- LLaVA architecture: ViT image encoder + linear projection + decoder LLM
- Visual instruction tuning — creating (image, question, answer) instruction datasets
- Flamingo — cross-attention interleaved vision-language model
- GPT-4V / GPT-4o — vision-capable frontier models
- Claude 3 family — Anthropic's multimodal models
- Gemini — natively multimodal (interleaved image, audio, video, text)
- Qwen-VL, InternVL — open-source multimodal models

### Document Understanding
- Layout-aware models: LayoutLM, DocFormer — combining text, layout, and visual features
- OCR integration — Tesseract, EasyOCR
- Table extraction and understanding
- Key document AI tasks: document classification, information extraction, VQA

---

## 5.4 Audio and Speech AI 🟡

### Audio Fundamentals
- Waveforms — amplitude over time
- Sampling rate — Nyquist theorem (need 2× the highest frequency)
- Spectrogram — 2D representation of audio: time × frequency
- Mel spectrogram — frequency bins on perceptual mel scale
- Short-Time Fourier Transform (STFT) — converting waveform to spectrogram
- MFCCs (Mel-Frequency Cepstral Coefficients) — traditional audio features

### Speech Recognition (ASR)
- CTC (Connectionist Temporal Classification) loss — for sequence-to-sequence without alignment
- Attention-based encoder-decoder ASR
- **Whisper** 🔴 (OpenAI) — transformer-based multilingual ASR
  - Architecture overview
  - Zero-shot and supervised training on 680K hours
- wav2vec 2.0 (Meta) — self-supervised speech pretraining
- Conformer architecture — CNN + Transformer hybrid

### Text-to-Speech (TTS)
- WaveNet (DeepMind) — autoregressive waveform generation
- FastSpeech — parallel, non-autoregressive TTS
- VITS — end-to-end voice synthesis
- Modern: Bark, StyleTTS2, Parler-TTS

### Audio Language Models
- AudioLM (Google) — language modeling over discrete audio tokens
- MusicGen (Meta) — text-conditioned music generation
- EnCodec — neural audio codec that produces discrete tokens

---

## 5.5 Video AI 🟢

### Video Understanding
- Temporal modeling — how to process the time dimension
- Video transformers: TimeSformer, VideoSwin
- Video CLIP — contrastive video-text pretraining
- Action recognition benchmarks: Kinetics, UCF-101

### Video Generation
- Sora (OpenAI) — space-time video diffusion transformer
- Video diffusion models — extending image diffusion to video
- Key challenges: temporal consistency, motion coherence, long-video generation

---

---

# PHASE 6 — AGENTIC AI

## 6.1 What is Agentic AI?

### Agents vs Assistants
- Assistants: single-turn, respond to one query
- Agents: multi-step, take actions, pursue goals over many steps
- The agent loop: **Observe → Think → Act → Observe** (repeat)

### Agent Architectures
- **ReAct (Reason + Act)** — interleave natural language reasoning with tool calls
- Chain-of-thought agent — think before acting
- Plan-and-Execute — high-level planner + executor
- Reflection architecture — agent critiques and improves its own outputs
- Tree search over action sequences — MCTS for planning

### Core Components of an Agent
- LLM as the reasoning engine
- Memory (context window + external storage)
- Tools and actions (the effectors)
- Perception: text, images, files, API responses

---

## 6.2 Tool Use and Function Calling 🔴

### Function Calling APIs
- OpenAI function calling API — JSON schema for function definitions
- Anthropic tool use API — same concept, different syntax
- Parallel tool calls — calling multiple tools in one turn
- Error handling — what to do when a tool call fails

### Common Agent Tools
- Web search (Tavily, Brave, Exa, SerpAPI)
- Code execution — Python REPL, sandboxed environments (e2b)
- File read/write — local files, cloud storage
- Web browsing — Playwright, Selenium
- REST API calls
- Database queries (SQL)
- Email and calendar integration
- Computer use — Anthropic Computer Use API, browser automation

### Tool Selection and Planning
- How LLMs decide which tools to call — tool documentation quality
- Tool documentation best practices — clear descriptions, typed parameters
- Error recovery strategies — retry, alternative tools, escalate to human

---

## 6.3 Memory Systems for Agents 🔴

### Types of Memory
- **Sensory memory** — raw inputs (images, text) currently being processed
- **Working memory** — the context window: active reasoning and short-term state
- **Episodic memory** — log of past interactions, retrievable by similarity
- **Semantic memory** — facts and general world knowledge
- **Procedural memory** — how-to skills and tool usage patterns

### Memory Implementation
- In-context memory — inject relevant history into the context window
- External memory — vector database of summarized past interactions
- Knowledge graphs as structured memory — entities and relationships
- Summary memory — compress long conversation history into summaries
- MemGPT concept — OS-like virtual memory management for LLMs

### Context Window Management
- Context window limits: 8K, 32K, 128K, 1M tokens — model-dependent
- "Lost in the middle" problem — models attend less to middle-of-context content
- Context compression — summarize less important parts
- Document triage — relevance filtering before stuffing context

---

## 6.4 Multi-Agent Systems 🔴

### Why Multi-Agent?
- Parallelization of independent subtasks
- Specialization — each agent is expert in one domain
- Cross-checking and verification — debate reduces errors
- Overcoming single-agent context window limitations

### Multi-Agent Patterns
- **Orchestrator + workers** — one coordinator delegates to specialized workers
- **Hierarchical agents** — multi-level delegation tree
- **Debate pattern** — multiple agents argue positions, a judge decides
- **Ensemble** — aggregate diverse outputs from multiple agents
- **Pipeline** — sequential hand-off between agents (output of one = input of next)

### Multi-Agent Frameworks 🔴
- **LangGraph** 🔴 — graph-based agent workflows
  - Nodes (agents/tools), edges (transitions), shared state
  - Cycles and loops — agents that iterate until done
  - Human-in-the-loop interrupts
  - When to use: complex, stateful agentic workflows
- **AutoGen** (Microsoft) — conversational multi-agent system
- **CrewAI** — role-based multi-agent with task assignment
- **Swarm** (OpenAI) — lightweight multi-agent with handoffs
- **Semantic Kernel** (Microsoft) — enterprise agent framework for Java/.NET/Python

### Agent Communication Protocols
- **MCP (Model Context Protocol)** 🔴 (Anthropic) — standard for connecting LLMs to external tools/data
  - MCP servers — expose tools and data
  - MCP clients — LLMs that call MCP servers
  - Used in Claude Desktop, Claude Code
- **A2A (Agent-to-Agent) protocol** (Google) — emerging standard for agent-to-agent communication
- OpenAPI / JSON Schema — defining tool interfaces

---

## 6.5 Orchestration Frameworks

### LangChain 🔴
- LCEL (LangChain Expression Language) — composing chains with `|` operator
- Runnables — composable, chainable components
- Prompt templates — parameterized prompts
- Output parsers — structured extraction from LLM outputs
- Retrieval chain — RAG with LangChain
- LangSmith — tracing and evaluation for LangChain apps

### LlamaIndex 🔴
- Document loading and indexing pipeline
- Query engines — translate natural language questions to retrieval queries
- Advanced RAG patterns with LlamaIndex
- Knowledge graphs with LlamaIndex
- Agents with LlamaIndex

### DSPy
- Programmatic prompting — treat prompts as optimizable parameters
- Signatures — declarative input/output specification
- Modules — composable programs over LLMs
- Optimizers — automatically improve prompts and few-shot examples

---

## 6.6 Reasoning and Planning 🔴

### Chain-of-Thought at Scale
- Internal CoT (hidden in model) vs external CoT (visible in output)
- Process Reward Models (PRMs) — reward individual reasoning steps
- Outcome Reward Models (ORMs) — reward only the final answer
- Best-of-N sampling — generate N solutions, pick the one with highest reward

### Thinking / Reasoning Models 🔴
- OpenAI o1/o3 — extended internal reasoning before final answer
- DeepSeek-R1 — open-source reasoning model trained with RL on reasoning chains
- Claude's Extended Thinking — Anthropic's reasoning mode
- Qwen QwQ — open-source reasoning model
- How thinking models work: MCTS over reasoning steps, RL on process rewards

### Monte Carlo Tree Search (MCTS) for LLMs
- MCTS overview — selection, expansion, simulation, backpropagation
- Applying MCTS to language model reasoning
- Process reward models as the value function
- Exploration vs exploitation in reasoning

### Structured Output & Constrained Decoding
- JSON mode / structured output mode in OpenAI/Anthropic APIs
- Grammar-based constrained decoding — CFG constraints on generation
- Instructor library — Pydantic-based structured extraction from LLMs
- Pydantic + LLM integration patterns

---

## 6.7 AI Safety for Agents 🔴

### Agent Failure Modes
- Prompt injection attacks — malicious content in tool outputs hijacks agent
- Tool misuse — calling correct tool with wrong parameters or intent
- Compounding errors — mistakes amplify across multi-step tasks
- Goal misspecification — optimizing a proxy goal, not the real one
- Unintended side effects — irreversible actions taken without oversight

### Safety Techniques
- Sandboxing — restricting code execution and file system access
- Human-in-the-loop approval — require confirmation before irreversible actions
- Rate limiting and cost controls — prevent runaway API usage
- Monitoring and observability — log every tool call and decision
- Constitutional AI principles applied to agents

### Evaluation and Red-teaming
- AgentBench — evaluating agents on diverse real-world tasks
- WebArena — web browsing agent evaluation
- SWE-bench — software engineering agent evaluation
- Automated red-teaming for agents

---

---

# PHASE 7 — FRONTIER AI & ADVANCED TOPICS

## 7.1 AI Safety and Alignment 🔴

### The Alignment Problem
- Value alignment — making AI systems do what humans actually intend
- Outer alignment — does the reward function match the intended goal?
- Inner alignment — does the learned goal match the reward function?
- Mesa-optimization — when the trained model itself becomes an optimizer

### Key Safety Concepts
- Corrigibility — keeping AI systems correctable and interruptible
- Interpretability — understanding what models compute internally
- Robustness — safe behavior under distribution shift and adversarial inputs
- Scalable oversight — how to supervise systems smarter than us

### Mechanistic Interpretability 🟢
- Circuits in neural networks — identifying computational subgraphs
- Superposition hypothesis — how models store more features than dimensions
- Features and directions in activation space
- Monosemanticity — neurons that respond to one concept vs polysemantic
- Activation patching — causal intervention to identify which components matter
- Sparse Autoencoders (SAEs) — decomposing model activations into interpretable features
- TransformerLens library — tools for mechanistic interpretability

### Red-Teaming and Safety Evaluation
- Jailbreaking — methods for bypassing safety training
- Adversarial prompting — crafting inputs that cause undesired behavior
- Automated red-teaming — using LLMs to find safety failures
- Responsible disclosure practices

### Evaluation Frameworks
- HELM (Stanford) — holistic evaluation of language models
- EleutherAI `lm-evaluation-harness` — open-source evaluation framework
- LMSys Chatbot Arena — human preference evaluation via head-to-head comparisons
- MT-Bench — multi-turn conversation evaluation
- AlpacaEval — automated preference evaluation against GPT-4

---

## 7.2 Mixture of Experts (MoE) 🔴

- Sparse MoE vs Dense models — routing tokens to only K of N experts
- Router / gating network — selecting which experts process each token
- Top-k expert selection — soft routing vs hard routing
- Load balancing loss — preventing all tokens routing to the same experts
- Expert capacity — maximum tokens per expert, token dropping
- Switch Transformer — seminal MoE transformer paper
- Mixtral 8×7B — open-source MoE model
- DeepSeek-MoE — efficient expert granularity design
- Training challenges: load balancing, communication overhead across GPUs
- Why MoE enables large parameter count with manageable compute

---

## 7.3 Long Context and Memory

### Long Context Training Techniques
- RoPE scaling techniques — extending beyond trained context length
- YaRN (Yet Another RoPE Extensio) — interpolating RoPE for length generalization
- LongRoPE — positional embedding modification
- Ring Attention — distributed attention across multiple GPUs for very long sequences
- Positional interpolation — scaling position indices into the trained range

### State Space Models (SSMs) 🟢
- S4 (Structured State Spaces) — alternative to attention for sequences
- **Mamba** architecture:
  - Selective state space — context-dependent parameters (unlike fixed S4)
  - Linear time complexity vs quadratic for transformers
  - Hardware-aware algorithm with parallel scanning
  - Competitive with transformers on many tasks
- Jamba — hybrid Mamba + Transformer architecture
- SSMs vs Transformers debate — current state

---

## 7.4 Mixture of Experts and Efficient Architectures

### Modern Architecture Variants
- Grouped-Query Attention (GQA) — fewer K,V heads than Q heads
- Multi-Query Attention (MQA) — single K,V head
- SwiGLU vs GELU vs ReLU — activation function tradeoffs
- Sparse attention patterns in practice
- Conditional computation — only activating parts of a model per input

---

## 7.5 Multimodal and Omni Models 🔴

### Any-to-Any Models
- GPT-4o — native audio, vision, and text in one model
- Gemini 1.5 Pro — video, audio, image, text, code
- Claude 3 — text and images (Haiku, Sonnet, Opus)

### Unified Tokenization
- Discretizing images: VQ-VAE, VQGAN — learning a discrete image codebook
- Audio tokenization: EnCodec, SoundStream — neural audio codecs
- Treating all modalities as token sequences — same LLM architecture
- Interleaved multimodal generation

---

## 7.6 Coding AI 🔴

### Code Models
- Codex (OpenAI) — GPT fine-tuned on GitHub code, powers Copilot
- GitHub Copilot — AI pair programmer
- Code Llama (Meta) — specialized code version of LLaMA 2
- DeepSeek-Coder — strongest open-source code model
- Code understanding vs code generation — different task requirements

### SWE-agents and Coding Agents
- SWE-bench — benchmark of real GitHub issues as tasks
- Devin (Cognition) — claimed autonomous software engineer
- Claude Code (Anthropic) — agentic coding tool
- SWE-agent (Princeton) — research agent for SWE-bench

### Code-Related Tasks
- Code generation — writing new code from specification
- Code explanation — explaining existing code
- Test generation — writing unit and integration tests
- Code review — identifying bugs, security issues, style
- Refactoring — improving code structure without changing behavior

---

## 7.7 MLOps and Production Stack 🔴

### Experiment Tracking
- **Weights & Biases (W&B)** 🔴 — logging metrics, hyperparameters, model artifacts, run comparisons
- MLflow — open-source experiment tracking and model registry
- TensorBoard — visualization of training curves
- Neptune.ai — alternative to W&B

### Model Registry and Versioning
- Hugging Face Hub — the GitHub for AI models and datasets
- MLflow Model Registry — versioning and stage transitions (staging → production)
- DVC — data and model versioning alongside code

### Data Pipelines
- Apache Spark — large-scale distributed data processing
- Apache Airflow — workflow orchestration with DAGs
- Prefect, Dagster — modern Python-native workflow tools
- Dask — parallel processing for Python (like Pandas but distributed)

### Model Serving
- FastAPI — Python REST API for LLM inference endpoints
- gRPC — high-performance RPC for model serving
- Load balancing and autoscaling strategies
- Monitoring: latency p50/p95/p99, throughput (tokens/sec), error rates
- A/B testing for model deployments

### Cost Optimization
- Token counting and cost estimation before running
- Prompt caching — reusing KV cache for repeated prefixes
- Semantic caching — cache similar queries
- Model selection — routing to small vs large model based on query complexity
- Request batching — grouping requests to maximize GPU utilization

### Observability and Evaluation
- LangSmith — tracing and evaluation for LangChain applications
- Phoenix (Arize) — LLM observability and evaluation
- Evidently AI — data drift detection for ML models
- Promptfoo — automated prompt evaluation and regression testing
- LLM evaluators — using LLMs to score LLM outputs

---

---

# IMPORTANT PAPERS TO READ

> For each paper: read the abstract, introduction, method section, and results. Work through key equations. Write a 1-paragraph summary in your own words.

## Foundational Architecture
- **Attention Is All You Need** (Vaswani et al., 2017) — the original transformer
- **BERT** (Devlin et al., 2018) — bidirectional pretraining
- **GPT-2** (Radford et al., 2019) — language models as unsupervised multitask learners
- **GPT-3** (Brown et al., 2020) — few-shot learning at scale
- **RoFormer / RoPE** (Su et al., 2021) — rotary position embeddings
- **LLaMA** (Touvron et al., 2023) — open efficient foundation models
- **LLaMA 2** (Touvron et al., 2023) — with GQA and RLHF
- **Mistral 7B** (Jiang et al., 2023) — sliding window attention + GQA

## Training and Efficiency
- **Adam optimizer** (Kingma & Ba, 2014)
- **Scaling Laws** (Kaplan et al., 2020) — power law scaling
- **Chinchilla** (Hoffmann et al., 2022) — compute-optimal training
- **LoRA** (Hu et al., 2021) — low-rank adaptation
- **QLoRA** (Dettmers et al., 2023) — quantized fine-tuning
- **FlashAttention** (Dao et al., 2022) — IO-aware attention
- **FlashAttention-2** (Dao, 2023)

## Alignment
- **InstructGPT** (Ouyang et al., 2022) — RLHF for alignment
- **Constitutional AI** (Bai et al., 2022) — Anthropic's RLAIF approach
- **DPO** (Rafailov et al., 2023) — direct preference optimization
- **RLHF Survey** (Lambert et al., 2023)

## Reasoning and Agents
- **Chain-of-Thought** (Wei et al., 2022) — reasoning via CoT prompting
- **Self-Consistency** (Wang et al., 2022) — majority vote over CoT paths
- **Tree of Thoughts** (Yao et al., 2023) — deliberate reasoning with search
- **ReAct** (Yao et al., 2022) — reasoning + acting in agents
- **DeepSeek-R1** (2025) — RL-trained open-source reasoning model

## Generative AI
- **DDPM** (Ho et al., 2020) — denoising diffusion probabilistic models
- **DDIM** (Song et al., 2020) — fast deterministic sampling
- **Latent Diffusion Models** (Rombach et al., 2022) — Stable Diffusion
- **CLIP** (Radford et al., 2021) — vision-language contrastive pretraining
- **ViT** (Dosovitskiy et al., 2020) — image transformers

## Architecture Variants
- **ResNet** (He et al., 2016) — residual connections
- **Batch Normalization** (Ioffe & Szegedy, 2015)
- **Switch Transformer** (Fedus et al., 2021) — MoE at scale
- **Mixtral** (Jiang et al., 2023) — open-source MoE
- **Mamba** (Gu & Dao, 2023) — state space models

---

---

# KEY TOOLS TO LEARN

## Languages
- Python — primary AI language
- Java — your strength, used in LLM serving and production
- Bash — scripting and data processing

## Core ML/AI Libraries
- **PyTorch** — primary deep learning framework
- **Hugging Face Transformers** — model hub and fine-tuning
- **Hugging Face Datasets** — dataset loading and processing
- **PEFT** (HuggingFace) — LoRA, QLoRA, prefix tuning
- **TRL** (HuggingFace) — SFT, RLHF, DPO training pipelines
- **scikit-learn** — classical ML
- **NumPy, SciPy, Pandas** — scientific computing

## LLM Frameworks
- **LangChain / LangGraph** — orchestration and agentic workflows
- **LlamaIndex** — RAG and document AI
- **DSPy** — programmatic prompting

## LLM Serving
- **vLLM** — production LLM serving
- **Ollama** — local model serving
- **llama.cpp** — CPU inference with quantized models

## Vector Databases
- **FAISS** — in-memory similarity search
- **Chroma** — development-grade vector DB
- **Qdrant** — production vector DB

## MLOps & Experiment Tracking
- **Weights & Biases** — experiment tracking
- **MLflow** — open-source alternative
- **DVC** — data and model versioning

---

---

# STUDY APPROACH TIPS

## How to Study Each Topic
1. **Read** — textbooks, papers, documentation
2. **Implement** — code it from scratch; don't just use libraries
3. **Verify** — check your implementation on known inputs with known outputs
4. **Note** — write a concise summary in your own words
5. **Explain** — explain it out loud as if teaching someone else

## Topic Priority Order
1. Start: Phase 0 (Python) + Phase 1 (Math) in parallel
2. Then: Phase 2 (Classical ML) — solidifies ML intuition
3. Then: Phase 3 (Deep Learning) — the engine of modern AI
4. Then: Phase 4 (LLMs) — the core of current AI products
5. Then: Phase 5 (Generative AI) and Phase 6 (Agentic AI) — the frontier
6. Ongoing: Phase 7 (Frontier topics) — as you progress

## Practical Principle
- For every theory topic, find a code implementation to go alongside it
- Implement key algorithms from scratch at least once (backprop, attention, BPE, LoRA)
- Build one real project per phase — see it work end-to-end

---

*This file covers every topic you need. Work through it systematically, one section at a time. Don't rush — depth beats breadth.*
