# AI Complete Study Topics — Master Reference
## Every Topic & Subtopic You Must Study to Reach Top 1%

> **How to use this file:** This is your study checklist and notes skeleton.
> Each topic listed here = one study session. Read it, understand it, make notes, implement it.
> Mark topics `✅` as you complete them. Add your notes under each topic.
>
> **Priority Legend:**
> `🔴 Must Know` · `🟡 Should Know` · `🟢 Good to Know` · `⭐ India-specific`

---

## TABLE OF CONTENTS

1. [Python for AI](#1-python-for-ai)
2. [Mathematics for AI](#2-mathematics-for-ai)
3. [Machine Learning Fundamentals](#3-machine-learning-fundamentals)
4. [Deep Learning](#4-deep-learning)
5. [Natural Language Processing (NLP)](#5-natural-language-processing-nlp)
6. [Large Language Models (LLMs)](#6-large-language-models-llms)
7. [LLM Training & Fine-Tuning](#7-llm-training--fine-tuning)
8. [Generative AI — Images, Audio, Video](#8-generative-ai--images-audio-video)
9. [Agentic AI](#9-agentic-ai)
10. [MLOps & Production AI](#10-mlops--production-ai)
11. [AI Safety & Alignment](#11-ai-safety--alignment)
12. [Frontier & Advanced Topics](#12-frontier--advanced-topics)
13. [Indic / Indian Language AI ⭐](#13-indic--indian-language-ai-)
14. [Key Papers Checklist](#14-key-papers-checklist)

---

---

# 1. Python for AI

## 1.1 Python Language Fundamentals 🔴

### 1.1.1 Core Syntax
- [ ] Variables, data types (`int`, `float`, `str`, `bool`, `None`)
- [ ] Type casting and type checking (`type()`, `isinstance()`)
- [ ] String methods and f-strings
- [ ] Conditional statements (`if`, `elif`, `else`, ternary operator)
- [ ] Loops (`for`, `while`, `break`, `continue`, `else` on loop)
- [ ] `range()` and `enumerate()` and `zip()`

### 1.1.2 Functions
- [ ] Defining functions, default arguments, keyword arguments
- [ ] `*args` and `**kwargs`
- [ ] Lambda functions
- [ ] Closures and scope (`LEGB` rule)
- [ ] Decorators — `@staticmethod`, `@classmethod`, custom decorators
- [ ] Generators and `yield`
- [ ] `functools.partial`, `functools.reduce`, `functools.lru_cache`

### 1.1.3 Data Structures
- [ ] Lists — operations, slicing, list comprehensions
- [ ] Tuples — immutability, when to use
- [ ] Dictionaries — CRUD, dict comprehension, `defaultdict`, `Counter`, `OrderedDict`
- [ ] Sets — operations, set comprehension
- [ ] Stacks and Queues using `deque`
- [ ] `heapq` for priority queues

### 1.1.4 Object-Oriented Python
- [ ] Classes, `__init__`, `self`
- [ ] Inheritance, multiple inheritance, MRO
- [ ] `__repr__`, `__str__`, `__len__`, `__getitem__` (dunder methods)
- [ ] `@dataclass` decorator — replacing Java POJOs
- [ ] Abstract base classes (`ABC`)
- [ ] Properties (`@property`, `@setter`)

### 1.1.5 File & I/O
- [ ] Reading/writing text files
- [ ] `json` module — `json.load`, `json.dump`, `json.loads`, `json.dumps`
- [ ] CSV reading with `csv` module and `pandas`
- [ ] `pathlib.Path` for file system operations
- [ ] Context managers (`with` statement), custom context managers

### 1.1.6 Python Performance
- [ ] Why Python is slow (interpreted, GIL)
- [ ] The GIL (Global Interpreter Lock) — what it is, implications
- [ ] `multiprocessing` vs `threading` — when to use which
- [ ] `asyncio` — async/await pattern, event loop
- [ ] Profiling: `cProfile`, `line_profiler`, `memory_profiler`
- [ ] Vectorization — why NumPy is fast despite Python overhead

### 1.1.7 Python Ecosystem
- [ ] Virtual environments: `venv`, `conda`
- [ ] Package management: `pip`, `pip install -e .`
- [ ] `requirements.txt` format
- [ ] `pyproject.toml` and modern packaging
- [ ] Jupyter notebooks — cells, magic commands (`%timeit`, `%run`, `%matplotlib`)
- [ ] JupyterLab interface
- [ ] Google Colab — runtime types, mounting Drive

### 1.1.8 Code Quality Tools
- [ ] `black` — auto code formatting
- [ ] `isort` — import sorting
- [ ] `flake8` / `pylint` — linting
- [ ] `mypy` — static type checking
- [ ] Type hints (`List[int]`, `Dict[str, Any]`, `Optional[str]`, `Union`)
- [ ] `pre-commit` hooks

---

## 1.2 NumPy 🔴

### 1.2.1 Array Basics
- [ ] `np.array()` — creating arrays from lists
- [ ] `np.zeros()`, `np.ones()`, `np.full()`, `np.eye()`
- [ ] `np.arange()`, `np.linspace()`, `np.logspace()`
- [ ] `np.random.rand()`, `np.random.randn()`, `np.random.randint()`
- [ ] `ndarray` attributes: `shape`, `dtype`, `ndim`, `size`, `itemsize`
- [ ] `reshape()`, `flatten()`, `ravel()`
- [ ] `squeeze()` and `expand_dims()` / `np.newaxis`

### 1.2.2 Indexing and Slicing
- [ ] Basic indexing: `arr[0]`, `arr[-1]`
- [ ] Slicing: `arr[start:stop:step]`
- [ ] Multi-dimensional indexing: `arr[row, col]`
- [ ] Boolean (mask) indexing: `arr[arr > 0]`
- [ ] Fancy indexing: `arr[[1, 3, 5]]`
- [ ] `np.where(condition, x, y)`

### 1.2.3 Operations
- [ ] Element-wise arithmetic: `+`, `-`, `*`, `/`, `**`
- [ ] Broadcasting rules — the most important NumPy concept
  - [ ] Shape alignment from trailing dimensions
  - [ ] Dimensions of size 1 are stretched
  - [ ] Practice: add (3,) to (4,3), multiply (1,3) with (4,1)
- [ ] Universal functions (ufuncs): `np.exp`, `np.log`, `np.sqrt`, `np.abs`
- [ ] Aggregations: `sum`, `mean`, `std`, `var`, `min`, `max` — along axes
- [ ] `np.sort()`, `np.argsort()`
- [ ] `np.unique()`, `np.bincount()`
- [ ] `np.concatenate()`, `np.stack()`, `np.vstack()`, `np.hstack()`
- [ ] `np.split()`, `np.array_split()`

### 1.2.4 Linear Algebra (numpy.linalg)
- [ ] Matrix multiplication: `@` operator, `np.dot()`, `np.matmul()`
- [ ] Element-wise multiplication: `*`
- [ ] Transpose: `.T`
- [ ] `np.linalg.inv()` — matrix inverse
- [ ] `np.linalg.det()` — determinant
- [ ] `np.linalg.norm()` — vector and matrix norms (L1, L2, Frobenius)
- [ ] `np.linalg.eig()` — eigenvalues and eigenvectors
- [ ] `np.linalg.svd()` — singular value decomposition
- [ ] `np.linalg.solve()` — solving linear systems Ax = b

### 1.2.5 Advanced NumPy
- [ ] `np.einsum()` — Einstein summation notation
  - [ ] Matrix multiply: `np.einsum('ij,jk->ik', A, B)`
  - [ ] Batch matrix multiply: `np.einsum('bij,bjk->bik', A, B)`
  - [ ] Trace: `np.einsum('ii->', A)`
- [ ] Memory layout: C-order vs Fortran-order
- [ ] Strides — understanding memory access patterns
- [ ] Views vs copies — when NumPy copies data, when it doesn't
- [ ] Structured arrays / recarrays

---

## 1.3 Pandas 🔴

### 1.3.1 Core Data Structures
- [ ] `Series` — 1D labeled array, indexing, operations
- [ ] `DataFrame` — 2D labeled table, creation from dicts/lists/NumPy
- [ ] Index object — `RangeIndex`, `Int64Index`, `MultiIndex`
- [ ] `dtypes` — int64, float64, object, bool, datetime64, category

### 1.3.2 Loading and Saving Data
- [ ] `pd.read_csv()` — parameters: `sep`, `header`, `names`, `usecols`, `nrows`, `chunksize`
- [ ] `pd.read_json()`, `pd.read_parquet()`, `pd.read_excel()`
- [ ] `df.to_csv()`, `df.to_parquet()`, `df.to_json()`
- [ ] Parquet format — why it's preferred for ML data

### 1.3.3 Indexing and Selection
- [ ] `df['col']` vs `df[['col1', 'col2']]`
- [ ] `df.loc[row_label, col_label]` — label-based
- [ ] `df.iloc[row_num, col_num]` — integer-based
- [ ] Boolean filtering: `df[df['age'] > 25]`
- [ ] `df.query()` for cleaner filtering

### 1.3.4 Data Cleaning
- [ ] `df.info()`, `df.describe()`, `df.head()`, `df.tail()`
- [ ] Missing values: `df.isnull()`, `df.dropna()`, `df.fillna()`
- [ ] Duplicates: `df.duplicated()`, `df.drop_duplicates()`
- [ ] Type conversion: `df['col'].astype()`
- [ ] String operations: `df['col'].str.lower()`, `.str.strip()`, `.str.replace()`

### 1.3.5 Transformations
- [ ] `df.apply()` — apply function along rows or columns
- [ ] `df['col'].map()` — element-wise transformation
- [ ] `df.rename()`, `df.drop()`
- [ ] `df.sort_values()`, `df.sort_index()`
- [ ] `pd.get_dummies()` — one-hot encoding

### 1.3.6 Aggregation and GroupBy
- [ ] `df.groupby('col').agg({'col2': 'mean', 'col3': 'sum'})`
- [ ] `df.groupby().apply()` — custom aggregation
- [ ] `df.pivot_table()`
- [ ] `df.value_counts()`

### 1.3.7 Merging and Joining
- [ ] `pd.merge()` — inner, outer, left, right joins
- [ ] `pd.concat()` — stacking DataFrames vertically or horizontally
- [ ] `df.join()`

---

## 1.4 Matplotlib & Visualization 🟡

### 1.4.1 Matplotlib Basics
- [ ] Figure and Axes architecture
- [ ] `plt.plot()`, `plt.scatter()`, `plt.bar()`, `plt.hist()`, `plt.boxplot()`
- [ ] `plt.subplots()` — multiple plots in a grid
- [ ] Labels: `plt.xlabel()`, `plt.ylabel()`, `plt.title()`, `plt.legend()`
- [ ] `plt.savefig()`, `plt.show()`
- [ ] Styles: `plt.style.use('seaborn')`

### 1.4.2 AI-Specific Plots
- [ ] Training/validation loss curves over epochs
- [ ] Confusion matrix heatmap
- [ ] ROC curve and AUC
- [ ] Distribution plots: histogram, KDE
- [ ] Attention map visualization (heatmap)
- [ ] Embedding visualization (t-SNE/UMAP plot)

### 1.4.3 Seaborn
- [ ] `sns.heatmap()` — correlation matrices, confusion matrices
- [ ] `sns.histplot()`, `sns.kdeplot()`
- [ ] `sns.pairplot()` — feature relationships
- [ ] `sns.boxplot()`, `sns.violinplot()`

---

---

# 2. Mathematics for AI

## 2.1 Linear Algebra 🔴

### 2.1.1 Vectors
- [ ] Vector definition — ordered list of numbers, geometric interpretation
- [ ] Vector operations: addition, scalar multiplication
- [ ] **Dot product** — algebraic: `a·b = Σaᵢbᵢ`, geometric: `a·b = |a||b|cos(θ)`
- [ ] Dot product = 0 means orthogonal (perpendicular)
- [ ] Vector norms
  - [ ] L1 norm (Manhattan): `||x||₁ = Σ|xᵢ|`
  - [ ] L2 norm (Euclidean): `||x||₂ = √(Σxᵢ²)`
  - [ ] L∞ norm (max): `||x||∞ = max(|xᵢ|)`
- [ ] Unit vectors and normalization: `x̂ = x / ||x||`
- [ ] Cosine similarity: `cos(θ) = a·b / (||a|| ||b||)` — used in embeddings/RAG
- [ ] Projection of a onto b: `proj_b(a) = (a·b / b·b) × b`

### 2.1.2 Matrices
- [ ] Matrix as a collection of column vectors or row vectors
- [ ] Matrix addition and scalar multiplication
- [ ] **Matrix multiplication** — `C[i,j] = Σ A[i,k] × B[k,j]`
  - [ ] Not commutative: AB ≠ BA
  - [ ] Associative: A(BC) = (AB)C
  - [ ] Dimensions must match: (m×n)(n×p) = (m×p)
- [ ] Transpose: `(AB)ᵀ = BᵀAᵀ`
- [ ] Identity matrix — `I`, `AI = IA = A`
- [ ] Inverse matrix: `AA⁻¹ = I` — when does inverse exist?
- [ ] Determinant — geometric: volume scaling factor
  - [ ] `det(AB) = det(A)det(B)`
  - [ ] `det(A) = 0` ↔ matrix is singular (not invertible)
- [ ] Trace: `tr(A) = Σ Aᵢᵢ` — sum of diagonal elements

### 2.1.3 Systems of Linear Equations
- [ ] Matrix form: `Ax = b`
- [ ] Gaussian elimination — row reduction algorithm
- [ ] Row echelon form and reduced row echelon form (RREF)
- [ ] Null space (kernel): all x such that `Ax = 0`
- [ ] Column space (range/image): all possible `Ax`
- [ ] Rank of a matrix = dimension of column space
- [ ] Rank-nullity theorem: rank + nullity = number of columns
- [ ] Linear independence — no vector is a linear combination of others
- [ ] Span, basis, dimension of a subspace
- [ ] Least squares solution: `x = (AᵀA)⁻¹Aᵀb` — used in linear regression

### 2.1.4 Eigenvalues and Eigenvectors 🔴
- [ ] Definition: `Av = λv` where v is eigenvector, λ is eigenvalue
- [ ] Geometric interpretation — eigenvectors are directions unchanged by A
- [ ] Characteristic polynomial: `det(A - λI) = 0`
- [ ] Eigendecomposition: `A = PΛP⁻¹` (when A has n linearly independent eigenvectors)
- [ ] Symmetric matrices — always have real eigenvalues, orthogonal eigenvectors
- [ ] Positive definite matrix — all eigenvalues > 0
- [ ] Covariance matrix — symmetric, positive semi-definite
- [ ] Connection to PCA: eigenvectors of covariance matrix = principal components

### 2.1.5 Singular Value Decomposition (SVD) 🔴
- [ ] `A = UΣVᵀ` where U, V are orthogonal, Σ is diagonal
- [ ] Singular values (σ) = square roots of eigenvalues of AᵀA
- [ ] Geometric interpretation: rotation → scaling → rotation
- [ ] Low-rank approximation: keep top-k singular values
- [ ] Connection to PCA: SVD of centered data matrix
- [ ] **Why SVD matters for AI:**
  - [ ] PCA is SVD on the data matrix
  - [ ] LoRA (fine-tuning LLMs) exploits low-rank structure
  - [ ] Recommendation systems (matrix factorization)
  - [ ] Semantic analysis (LSA)

### 2.1.6 Tensors
- [ ] Tensor as generalization: scalar (0D) → vector (1D) → matrix (2D) → tensor (nD)
- [ ] Tensor shape notation: `(batch, seq_len, d_model)` in transformers
- [ ] Tensor reshaping: `reshape()`, `view()` in PyTorch
- [ ] Tensor transposing: `permute()`, `transpose()`
- [ ] Batch matrix multiply: `torch.bmm()`, `torch.einsum()`
- [ ] Einstein summation (`einsum`) notation — read and write these:
  - [ ] `'ij,jk->ik'` — matrix multiply
  - [ ] `'bij,bjk->bik'` — batch matrix multiply
  - [ ] `'bihd,bjhd->bhij'` — attention scores in transformers

---

## 2.2 Calculus and Optimization 🔴

### 2.2.1 Derivatives
- [ ] Limit definition of derivative: `f'(x) = lim[h→0] (f(x+h)-f(x))/h`
- [ ] Power rule, product rule, quotient rule, chain rule
- [ ] Common derivatives: `exp`, `log`, `sin`, `cos`, `sigmoid`
- [ ] Higher order derivatives — Hessian matrix (second-order partial derivatives)
- [ ] Taylor series: `f(x) ≈ f(a) + f'(a)(x-a) + f''(a)(x-a)²/2! + ...`
  - [ ] Linear approximation used in gradient descent
  - [ ] Quadratic approximation used in Newton's method

### 2.2.2 Partial Derivatives and Gradients 🔴
- [ ] Partial derivative: `∂f/∂x` — derivative w.r.t. one variable, others fixed
- [ ] Gradient: `∇f = [∂f/∂x₁, ∂f/∂x₂, ..., ∂f/∂xₙ]`
- [ ] Gradient = direction of steepest ascent
- [ ] Jacobian matrix: matrix of all partial derivatives of a vector-valued function
- [ ] Hessian matrix: matrix of second partial derivatives
- [ ] Critical points: `∇f = 0` — minima, maxima, saddle points

### 2.2.3 Chain Rule 🔴
- [ ] Single variable: `d/dx[f(g(x))] = f'(g(x)) · g'(x)`
- [ ] Multivariable chain rule — partial derivatives through composition
- [ ] Computational graphs — representing function composition as a graph
- [ ] **Backpropagation = chain rule on a computational graph**
- [ ] Forward pass: compute function values, cache intermediate results
- [ ] Backward pass: apply chain rule backward through the graph

### 2.2.4 Gradient Descent 🔴
- [ ] Update rule: `θ = θ - η∇L(θ)` where η is learning rate
- [ ] Intuition: walk downhill in the loss landscape
- [ ] Learning rate: too small (slow), too large (diverges/oscillates)
- [ ] Batch gradient descent — use full dataset per update
- [ ] Stochastic gradient descent (SGD) — one sample per update, noisy
- [ ] Mini-batch gradient descent — standard in deep learning

### 2.2.5 Optimization Algorithms 🔴
- [ ] **Momentum** — accumulate velocity: `v = βv - η∇L`, `θ = θ + v`
  - [ ] Helps escape narrow valleys, accelerates in consistent directions
- [ ] **Nesterov Momentum** — look-ahead gradient
- [ ] **AdaGrad** — adaptive learning rates: `θᵢ = θᵢ - η/√(Gᵢᵢ + ε) · ∇L`
  - [ ] Problem: learning rate decays to zero
- [ ] **RMSProp** — exponential moving average of squared gradients
- [ ] **Adam** 🔴 — momentum + RMSProp
  - [ ] `m = β₁m + (1-β₁)∇L` (1st moment)
  - [ ] `v = β₂v + (1-β₂)(∇L)²` (2nd moment)
  - [ ] Bias correction: `m̂ = m/(1-β₁ᵗ)`, `v̂ = v/(1-β₂ᵗ)`
  - [ ] Update: `θ = θ - η·m̂/(√v̂ + ε)`
  - [ ] Default: β₁=0.9, β₂=0.999, ε=1e-8
- [ ] **AdamW** 🔴 — Adam with decoupled weight decay
  - [ ] Standard for transformer training
  - [ ] `θ = θ - η·[m̂/(√v̂+ε) + λθ]`
- [ ] **AdaFactor** — memory-efficient Adam (used in large models)

### 2.2.6 Learning Rate Schedules 🔴
- [ ] Constant learning rate — simple, rarely optimal
- [ ] Step decay — reduce LR by factor every N steps
- [ ] Exponential decay
- [ ] Cosine annealing — LR follows cosine curve, goes to near-zero
- [ ] **Warmup + cosine decay** 🔴 — standard for LLM training
  - [ ] Linear warmup for first N steps (stabilizes early training)
  - [ ] Cosine decay for remainder
- [ ] Cyclic learning rates — fast.ai LR finder
- [ ] OneCycle policy

---

## 2.3 Probability and Statistics 🔴

### 2.3.1 Probability Fundamentals
- [ ] Sample space Ω, events, probability axioms (Kolmogorov)
- [ ] Conditional probability: `P(A|B) = P(A∩B) / P(B)`
- [ ] Independence: `P(A∩B) = P(A)P(B)`
- [ ] **Bayes' theorem** 🔴: `P(A|B) = P(B|A)P(A) / P(B)`
  - [ ] Posterior = likelihood × prior / evidence
  - [ ] Foundation of Bayesian ML, RLHF reward modeling
- [ ] Law of total probability: `P(B) = Σ P(B|Aᵢ)P(Aᵢ)`

### 2.3.2 Random Variables and Distributions
- [ ] Discrete vs continuous random variables
- [ ] PMF (probability mass function) for discrete
- [ ] PDF (probability density function) for continuous
- [ ] CDF (cumulative distribution function)
- [ ] Expected value: `E[X] = Σ xP(x)` or `∫ xf(x)dx`
- [ ] Variance: `Var(X) = E[(X-μ)²] = E[X²] - (E[X])²`
- [ ] Standard deviation: `σ = √Var(X)`
- [ ] Covariance: `Cov(X,Y) = E[(X-μₓ)(Y-μᵧ)]`
- [ ] Correlation: `ρ = Cov(X,Y) / (σₓσᵧ)` ∈ [-1,1]

### 2.3.3 Key Distributions 🔴
- [ ] **Bernoulli** — one binary trial: `P(X=1)=p`, `P(X=0)=1-p`
- [ ] **Binomial** — n binary trials
- [ ] **Categorical** — one trial, k outcomes — output of softmax
- [ ] **Multinomial** — n trials, k outcomes
- [ ] **Gaussian/Normal** 🔴 — `N(μ,σ²)`, bell curve
  - [ ] Standard normal `N(0,1)`
  - [ ] 68-95-99.7 rule
  - [ ] Central Limit Theorem — sums of random variables → Gaussian
- [ ] **Multivariate Gaussian** — `N(μ, Σ)`, covariance matrix Σ
- [ ] **Uniform** — `U(a,b)`, all values equally likely
- [ ] **Exponential** — waiting times between events
- [ ] **Poisson** — count of events in fixed interval
- [ ] **Beta** — distribution over probabilities ∈ [0,1]
- [ ] **Dirichlet** — distribution over categorical distributions

### 2.3.4 Information Theory 🔴
- [ ] **Entropy** — measure of uncertainty: `H(X) = -Σ p(x) log p(x)`
  - [ ] Maximum entropy = uniform distribution
  - [ ] Minimum entropy = deterministic
  - [ ] Measured in bits (log base 2) or nats (natural log)
- [ ] **Cross-Entropy** 🔴: `H(P,Q) = -Σ P(x) log Q(x)`
  - [ ] Loss function for classification: `-Σ yᵢ log(ŷᵢ)`
  - [ ] Loss function for language modeling: `-Σ log P(wᵢ | w<ᵢ)`
  - [ ] H(P,Q) = H(P) + D_KL(P||Q) — always ≥ H(P)
- [ ] **KL Divergence** 🔴: `D_KL(P||Q) = Σ P(x) log(P(x)/Q(x))`
  - [ ] Measures how much Q diverges from P
  - [ ] Not symmetric: `D_KL(P||Q) ≠ D_KL(Q||P)`
  - [ ] Always ≥ 0, equals 0 iff P = Q
  - [ ] Used in: VAEs, RLHF KL penalty, distillation
- [ ] **Mutual Information**: `I(X;Y) = H(X) - H(X|Y)` — how much knowing Y tells us about X
- [ ] **Perplexity** — `exp(H) = exp(cross-entropy)` — evaluation metric for LLMs
  - [ ] Lower = better (model less "surprised" by data)

### 2.3.5 Statistical Estimation
- [ ] **Maximum Likelihood Estimation (MLE)** 🔴
  - [ ] Find θ that maximizes `P(data | θ)` = `L(θ)`
  - [ ] Equivalently minimize negative log-likelihood
  - [ ] **Training a neural network IS MLE**
- [ ] Maximum A Posteriori (MAP) — includes prior: maximize `P(θ|data) ∝ P(data|θ)P(θ)`
- [ ] Bias: systematic error from wrong assumptions
- [ ] Variance: sensitivity to training data fluctuations
- [ ] Bias-variance decomposition: `MSE = Bias² + Variance + Noise`

---

---

# 3. Machine Learning Fundamentals

## 3.1 Core ML Concepts 🔴

### 3.1.1 The ML Framework
- [ ] Definition: systems that learn from experience on tasks to improve performance
- [ ] The three ingredients: data, model, loss + optimizer
- [ ] Supervised learning — labeled input-output pairs
- [ ] Unsupervised learning — find structure in unlabeled data
- [ ] Self-supervised learning 🔴 — generate labels from data itself (GPT, BERT)
- [ ] Reinforcement learning — agent learns from environment rewards
- [ ] Semi-supervised learning — few labels + many unlabeled examples
- [ ] Transfer learning — pretrain on large data, fine-tune on small data

### 3.1.2 Data Splits and Evaluation
- [ ] Train / Validation / Test split — and why test set must never be touched
- [ ] Data leakage — when test info leaks into training (and how it happens subtly)
- [ ] k-Fold cross-validation — k=5 or k=10 standard
- [ ] Stratified k-Fold — maintain class proportions per fold
- [ ] Leave-one-out cross-validation (LOOCV)
- [ ] Held-out test set vs leaderboard test (Kaggle distinction)

### 3.1.3 Overfitting and Underfitting
- [ ] Underfitting (high bias) — model too simple, bad train AND test performance
- [ ] Overfitting (high variance) — model memorizes train, bad test performance
- [ ] Capacity/complexity — number of parameters relative to data size
- [ ] The double descent phenomenon — very large models can generalize
- [ ] Learning curves — plotting train vs val loss as data size or epochs increase

### 3.1.4 Evaluation Metrics

**Classification:**
- [ ] Accuracy = (TP+TN) / (TP+TN+FP+FN) — misleading on imbalanced data
- [ ] Precision = TP / (TP+FP) — of predicted positives, how many are correct
- [ ] Recall = TP / (TP+FN) — of actual positives, how many are found
- [ ] F1 Score = 2 × (Precision × Recall) / (Precision + Recall)
- [ ] F-beta score — weight precision vs recall differently
- [ ] ROC curve — TPR vs FPR at different thresholds
- [ ] AUC-ROC — area under ROC curve (0.5=random, 1.0=perfect)
- [ ] Confusion matrix — full picture of classification errors
- [ ] Cohen's Kappa — agreement beyond chance
- [ ] Matthews Correlation Coefficient (MCC) — best single metric for imbalanced

**Regression:**
- [ ] MSE (Mean Squared Error) = mean((y - ŷ)²)
- [ ] RMSE = √MSE — same units as target
- [ ] MAE (Mean Absolute Error) = mean(|y - ŷ|) — robust to outliers
- [ ] R² (coefficient of determination) — fraction of variance explained
- [ ] Huber loss — MSE for small errors, MAE for large errors (outlier-robust)

---

## 3.2 Linear Models 🔴

### 3.2.1 Linear Regression
- [ ] Model: `ŷ = Xw + b`
- [ ] Loss: MSE = `(1/n) Σ(yᵢ - ŷᵢ)²`
- [ ] Closed-form solution (Normal Equations): `w = (XᵀX)⁻¹Xᵀy`
- [ ] Why gradient descent instead of closed-form (scalability)
- [ ] Assumptions: linearity, independence, homoscedasticity, normality of residuals
- [ ] Feature scaling importance for gradient descent convergence

### 3.2.2 Regularization 🔴
- [ ] Ridge regression (L2): add `λΣwᵢ²` to loss
  - [ ] Shrinks weights toward zero, never to exactly zero
  - [ ] Bayesian interpretation: Gaussian prior on weights
- [ ] Lasso regression (L1): add `λΣ|wᵢ|` to loss
  - [ ] Induces sparsity — some weights become exactly zero
  - [ ] Bayesian interpretation: Laplace prior on weights
  - [ ] Good for feature selection
- [ ] Elastic Net: L1 + L2 combined
- [ ] Weight decay in neural networks = L2 regularization
- [ ] How regularization fits into the bias-variance tradeoff

### 3.2.3 Logistic Regression
- [ ] Sigmoid function: `σ(z) = 1 / (1 + e⁻ᶻ)` squashes to (0,1)
- [ ] Model: `P(y=1|x) = σ(wᵀx + b)`
- [ ] Binary cross-entropy loss: `-[y log(ŷ) + (1-y) log(1-ŷ)]`
- [ ] Decision boundary: `wᵀx + b = 0`
- [ ] Softmax for multiclass: `softmax(z)ᵢ = eᶻⁱ / Σⱼ eᶻʲ`
  - [ ] Numerical stability: subtract max before exponentiation
- [ ] Categorical cross-entropy loss

---

## 3.3 Ensemble Methods 🟡

### 3.3.1 Decision Trees
- [ ] Tree construction: recursive binary splitting
- [ ] Splitting criteria: Information Gain (ID3/C4.5), Gini impurity (CART)
- [ ] Information gain: `IG = H(parent) - Σ (|child|/|parent|) H(child)`
- [ ] Gini impurity: `G = 1 - Σ pᵢ²`
- [ ] Stopping criteria: max depth, min samples, min impurity decrease
- [ ] Pruning: cost-complexity pruning (CCP)
- [ ] Why trees overfit: unlimited depth memorizes training data

### 3.3.2 Random Forests 🟡
- [ ] Bagging: train B trees on bootstrap samples (sample with replacement)
- [ ] Feature subsampling: each split considers random subset of features
- [ ] Out-of-bag (OOB) error — free validation estimate
- [ ] Feature importance: mean decrease in impurity
- [ ] Aggregation: majority vote (classification), average (regression)

### 3.3.3 Gradient Boosting 🔴
- [ ] Concept: sequentially train trees where each corrects previous residuals
- [ ] Gradient boosting: fit tree to negative gradient of loss
- [ ] **XGBoost** — second-order Taylor expansion, regularization, efficient
- [ ] **LightGBM** — leaf-wise growth, histogram-based, very fast
- [ ] **CatBoost** — handles categorical features natively, ordered boosting
- [ ] Hyperparameters: `n_estimators`, `learning_rate`, `max_depth`, `subsample`
- [ ] Still state-of-the-art on tabular data (often beats deep learning)

---

## 3.4 Clustering and Dimensionality Reduction 🟡

### 3.4.1 K-Means Clustering
- [ ] Algorithm: assign → update centroids → repeat until convergence
- [ ] K-means++ initialization — avoid bad random starts
- [ ] Elbow method for choosing k
- [ ] Limitations: spherical clusters, sensitive to outliers, needs k

### 3.4.2 Principal Component Analysis (PCA) 🔴
- [ ] Goal: find directions of maximum variance
- [ ] Algorithm: center data → compute covariance matrix → eigendecomposition
- [ ] Equivalently: SVD of centered data matrix
- [ ] Principal components = eigenvectors of covariance matrix
- [ ] Explained variance ratio: `λᵢ / Σλⱼ`
- [ ] Choosing number of components: cumulative explained variance ≥ 95%
- [ ] Applications: dimensionality reduction, visualization, noise reduction, speed up ML

### 3.4.3 t-SNE
- [ ] Nonlinear dimensionality reduction for visualization
- [ ] Converts high-dim distances to probabilities, then minimize KL divergence
- [ ] Good at preserving local structure (clusters visible)
- [ ] Hyperparameter: perplexity (5–50 typical)
- [ ] Not deterministic, not linear, not for new points

### 3.4.4 UMAP
- [ ] Faster and more scalable than t-SNE
- [ ] Better global structure preservation
- [ ] Can be used for new points (transform method)
- [ ] Used widely for embedding visualization in LLM work

---

## 3.5 Scikit-Learn 🔴

### 3.5.1 Estimator API
- [ ] Consistent API: `fit()`, `transform()`, `fit_transform()`, `predict()`, `predict_proba()`
- [ ] `BaseEstimator`, `TransformerMixin` for custom classes

### 3.5.2 Pipelines
- [ ] `Pipeline([('scaler', StandardScaler()), ('model', LogisticRegression())])`
- [ ] Why pipelines prevent data leakage
- [ ] `ColumnTransformer` for different operations on different columns
- [ ] `FeatureUnion` for combining features

### 3.5.3 Preprocessing
- [ ] `StandardScaler` — zero mean, unit variance
- [ ] `MinMaxScaler` — scale to [0,1]
- [ ] `RobustScaler` — uses IQR, robust to outliers
- [ ] `OneHotEncoder`, `OrdinalEncoder`, `LabelEncoder`
- [ ] `SimpleImputer` — fill missing values
- [ ] `PolynomialFeatures`

### 3.5.4 Model Selection
- [ ] `train_test_split()`
- [ ] `cross_val_score()`, `cross_validate()`
- [ ] `GridSearchCV`, `RandomizedSearchCV`
- [ ] `StratifiedKFold`, `KFold`
- [ ] `learning_curve()`, `validation_curve()`

---

---

# 4. Deep Learning

## 4.1 Neural Network Fundamentals 🔴

### 4.1.1 The Neuron
- [ ] Weighted sum: `z = Σwᵢxᵢ + b`
- [ ] Activation: `a = f(z)`
- [ ] Linear vs nonlinear — why activation functions are necessary
- [ ] Universal approximation theorem — a wide enough 1-hidden-layer MLP can approximate any function

### 4.1.2 Activation Functions 🔴
- [ ] **Sigmoid**: `σ(x) = 1/(1+e⁻ˣ)` ∈ (0,1)
  - [ ] Vanishing gradient problem — gradients near 0 for large |x|
  - [ ] Not zero-centered — all activations positive
- [ ] **Tanh**: `tanh(x) = (eˣ-e⁻ˣ)/(eˣ+e⁻ˣ)` ∈ (-1,1)
  - [ ] Zero-centered, but still vanishing gradient
- [ ] **ReLU** 🔴: `max(0, x)` — the standard for hidden layers
  - [ ] Dying ReLU problem — neurons can permanently output 0
  - [ ] Computationally very cheap (just a threshold)
- [ ] **Leaky ReLU**: `max(αx, x)` where α=0.01 — fixes dying ReLU
- [ ] **GELU** 🔴: `x · Φ(x)` where Φ is Gaussian CDF — used in BERT, GPT
- [ ] **SiLU/Swish**: `x · σ(x)` — smooth, non-monotonic — used in LLaMA
- [ ] **SwiGLU** 🔴: `SiLU(xW₁) ⊙ (xW₂)` — gated, used in LLaMA 2/3, Mistral
- [ ] **Softmax** 🔴: `softmax(z)ᵢ = eᶻⁱ/Σeᶻʲ`
  - [ ] Numerical stability: subtract max(z) before exp
  - [ ] Output sums to 1, all positive → probability distribution

### 4.1.3 Loss Functions 🔴
- [ ] MSE for regression
- [ ] Binary cross-entropy for binary classification
- [ ] Categorical cross-entropy 🔴 for multiclass/language modeling
- [ ] Label smoothing 🔴 — soft targets: `y_smoothed = (1-ε)y + ε/K`
  - [ ] Prevents overconfident predictions, regularizes
  - [ ] Standard in LLM training (ε=0.1)
- [ ] Huber loss for robust regression
- [ ] **InfoNCE loss** 🔴 for contrastive learning (CLIP, SimCLR)
  - [ ] `L = -log(exp(sim(q,k⁺)/τ) / Σ exp(sim(q,kᵢ)/τ))`
  - [ ] Temperature τ controls sharpness

### 4.1.4 Backpropagation 🔴
- [ ] Forward pass: compute all activations and cache them
- [ ] Backward pass: apply chain rule from output to input
- [ ] Gradient of loss w.r.t. weights at each layer
- [ ] Implement manually for a 2-layer network
- [ ] Vanishing gradients — gradients shrink exponentially through sigmoid layers
- [ ] Exploding gradients — gradients grow exponentially (bad initialization, deep networks)
- [ ] Gradient clipping: `if ||g|| > threshold: g = g * threshold/||g||`

### 4.1.5 Weight Initialization 🔴
- [ ] All zeros — fails (symmetry breaking problem, all neurons identical)
- [ ] Large random — exploding activations
- [ ] **Xavier/Glorot**: `std = √(2/(fan_in + fan_out))` — for sigmoid/tanh
- [ ] **He/Kaiming**: `std = √(2/fan_in)` — for ReLU 🔴
- [ ] Orthogonal initialization — for RNNs

### 4.1.6 Normalization Layers 🔴
- [ ] **Batch Normalization** — normalize over batch dimension
  - [ ] `BN(x) = γ(x-μ_B)/σ_B + β` where μ_B, σ_B are batch statistics
  - [ ] Learnable parameters γ (scale) and β (shift)
  - [ ] Training: use batch stats | Inference: use running mean/var
  - [ ] Benefits: faster training, less sensitive to init, acts as regularizer
  - [ ] Problems: doesn't work with small batches, different train/inference behavior
- [ ] **Layer Normalization** 🔴 — normalize over feature dimension
  - [ ] `LN(x) = γ(x-μ_F)/σ_F + β` where stats computed per sample
  - [ ] Same behavior at train and test time
  - [ ] Standard in transformers (no dependency on batch size)
- [ ] **RMSNorm** 🔴 — simplified LayerNorm without centering
  - [ ] `RMSNorm(x) = x/RMS(x) * γ` where `RMS(x) = √(mean(x²))`
  - [ ] Used in LLaMA, Mistral — slightly faster, similar performance
- [ ] **Group Normalization** — normalize over groups of channels (for small batches)

### 4.1.7 Regularization Techniques 🔴
- [ ] **Dropout** 🔴
  - [ ] Randomly zero out fraction p of neurons during training
  - [ ] At inference: multiply weights by (1-p) OR use inverted dropout
  - [ ] Inverted dropout: scale by 1/(1-p) during training (PyTorch default)
  - [ ] Interpretation: ensemble of 2ⁿ different networks
  - [ ] Typically p=0.1–0.5; don't use in transformers (use other methods)
- [ ] **Weight Decay** — L2 penalty on weights (AdamW implements this correctly)
- [ ] **Data Augmentation** — artificially expand training data
- [ ] **Early Stopping** — stop when validation loss stops improving
- [ ] **Label Smoothing** — prevent overconfident predictions (see 4.1.3)
- [ ] **Gradient Clipping** — cap gradient norm

---

## 4.2 Convolutional Neural Networks 🟡

### 4.2.1 The Convolution Operation
- [ ] Kernel/filter slides over input, computes dot products
- [ ] Stride — step size of kernel movement
- [ ] Padding — `same` (output size = input size), `valid` (no padding)
- [ ] Output size: `floor((N + 2P - F) / S) + 1`
- [ ] Multiple filters → multiple feature maps
- [ ] Channels: `input_channels × filter_height × filter_width × output_channels`
- [ ] 1D convolution — for sequences (audio, text)
- [ ] Depthwise separable convolution — factorizes spatial + channel mixing (MobileNet)

### 4.2.2 Pooling
- [ ] Max pooling — take max in each window (translation invariance)
- [ ] Average pooling
- [ ] Global average pooling — reduce spatial dimensions to 1×1

### 4.2.3 Classic Architectures — Understand the Evolution
- [ ] **AlexNet (2012)** — first deep CNN to win ImageNet, ReLU, dropout, data augmentation
- [ ] **VGGNet (2014)** — deeper with 3×3 convolutions only
- [ ] **GoogLeNet/Inception (2014)** — inception modules, 1×1 convolutions
- [ ] **ResNet (2015)** 🔴 — residual/skip connections `y = F(x) + x`
  - [ ] Solved: vanishing gradients in very deep networks (100+ layers)
  - [ ] Same concept used in all transformers
- [ ] **EfficientNet (2019)** — neural architecture search, compound scaling

### 4.2.4 Transfer Learning with CNNs
- [ ] Pretrained on ImageNet (1M images, 1000 classes)
- [ ] Feature extraction: freeze all layers, only train new head
- [ ] Fine-tuning: unfreeze top N layers, train with low LR
- [ ] Fine-tune all layers: when you have lots of task-specific data
- [ ] This same pattern applies directly to fine-tuning LLMs

---

## 4.3 Recurrent Networks and Attention 🟡

### 4.3.1 Recurrent Neural Networks
- [ ] Hidden state: `hₜ = f(Wₕhₜ₋₁ + Wₓxₜ + b)`
- [ ] Backpropagation through time (BPTT) — unroll and apply chain rule
- [ ] Vanishing gradient over long sequences — gradients decay exponentially with distance

### 4.3.2 LSTM (Long Short-Term Memory)
- [ ] Cell state — "conveyor belt" carrying long-range information
- [ ] Forget gate: `fₜ = σ(Wf[hₜ₋₁, xₜ] + bf)` — what to forget from cell
- [ ] Input gate: `iₜ = σ(Wi[hₜ₋₁, xₜ] + bᵢ)` — what new info to add
- [ ] Cell update: `C̃ₜ = tanh(Wc[hₜ₋₁, xₜ] + bc)`
- [ ] New cell: `Cₜ = fₜ⊙Cₜ₋₁ + iₜ⊙C̃ₜ`
- [ ] Output gate: `oₜ = σ(Wo[hₜ₋₁, xₜ] + bo)`, `hₜ = oₜ⊙tanh(Cₜ)`
- [ ] Why it works: gradients flow through cell state (additive, not multiplicative)

### 4.3.3 Attention Mechanism (Pre-Transformer) 🔴
- [ ] Problem: encoder bottleneck in seq2seq — all info compressed to one vector
- [ ] Bahdanau (additive) attention:
  - [ ] Score: `eᵢⱼ = vᵀ tanh(W₁hᵢ + W₂sⱼ)`
  - [ ] Weight: `αᵢⱼ = softmax(eᵢⱼ)`
  - [ ] Context: `cⱼ = Σᵢ αᵢⱼhᵢ`
- [ ] Luong (dot-product) attention: `score = hₜᵀhs`
- [ ] This directly leads to the transformer's self-attention

---

## 4.4 The Transformer Architecture 🔴🔴🔴

### 4.4.1 Scaled Dot-Product Attention 🔴
- [ ] Inputs: Query (Q), Key (K), Value (V) matrices
- [ ] Attention: `Attention(Q,K,V) = softmax(QKᵀ/√dₖ)V`
- [ ] Why scale by √dₖ: without scaling, dot products grow large → softmax saturates → vanishing gradients
- [ ] Attention as soft database lookup: Q=query, K=keys, V=values
- [ ] Causal (masked) attention: upper triangular mask prevents attending to future
- [ ] Attention weights (α): each output position attends to all input positions

### 4.4.2 Multi-Head Attention 🔴
- [ ] Project Q, K, V into h subspaces: `Qₕ = QWᵢQ`, `Kₕ = KWᵢK`, `Vₕ = VWᵢV`
- [ ] Compute attention in each head in parallel
- [ ] Concatenate: `MultiHead = Concat(head₁,...,headₕ)Wᴼ`
- [ ] Why multiple heads: each head can attend to different aspects
- [ ] head_dim = d_model / num_heads (typical: 64 per head)
- [ ] **Multi-Query Attention (MQA)** — share K and V across heads, unique Q per head
- [ ] **Grouped-Query Attention (GQA)** 🔴 — group of heads share K,V (LLaMA 2+)
  - [ ] Tradeoff between MHA quality and MQA efficiency

### 4.4.3 Positional Encoding 🔴
- [ ] Why needed: self-attention is permutation-invariant
- [ ] **Sinusoidal** (original): `PE(pos,2i) = sin(pos/10000^(2i/d))`, `PE(pos,2i+1) = cos(...)`
- [ ] **Learned positional embeddings** (BERT): trainable lookup table
- [ ] **Relative positional encoding**: encode relative distance, not absolute position
- [ ] **RoPE (Rotary Position Embedding)** 🔴 — used in LLaMA, Mistral, GPT-NeoX
  - [ ] Rotate Q and K vectors by angle proportional to position
  - [ ] `RoPE(x, m) = x * cos(mθ) + x_rotated * sin(mθ)`
  - [ ] Encodes relative position in attention score naturally
  - [ ] Better length extrapolation than learned embeddings
- [ ] **ALiBi** — add linear bias to attention scores based on distance
- [ ] **YaRN** — extend context length of RoPE models without full retraining

### 4.4.4 Feed-Forward Network (FFN) in Transformer Block 🔴
- [ ] Position-wise (applied identically to each position)
- [ ] Two linear layers with activation: `FFN(x) = max(0, xW₁+b₁)W₂+b₂` (original)
- [ ] Expansion factor: typically 4× d_model
- [ ] **SwiGLU** 🔴 (LLaMA, Mistral): `FFN(x) = (SiLU(xW₁) ⊙ xW₂)W₃`
  - [ ] Three weight matrices instead of two
  - [ ] More expressive, empirically better

### 4.4.5 Residual Connections and Layer Norm 🔴
- [ ] Residual: `x = x + Sublayer(x)` — gradient highway
- [ ] **Pre-norm** 🔴 (modern, stable): `x = x + Sublayer(LayerNorm(x))`
- [ ] **Post-norm** (original paper): `x = LayerNorm(x + Sublayer(x))`
- [ ] Pre-norm is more stable for training very deep networks

### 4.4.6 The Transformer Block (Full) 🔴
```
Input x
  → LayerNorm (pre-norm)
  → Multi-Head Self-Attention
  → + x (residual)
  → LayerNorm (pre-norm)
  → Feed-Forward Network (SwiGLU)
  → + x (residual)
Output x'
```
- [ ] Encoder: bidirectional attention, stacked N times
- [ ] Decoder: causal attention, cross-attention to encoder, stacked N times
- [ ] Decoder-only (GPT): causal attention only, no encoder

### 4.4.7 Types of Transformer Models 🔴
- [ ] **Encoder-only (BERT family)**
  - [ ] Bidirectional: each token sees all other tokens
  - [ ] Pretraining: Masked Language Modeling (MLM) — predict [MASK] tokens
  - [ ] Best for: classification, NER, sentence embeddings
  - [ ] Models: BERT, RoBERTa, ALBERT, DeBERTa
- [ ] **Decoder-only (GPT family)** 🔴
  - [ ] Causal: each token only sees previous tokens
  - [ ] Pretraining: next-token prediction (autoregressive)
  - [ ] Generation: sample next token, append, repeat
  - [ ] Best for: generation, conversational AI, all modern LLMs
  - [ ] Models: GPT-2, GPT-3/4, LLaMA, Mistral, Claude
- [ ] **Encoder-Decoder (T5 family)**
  - [ ] Encoder processes input, decoder generates output with cross-attention
  - [ ] Best for: translation, summarization, seq2seq tasks
  - [ ] Models: T5, BART, mT5

### 4.4.8 Attention Efficiency 🔴
- [ ] Full attention: O(n²) — quadratic in sequence length
- [ ] **FlashAttention** 🔴 — IO-aware exact attention
  - [ ] Doesn't change math — same output as standard attention
  - [ ] Tiles Q, K, V to fit in SRAM (fast GPU cache) → avoids slow HBM reads
  - [ ] 2–4× faster, less memory than naive attention
  - [ ] FlashAttention-2: better work partitioning across GPU warps
  - [ ] Now standard in all serious LLM training
- [ ] Sliding window attention (Mistral) — each token attends to local window
- [ ] Sparse attention — attend to subset of tokens (fixed or learned patterns)

---

## 4.5 PyTorch 🔴

### 4.5.1 Tensor Operations
- [ ] `torch.tensor()`, `torch.zeros()`, `torch.ones()`, `torch.randn()`
- [ ] `.shape`, `.dtype`, `.device`
- [ ] Tensor arithmetic: `+`, `-`, `*`, `/`, `@` (matmul)
- [ ] `torch.matmul()`, `torch.bmm()`, `torch.einsum()`
- [ ] `.reshape()`, `.view()`, `.transpose()`, `.permute()`
- [ ] `.squeeze()`, `.unsqueeze()`, `.expand()`, `.repeat()`
- [ ] `.to('cuda')`, `.to('cpu')`, `.cuda()`, `.cpu()`
- [ ] `.float()`, `.half()`, `.bfloat16()`
- [ ] `.detach()`, `.clone()`
- [ ] `torch.cat()`, `torch.stack()`, `torch.split()`, `torch.chunk()`

### 4.5.2 Autograd
- [ ] `requires_grad=True` — enables gradient tracking
- [ ] `loss.backward()` — computes gradients via backprop
- [ ] `tensor.grad` — accumulated gradients
- [ ] `optimizer.zero_grad()` — clear gradients before new backward
- [ ] `torch.no_grad()` — disable gradient tracking (inference)
- [ ] `torch.inference_mode()` — stronger than no_grad
- [ ] Gradient accumulation: run N forward/backward passes, update once
- [ ] `tensor.detach()` — detach from computation graph

### 4.5.3 Building Models with nn.Module
- [ ] `nn.Module` — base class for all models
- [ ] `__init__`: define layers, `forward()`: define computation
- [ ] `nn.Linear(in_features, out_features)` — fully connected layer
- [ ] `nn.Embedding(num_embeddings, embedding_dim)` — lookup table
- [ ] `nn.LayerNorm()`, `nn.BatchNorm1d()`, `nn.BatchNorm2d()`
- [ ] `nn.Dropout(p)`, `nn.Dropout2d()`
- [ ] `nn.Conv1d()`, `nn.Conv2d()`
- [ ] `nn.MultiheadAttention()`
- [ ] `nn.ModuleList()` — list of modules (avoids Python list pitfall)
- [ ] `nn.ModuleDict()` — dict of modules
- [ ] `nn.Sequential()` — chain modules
- [ ] `model.parameters()` — iterator over all trainable parameters
- [ ] `model.train()` / `model.eval()` — sets training/inference mode

### 4.5.4 Training Loop 🔴
```python
for epoch in range(num_epochs):
    model.train()
    for batch in dataloader:
        optimizer.zero_grad()           # clear gradients
        outputs = model(batch['input']) # forward pass
        loss = criterion(outputs, batch['target'])
        loss.backward()                 # compute gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm) # clip
        optimizer.step()                # update weights
        scheduler.step()               # update LR
    
    model.eval()
    with torch.no_grad():
        # validation loop
```

### 4.5.5 DataLoader
- [ ] `torch.utils.data.Dataset` — abstract class, implement `__len__` and `__getitem__`
- [ ] `torch.utils.data.DataLoader` — batching, shuffling, parallel loading
  - [ ] `batch_size`, `shuffle`, `num_workers`, `pin_memory`, `drop_last`
- [ ] Custom `collate_fn` — for variable-length sequences (padding)
- [ ] `torch.utils.data.random_split()` — split dataset

### 4.5.6 Mixed Precision Training 🔴
- [ ] Why: FP32 needs 4 bytes/param, FP16/BF16 needs 2 bytes
- [ ] **BF16 vs FP16**:
  - [ ] BF16: same range as FP32 (8 exponent bits), less precision (7 mantissa)
  - [ ] FP16: more precision (10 mantissa), but narrow range → overflow
  - [ ] BF16 preferred for LLM training (stable, wide range)
- [ ] `torch.cuda.amp.autocast()` — automatic mixed precision
- [ ] `torch.cuda.amp.GradScaler()` — scale loss to prevent FP16 underflow
- [ ] Modern: just use BF16 throughout (no scaler needed)

### 4.5.7 Gradient Checkpointing 🔴
- [ ] Normal training: save all activations for backward pass (memory-heavy)
- [ ] Gradient checkpointing: save only some activations, recompute others during backward
- [ ] Tradeoff: uses ~√n memory instead of O(n), at cost of ~33% more compute
- [ ] `torch.utils.checkpoint.checkpoint()` in PyTorch
- [ ] Essential for training large models on limited GPU memory

### 4.5.8 Distributed Training 🔴
- [ ] **DataParallel (DP)** — replicate model on each GPU, split batch
  - [ ] Simple but inefficient: one GPU is master, communication bottleneck
- [ ] **DistributedDataParallel (DDP)** 🔴 — correct multi-GPU
  - [ ] Each GPU has full model + full copy of optimizer states
  - [ ] Gradients synchronized via AllReduce (ring topology)
  - [ ] Launch with `torchrun` or `torch.distributed.launch`
- [ ] **FSDP (Fully Sharded Data Parallelism)** 🔴
  - [ ] Shard model parameters, optimizer states, gradients across GPUs
  - [ ] Each GPU holds 1/N of each weight
  - [ ] Gather weights just-in-time for computation, then discard
  - [ ] Can train models too large for a single GPU
- [ ] **Tensor Parallelism** — split individual weight matrices across GPUs
- [ ] **Pipeline Parallelism** — split layers across GPUs
- [ ] **DeepSpeed ZeRO** — zero redundancy optimizer
  - [ ] ZeRO-1: shard optimizer states
  - [ ] ZeRO-2: + shard gradients
  - [ ] ZeRO-3: + shard parameters (= FSDP)

---

---

# 5. Natural Language Processing (NLP)

## 5.1 Text Processing Fundamentals 🔴

### 5.1.1 Text Preprocessing
- [ ] Tokenization — splitting text into tokens
  - [ ] Word tokenization
  - [ ] Sentence tokenization
  - [ ] Subword tokenization (modern approach)
- [ ] Lowercasing, punctuation handling
- [ ] Stop word removal (less important for deep learning)
- [ ] Stemming (Porter, Snowball) and Lemmatization
- [ ] Regular expressions for text cleaning

### 5.1.2 Classical Text Representations
- [ ] Bag of Words (BoW) — frequency count of words
- [ ] TF-IDF — Term Frequency × Inverse Document Frequency
  - [ ] `TF(t,d) = count(t in d) / |d|`
  - [ ] `IDF(t) = log(|D| / |{d: t∈d}|)`
  - [ ] `TF-IDF(t,d) = TF(t,d) × IDF(t)`
- [ ] n-grams — sequence of n tokens
- [ ] Limitations: sparse, no semantic meaning, no order

### 5.1.3 Word Embeddings 🔴
- [ ] **Word2Vec** — learn dense word vectors from context
  - [ ] Skip-gram: predict context words from center word
  - [ ] CBOW: predict center word from context words
  - [ ] Negative sampling loss
  - [ ] Properties: `king - man + woman ≈ queen`
- [ ] **GloVe** — global co-occurrence statistics
- [ ] **FastText** — subword embeddings (handles rare/misspelled words)
- [ ] Properties of good embeddings: semantic similarity, analogies
- [ ] Limitations: one vector per word, no context (polysemy problem)

---

## 5.2 Subword Tokenization 🔴

### 5.2.1 Why Subword Tokenization
- [ ] Word-level: unknown words, large vocabulary
- [ ] Character-level: very long sequences, loses word structure
- [ ] Subword: balance — handles unknown words, reasonable sequence length

### 5.2.2 Byte Pair Encoding (BPE) 🔴
- [ ] Algorithm:
  1. Start with character vocabulary
  2. Count all adjacent pairs in training corpus
  3. Merge the most frequent pair into a new token
  4. Repeat until vocabulary size reached
- [ ] Vocabulary size: typically 32K–100K
- [ ] Used in: GPT-2, GPT-3, LLaMA, RoBERTa

### 5.2.3 WordPiece
- [ ] Similar to BPE but merges that maximize likelihood of training data
- [ ] Uses `##` prefix for continuation tokens
- [ ] Used in: BERT, mBERT

### 5.2.4 SentencePiece 🔴
- [ ] Language-agnostic: treats text as raw Unicode characters (no whitespace assumption)
- [ ] Works for all languages including Indic scripts
- [ ] Implements BPE and Unigram LM
- [ ] Used in: T5, LLaMA, multilingual models
- [ ] `sentencepiece` Python library — training and encoding

### 5.2.5 Tokenization Challenges for Indian Languages ⭐
- [ ] Devanagari characters tokenized as multiple bytes
- [ ] One Hindi word → 5–20 tokens with English-trained BPE
- [ ] Solution: train tokenizer on Indic corpus, joint vocabulary
- [ ] BERT-style WordPiece for Indic (IndicBERT)
- [ ] Building custom SentencePiece tokenizer for Hindi/Tamil/Telugu

---

## 5.3 Classic NLP Tasks and Approaches 🟡

### 5.3.1 Text Classification
- [ ] Sentiment analysis, topic classification, spam detection
- [ ] Before deep learning: TF-IDF + logistic regression / SVM
- [ ] With deep learning: CNN/LSTM + embeddings
- [ ] Modern: fine-tune BERT/RoBERTa

### 5.3.2 Named Entity Recognition (NER)
- [ ] Identify and classify entities: PERSON, ORG, LOC, DATE
- [ ] BIO tagging scheme (Beginning, Inside, Outside)
- [ ] Sequence labeling with CRF, LSTM-CRF
- [ ] Modern: token classification with BERT

### 5.3.3 Machine Translation
- [ ] Sequence-to-sequence with attention
- [ ] BLEU score evaluation
- [ ] Multilingual models: mBART, OPUS-MT, NLLB (Meta)

### 5.3.4 Question Answering
- [ ] Extractive QA: find answer span in context (SQuAD benchmark)
- [ ] Generative QA: generate answer
- [ ] Open-domain QA: retrieve + read

---

---

# 6. Large Language Models (LLMs)

## 6.1 Language Modeling Theory 🔴

### 6.1.1 What is a Language Model
- [ ] A probability distribution over sequences: `P(w₁, w₂, ..., wₙ)`
- [ ] Autoregressive factorization: `P(w₁...wₙ) = Π P(wₜ | w₁...wₜ₋₁)`
- [ ] Training objective: minimize negative log-likelihood = minimize cross-entropy
- [ ] Perplexity: `PPL = exp(CE)` — geometric mean of inverse probabilities
- [ ] Why next-token prediction → general intelligence (emergent capabilities)

### 6.1.2 Scaling Laws 🔴
- [ ] **Kaplan et al. (2020)** — "Scaling Laws for Neural Language Models" (OpenAI)
  - [ ] Loss scales as power law: `L(N) ∝ N^(-0.076)`, `L(D) ∝ D^(-0.095)`
  - [ ] Optimal: scale parameters and data proportionally
- [ ] **Chinchilla (2022)** 🔴 — "Training Compute-Optimal LLMs" (DeepMind)
  - [ ] Kaplan's models were undertrained
  - [ ] **Chinchilla optimal: ~20 tokens per parameter**
  - [ ] Example: 7B model → need ≥140B training tokens
  - [ ] Impact: all modern models (LLaMA, Mistral) follow this
- [ ] Compute budget C = 6ND (approximate)
  - [ ] N = model parameters, D = training tokens, 6 = FLOPs per token per param (FWD+BWD)
- [ ] Emergent abilities — capabilities that appear suddenly at scale
  - [ ] Few-shot learning, arithmetic, chain-of-thought, code generation

### 6.1.3 Modern LLM Architecture Details 🔴
**LLaMA architecture (Meta, 2023) — study this:**
- [ ] RMSNorm (not LayerNorm) — at beginning of each block
- [ ] SwiGLU activation in FFN
- [ ] RoPE positional embedding
- [ ] No bias terms in linear layers
- [ ] Grouped-Query Attention (LLaMA 2+)
- [ ] Vocabulary: 32K (LLaMA 1), 128K (LLaMA 3)

**Mistral 7B (2023):**
- [ ] Sliding window attention — local 4K window
- [ ] Rolling KV cache with sliding window
- [ ] Grouped-Query Attention

---

## 6.2 Text Generation 🔴

### 6.2.1 Greedy Decoding
- [ ] At each step, pick the highest probability token
- [ ] Deterministic, fast, but often suboptimal (missing non-greedy paths)

### 6.2.2 Beam Search
- [ ] Keep top-k ("beams") partial sequences at each step
- [ ] More compute, often better quality for translation/summarization
- [ ] Problems: repetition, length bias

### 6.2.3 Sampling-Based Methods 🔴
- [ ] **Temperature sampling** 🔴: `P(token) ∝ logit/T`
  - [ ] T=0: greedy | T=1: original distribution | T>1: more random
- [ ] **Top-k sampling** 🔴: sample from k most probable tokens
  - [ ] Problem: k=50 can be too many in low-entropy situations
- [ ] **Top-p (nucleus) sampling** 🔴: sample from smallest set with cumulative prob ≥ p
  - [ ] p=0.9 or 0.95 typical
  - [ ] Adapts to distribution: fewer tokens when confident, more when uncertain
- [ ] **Min-p sampling** (newer): minimum probability relative to top token
- [ ] **Repetition penalty** — reduce probability of recently generated tokens

### 6.2.4 KV Cache 🔴
- [ ] During generation, K and V for previous tokens don't change
- [ ] Cache K, V for all previous tokens → only compute attention for new token
- [ ] Memory: `batch_size × num_layers × num_kv_heads × max_seq_len × head_dim × 2 × bytes_per_param`
- [ ] KV cache quantization: INT8 or INT4 KV cache

---

## 6.3 Prompting Techniques 🔴

### 6.3.1 Basic Prompting
- [ ] Zero-shot prompting — no examples in prompt
- [ ] One-shot prompting — one example
- [ ] Few-shot prompting 🔴 — multiple examples, format, and context
  - [ ] In-context learning: model learns from examples without weight updates
- [ ] System prompt — role and context for the model
- [ ] Chat format: `[system], [user], [assistant]` turn structure

### 6.3.2 Chain-of-Thought (CoT) 🔴
- [ ] "Let's think step by step" — zero-shot CoT
- [ ] Few-shot CoT: provide reasoning examples
- [ ] Why it works: allocates more compute (tokens) to reasoning
- [ ] Chain-of-thought on math, logic, commonsense tasks
- [ ] Paper: Wei et al. (2022) "Chain-of-Thought Prompting Elicits Reasoning in LLMs"

### 6.3.3 Advanced Prompting
- [ ] **Self-consistency** — sample multiple CoT paths, majority vote on answer
- [ ] **Tree of Thoughts (ToT)** — explore reasoning tree, not just chain
- [ ] **ReAct** — Reasoning + Acting: interleave thought and tool use
- [ ] **Automatic Prompt Engineering (APE)** — LLM generates and evaluates prompts
- [ ] **Meta-prompting** — outer model routes to specialized inner prompts

### 6.3.4 Prompt Engineering Best Practices
- [ ] Be explicit about output format (JSON, markdown, specific fields)
- [ ] Use XML/delimiter tags to separate sections
- [ ] Provide negative examples (what NOT to do)
- [ ] Specify length, style, audience
- [ ] Roleplay / persona prompting
- [ ] Step-by-step instruction prompting

---

## 6.4 Retrieval-Augmented Generation (RAG) 🔴

### 6.4.1 Why RAG
- [ ] Overcome knowledge cutoff
- [ ] Reduce hallucination on factual claims
- [ ] Private/custom knowledge without fine-tuning
- [ ] Cheaper than fine-tuning (no GPU required)

### 6.4.2 Text Embeddings 🔴
- [ ] Dense vectors representing semantic meaning of text
- [ ] Similar texts → similar vectors → small cosine distance
- [ ] Embedding models: `text-embedding-3-small/large` (OpenAI), `E5-large`, `BGE-M3`
- [ ] Sentence-BERT architecture — siamese network with pooling
- [ ] Dimensionality: 384, 768, 1536, 3072 common
- [ ] Normalization: L2 normalize embeddings before cosine similarity

### 6.4.3 Vector Databases 🔴
- [ ] **FAISS** — library for efficient similarity search
  - [ ] Flat index: exact search (slow for large datasets)
  - [ ] IVF index: inverted file with clusters (approximate, faster)
  - [ ] HNSW: hierarchical navigable small world graph (best accuracy/speed tradeoff)
- [ ] **Chroma** — easiest to start with, in-memory and persistent
- [ ] **Qdrant** — production-grade, Rust backend, filtering
- [ ] **Weaviate** — hybrid search (dense + BM25 keyword)
- [ ] **pgvector** — Postgres extension (great if you already use Postgres)
- [ ] **Pinecone** — fully managed, serverless

### 6.4.4 Chunking Strategies 🔴
- [ ] Fixed-size chunking — N characters with overlap
- [ ] Recursive text splitting — split by `\n\n`, `\n`, ` ` etc.
- [ ] Semantic chunking — split at semantic boundaries
- [ ] Document-aware — respect headings, tables, code blocks
- [ ] Chunk size vs overlap tradeoff
- [ ] Metadata: source, page, section — for filtering

### 6.4.5 Retrieval Methods
- [ ] Dense retrieval — embed query, find top-k similar chunks
- [ ] Sparse (BM25) — keyword-based, good for exact phrases
- [ ] Hybrid search — combine dense + sparse with RRF (Reciprocal Rank Fusion)
- [ ] Re-ranking — cross-encoder model re-scores retrieved chunks

### 6.4.6 Advanced RAG 🟢
- [ ] **HyDE** — generate hypothetical document from query, embed that
- [ ] **RAG Fusion** — multiple query variations, merge rankings
- [ ] **Contextual compression** — extract only relevant parts of chunks
- [ ] **Self-RAG** — model decides when to retrieve
- [ ] **GraphRAG** (Microsoft) — knowledge graph over documents

### 6.4.7 RAG Evaluation
- [ ] Retrieval: recall@k, precision@k, MRR (Mean Reciprocal Rank)
- [ ] Generation: faithfulness (hallucination), answer relevance, context relevance
- [ ] RAGAS framework for automated RAG evaluation

---

---

# 7. LLM Training & Fine-Tuning

## 7.1 Pretraining Data 🔴

### 7.1.1 Data Collection
- [ ] Common Crawl — multi-petabyte web crawl, raw and noisy
- [ ] C4 — cleaned subset of Common Crawl (T5's training data)
- [ ] The Pile (EleutherAI) — 825GB, 22 diverse sources
- [ ] RedPajama v2 — 30T tokens, Common Crawl based
- [ ] Dolma (AllenAI) — open, documented, diverse
- [ ] FineWeb (HuggingFace) — high-quality filtered CommonCrawl

### 7.1.2 Data Cleaning Pipeline
- [ ] Language identification — `fasttext` LID model
- [ ] Quality filtering:
  - [ ] Perplexity-based (KenLM scoring)
  - [ ] Rule-based heuristics (line lengths, alphanumeric ratio, stop words)
  - [ ] Classifier-based (trained on high-quality vs low-quality docs)
- [ ] Deduplication:
  - [ ] Exact deduplication — hash (MD5, SHA256) and remove duplicates
  - [ ] MinHash LSH — fuzzy dedup (near-duplicate documents)
  - [ ] Suffix array — substring-level dedup
- [ ] Safety filtering — remove harmful content
- [ ] `cc_net` — Common Crawl processing pipeline (used by Meta, BigScience)

### 7.1.3 Data Mixing
- [ ] Mixing ratio: how much web text vs books vs code vs Wikipedia
- [ ] Domain proportions affect model capabilities
- [ ] Upsampling high-quality sources
- [ ] Data curricula — order of data presentation matters

---

## 7.2 Instruction Fine-Tuning (SFT) 🔴

### 7.2.1 What is SFT
- [ ] Fine-tune pretrained LLM on instruction → response pairs
- [ ] Teaches the model to "follow instructions" vs just "complete text"
- [ ] Training objective: same cross-entropy, but only on response tokens (mask prompt loss)

### 7.2.2 Instruction Data Formats
- [ ] Alpaca format: `{"instruction": ..., "input": ..., "output": ...}`
- [ ] ShareGPT format: multi-turn `conversations` list with `from` and `value`
- [ ] OpenChat format: `<|system|>`, `<|user|>`, `<|assistant|>` tokens
- [ ] Chat templates — `tokenizer.apply_chat_template()`

### 7.2.3 Creating Instruction Data
- [ ] Human-written (highest quality, expensive)
- [ ] Self-Instruct — LLM generates new instructions from seed examples
- [ ] Distillation — generate responses from stronger model (GPT-4 → LLaMA)
  - [ ] Legal considerations of distilling from OpenAI models
- [ ] **LIMA (2023)** — 1000 carefully curated examples = strong performance
  - [ ] Quality >> Quantity for instruction tuning

### 7.2.4 Training Setup for SFT
- [ ] Learning rate: typically 1e-5 to 5e-5 (much lower than pretraining)
- [ ] Epochs: 1–3 (more risks catastrophic forgetting)
- [ ] Batch size: large (pack sequences to fill context window)
- [ ] Sequence packing — concatenate multiple examples to fill context window
- [ ] Loss masking — compute loss only on assistant response tokens

---

## 7.3 RLHF and Alignment 🔴

### 7.3.1 Why Alignment
- [ ] Pretrained model ≠ helpful assistant
- [ ] Problems: harmful outputs, sycophancy, hallucination, following instructions poorly
- [ ] Goal: make model helpful, harmless, honest

### 7.3.2 RLHF Pipeline 🔴
- [ ] **Step 1: SFT** — supervised fine-tune on demonstrations
- [ ] **Step 2: Reward Model Training**
  - [ ] Human annotators rank responses: A > B for same prompt
  - [ ] Reward model: takes (prompt, response) → scalar reward score
  - [ ] Bradley-Terry model for pairwise preferences
  - [ ] Loss: `L = -log σ(r(x, yw) - r(x, yl))` where yw = preferred, yl = rejected
- [ ] **Step 3: PPO Optimization**
  - [ ] Policy (LLM) generates responses
  - [ ] Reward model scores them
  - [ ] PPO updates policy to maximize reward
  - [ ] KL penalty: `R_total = R_reward - β × KL(policy || ref_policy)` — prevents reward hacking

### 7.3.3 Direct Preference Optimization (DPO) 🔴
- [ ] Paper: Rafailov et al. (2023) — "Direct Preference Optimization"
- [ ] Bypass explicit reward model
- [ ] Loss: `L_DPO = -log σ(β[log(π(yw|x)/π_ref(yw|x)) - log(π(yl|x)/π_ref(yl|x))])`
- [ ] Requires: SFT model as reference + preference pairs (prompt, chosen, rejected)
- [ ] Simpler and more stable than RLHF, now dominant approach
- [ ] `trl` library: `DPOTrainer`

### 7.3.4 Constitutional AI (Anthropic) 🔴
- [ ] Paper: Bai et al. (2022)
- [ ] AI provides its own feedback based on a "constitution" (principles)
- [ ] Step 1: Generate response → critique with constitution → revise
- [ ] Step 2: RLAIF — use AI preferences instead of human preferences
- [ ] Scales feedback without humans for every example

### 7.3.5 Other Alignment Methods
- [ ] **KTO** — Kahneman-Tversky Optimization (just preferred/rejected labels, no pairs)
- [ ] **ORPO** — combined SFT + DPO in one loss
- [ ] **SimPO** — simplified preference optimization (no reference model)
- [ ] **GRPO** — Group Relative Policy Optimization (used in DeepSeek-R1)

---

## 7.4 Parameter-Efficient Fine-Tuning (PEFT) 🔴

### 7.4.1 LoRA (Low-Rank Adaptation) 🔴
- [ ] Paper: Hu et al. (2021) "LoRA: Low-Rank Adaptation of Large Language Models"
- [ ] Insight: weight updates during fine-tuning are low-rank
- [ ] Freeze base model weights W₀
- [ ] Add low-rank matrices: `W = W₀ + BA` where `B ∈ R^(d×r)`, `A ∈ R^(r×k)`, `r << min(d,k)`
- [ ] Only train A and B (much fewer parameters)
- [ ] Merge at inference: `W_merged = W₀ + BA` (no latency overhead)
- [ ] Rank r: typically 4, 8, 16, 64 — higher = more parameters = better but more memory
- [ ] Alpha: `α/r` scaling factor (typically α=r or α=2r)
- [ ] Which modules: usually `q_proj`, `v_proj`, sometimes `k_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`

### 7.4.2 QLoRA 🔴
- [ ] Paper: Dettmers et al. (2023) "QLoRA: Efficient Finetuning of Quantized LLMs"
- [ ] Quantize base model to 4-bit (NF4 quantization)
- [ ] Apply LoRA on top of quantized base model
- [ ] Key innovations: NF4 (NormalFloat4), double quantization, paged optimizers
- [ ] Enables fine-tuning 65B model on a single 48GB GPU
- [ ] `bitsandbytes` library for 4-bit loading, `peft` library for LoRA

### 7.4.3 Other PEFT Methods
- [ ] **Prefix Tuning** — prepend trainable soft tokens to input
- [ ] **Prompt Tuning** — learn soft prompt embeddings
- [ ] **Adapter Layers** — add small trainable modules between transformer layers
- [ ] **IA³** — scale activations with learned vectors

### 7.4.4 Model Quantization 🔴
- [ ] **Why**: reduce memory, increase throughput
- [ ] **GPTQ** 🔴 — post-training quantization
  - [ ] Quantize row by row using Hessian information
  - [ ] Minimize quantization error per layer
  - [ ] INT4 GPTQ achieves near-FP16 quality
- [ ] **AWQ (Activation-aware Weight Quantization)** 🔴
  - [ ] Protect salient weights (those with large activation magnitudes)
  - [ ] Better than GPTQ for many tasks, faster quantization
- [ ] **GGUF/llama.cpp** — format for CPU inference (various bit widths)
- [ ] **bitsandbytes** — 8-bit and 4-bit loading (NF4)
- [ ] Quantization-Aware Training (QAT) — quantize during training

---

## 7.5 Training Infrastructure 🔴

### 7.5.1 The Hugging Face Ecosystem
- [ ] `transformers` — model architectures, tokenizers, pipelines
  - [ ] `AutoTokenizer.from_pretrained()`, `AutoModelForCausalLM.from_pretrained()`
  - [ ] `pipeline()` for high-level API
  - [ ] `Trainer` class for training
- [ ] `datasets` — loading, processing, streaming large datasets
  - [ ] `load_dataset()` from Hub or local
  - [ ] `.map()`, `.filter()`, `.select()`, `.shuffle()`
  - [ ] Streaming mode for datasets too large to fit in memory
- [ ] `peft` — LoRA, QLoRA, prefix tuning
  - [ ] `LoraConfig`, `get_peft_model()`
- [ ] `trl` — SFT, DPO, PPO training
  - [ ] `SFTTrainer`, `DPOTrainer`, `PPOTrainer`
- [ ] `accelerate` — distributed training wrapper (DDP, FSDP, DeepSpeed)
- [ ] Hugging Face Hub — model/dataset hosting
  - [ ] `push_to_hub()`, `from_pretrained()` with Hub models
  - [ ] Model cards — documenting training details, limitations

### 7.5.2 DeepSpeed 🔴
- [ ] ZeRO Stage 1: shard optimizer states across GPUs
- [ ] ZeRO Stage 2: + shard gradients
- [ ] ZeRO Stage 3: + shard parameters (like FSDP)
- [ ] ZeRO-Offload: offload to CPU memory
- [ ] Integration with HuggingFace Trainer via `deepspeed_config.json`
- [ ] Key config params: `bf16`, `zero_optimization`, `gradient_accumulation_steps`

---

---

# 8. Generative AI — Images, Audio, Video

## 8.1 Diffusion Models 🔴

### 8.1.1 DDPM (Denoising Diffusion Probabilistic Models)
- [ ] Forward process: gradually add Gaussian noise over T steps
  - [ ] `q(xₜ|xₜ₋₁) = N(xₜ; √(1-βₜ)xₜ₋₁, βₜI)`
  - [ ] Closed form: `q(xₜ|x₀) = N(xₜ; √ᾱₜx₀, (1-ᾱₜ)I)` where `ᾱₜ = Π(1-βₛ)`
- [ ] Reverse process: learn to denoise step by step
  - [ ] `pθ(xₜ₋₁|xₜ) = N(xₜ₋₁; μθ(xₜ,t), σₜ²I)`
- [ ] Training objective: predict the added noise `ε`
  - [ ] `L = E[||ε - εθ(√ᾱₜx₀ + √(1-ᾱₜ)ε, t)||²]`
- [ ] U-Net architecture as denoiser (with attention)

### 8.1.2 DDIM (Denoising Diffusion Implicit Models)
- [ ] Deterministic sampler — same model, much faster
- [ ] Fewer sampling steps: 50 instead of 1000
- [ ] DDIM inversion — encode real image back to noise

### 8.1.3 Latent Diffusion Models (Stable Diffusion) 🔴
- [ ] Diffuse in latent space of a VAE — 8× smaller than pixel space
- [ ] VAE encoder: image → latent `z`
- [ ] U-Net denoiser: operates on latent, conditioned on text
- [ ] VAE decoder: latent → image
- [ ] Text conditioning via cross-attention with CLIP text encoder
- [ ] **Classifier-Free Guidance (CFG)**: `output = uncond + scale × (cond - uncond)`
  - [ ] Higher guidance scale = more faithful to prompt, less diverse

### 8.1.4 CLIP 🔴
- [ ] Contrastive Language-Image Pretraining (OpenAI, 2021)
- [ ] Jointly train image encoder (ViT) + text encoder (transformer)
- [ ] Contrastive loss: maximize similarity of matching pairs, minimize mismatches
- [ ] Zero-shot image classification: compare image embedding with class name embeddings
- [ ] Foundation for text-guided generation and multimodal AI

### 8.1.5 Modern Image Generation
- [ ] SDXL — larger U-Net, better quality
- [ ] **FLUX.1** — Flow Matching + transformer architecture, state-of-art (2024)
- [ ] Flow Matching — alternative to DDPM, more efficient training
- [ ] **ControlNet** — conditional generation with extra inputs (depth, edges, pose)
- [ ] **LoRA for images** — fine-tune Stable Diffusion on custom style/subject
- [ ] DreamBooth — few-shot personalization of image models

---

## 8.2 Vision Transformers 🟡

### 8.2.1 ViT (Vision Transformer)
- [ ] Patch embedding: divide image into 16×16 patches, each patch = a token
- [ ] Flatten patches + linear projection = "visual tokens"
- [ ] Add [CLS] token + position embeddings
- [ ] Run standard transformer encoder
- [ ] Use [CLS] representation for classification

### 8.2.2 Self-Supervised Vision Models
- [ ] DINO / DINOv2 (Facebook) — self-distillation, excellent features
- [ ] MAE (Masked Autoencoders) — mask 75% of patches, reconstruct
- [ ] Used as visual backbones for multimodal LLMs

---

## 8.3 Multimodal LLMs 🔴

### 8.3.1 Architecture Pattern
- [ ] Vision encoder (ViT or CLIP) → processes image
- [ ] Projection layer (MLP or Q-Former) → maps visual tokens to LLM dimension
- [ ] LLM (decoder-only) → processes concatenated visual + text tokens

### 8.3.2 Key Models to Study
- [ ] **LLaVA** — simple projection MLP, visual instruction tuning
- [ ] **Flamingo** (DeepMind) — cross-attention between visual and text streams
- [ ] **GPT-4V / GPT-4o** — native multimodal
- [ ] **Claude 3** (Anthropic) — strong document and image understanding
- [ ] **Gemini** (Google) — natively multimodal, interleaved image+text training
- [ ] **Qwen-VL**, **InternVL** — strong open-source multimodal models

### 8.3.3 Training Multimodal Models
- [ ] Stage 1: Align vision-language with frozen LLM (train only projector)
- [ ] Stage 2: Full visual instruction tuning (train projector + LLM)
- [ ] Visual instruction data: LLaVA-Instruct, ShareGPT4V

---

## 8.4 Speech and Audio AI 🟡

### 8.4.1 Audio Fundamentals
- [ ] Waveform — raw audio signal, amplitude vs time
- [ ] Sample rate — samples per second (16kHz, 22kHz, 44kHz)
- [ ] Short-Time Fourier Transform (STFT) — frequency spectrum over time
- [ ] Spectrogram — 2D visualization of frequency over time
- [ ] Mel spectrogram — frequency on mel scale (perceptual)
- [ ] MFCCs — Mel-Frequency Cepstral Coefficients (classical feature)

### 8.4.2 Speech Recognition (ASR)
- [ ] CTC (Connectionist Temporal Classification) loss — aligns output to input without alignment labels
- [ ] **Whisper** 🔴 (OpenAI) — encoder-decoder transformer, multilingual
  - [ ] 680K hours of multilingual audio
  - [ ] Models: tiny, base, small, medium, large-v2, large-v3
  - [ ] Task tokens: language, transcribe vs translate, timestamps
- [ ] wav2vec 2.0 (Facebook) — self-supervised speech representation
- [ ] Conformer — CNN + Transformer hybrid for audio

### 8.4.3 Text-to-Speech (TTS)
- [ ] End-to-end TTS: text → waveform
- [ ] **VITS** — variational inference + adversarial + flow matching
- [ ] **StyleTTS2** — style-based TTS
- [ ] **Bark** (Suno) — multi-lingual TTS with voice cloning
- [ ] **F5-TTS** / **E2 TTS** — flow matching TTS, excellent quality (2024)
- [ ] Voice cloning — few-shot speaker adaptation
- [ ] ⭐ Indic TTS — AI4Bharat TTS models for 22 Indian languages

---

---

# 9. Agentic AI

## 9.1 Fundamentals of AI Agents 🔴

### 9.1.1 What is an Agent
- [ ] An agent perceives environment, takes actions, and pursues goals
- [ ] LLM agent = LLM as reasoning engine + tools + memory + planning
- [ ] Agent loop: **Observe → Think → Act → Observe** (repeat)
- [ ] Agents vs chatbots: multi-step, real-world actions, non-deterministic

### 9.1.2 ReAct Framework 🔴
- [ ] Paper: Yao et al. (2022) "ReAct: Synergizing Reasoning and Acting in LLMs"
- [ ] Interleave `Thought:` and `Action:` and `Observation:` in context
- [ ] Thought: reason about situation
- [ ] Action: call a tool
- [ ] Observation: tool result
- [ ] Repeat until final answer

### 9.1.3 Agent Patterns
- [ ] **Single-step** — one action to complete task
- [ ] **Multi-step** — plan and execute over many actions
- [ ] **Plan-then-Execute** — generate full plan, then execute
- [ ] **Dynamic replanning** — replan based on observations
- [ ] **Reflexion** — self-critique and retry failed actions

---

## 9.2 Tool Use and Function Calling 🔴

### 9.2.1 Function Calling
- [ ] Define functions as JSON schema: name, description, parameters
- [ ] Model outputs: which function to call and with what arguments
- [ ] Execute function, return result to model
- [ ] Parallel function calling — multiple tools at once
- [ ] OpenAI format: `tools=[{"type": "function", "function": {...}}]`
- [ ] Anthropic format: `tools=[{"name": ..., "description": ..., "input_schema": {...}}]`

### 9.2.2 Common Agent Tools
- [ ] **Web search** (Tavily, Brave, Exa, SerpAPI) — real-time information
- [ ] **Python REPL** — code execution, data analysis, visualization
- [ ] **File system** — read, write, create files
- [ ] **Web browser** (Playwright) — scrape pages, fill forms, click buttons
- [ ] **APIs** — calling external REST/GraphQL APIs
- [ ] **Database queries** — SQL execution
- [ ] **Email/calendar** — read/send emails, manage events
- [ ] **Shell commands** — system operations
- [ ] **Computer use** — full desktop/browser control (Anthropic CUA)

### 9.2.3 Tool Design Principles
- [ ] Clear, specific descriptions (LLM reads the description to decide when to use)
- [ ] Well-typed parameters with descriptions
- [ ] Idempotent when possible
- [ ] Error handling — tool should return structured errors, not crash

---

## 9.3 Memory for Agents 🔴

### 9.3.1 Types of Agent Memory
- [ ] **In-context memory** — everything in the current context window
- [ ] **External/episodic memory** — past conversations stored in vector DB
- [ ] **Semantic memory** — facts stored as key-value or knowledge graph
- [ ] **Procedural memory** — learned skills stored as code or few-shot examples

### 9.3.2 Context Window Management
- [ ] Context limits: 8K, 32K, 128K, 200K, 1M tokens
- [ ] The "lost in the middle" problem — LLMs forget things in middle of context
- [ ] Summary memory — compress old turns into summaries
- [ ] Sliding window — keep only recent N turns + summary
- [ ] Selective retrieval — retrieve relevant past turns via embeddings

---

## 9.4 Multi-Agent Systems 🔴

### 9.4.1 Why Multi-Agent
- [ ] Parallelization — run multiple agents simultaneously
- [ ] Specialization — expert agents for different domains
- [ ] Verification — one agent checks another's work
- [ ] Overcoming single-agent context limits

### 9.4.2 Multi-Agent Patterns
- [ ] **Orchestrator-Worker** — manager agent decomposes task, assigns to workers
- [ ] **Pipeline** — sequential handoff between agents
- [ ] **Debate** — agents argue, judge decides
- [ ] **Ensemble** — aggregate outputs from multiple agents
- [ ] **Hierarchical** — agents at multiple levels of abstraction

### 9.4.3 LangGraph 🔴
- [ ] Graph-based agent workflows (nodes + edges + state)
- [ ] Nodes: Python functions or LLM calls
- [ ] Edges: conditional routing (`if error → retry node`)
- [ ] State: typed dict passed between nodes
- [ ] Cycles: loops in graphs enable retry/reflection
- [ ] Human-in-the-loop: `interrupt_before` / `interrupt_after` for human approval
- [ ] Persistence: save/resume agent state

### 9.4.4 Agent Communication Protocols
- [ ] **MCP (Model Context Protocol)** 🔴 (Anthropic)
  - [ ] Standard protocol for LLMs to connect to external tools/data
  - [ ] MCP server: exposes tools and resources
  - [ ] MCP client: LLM that calls server tools
  - [ ] Transport: stdio (local) or SSE (remote)
- [ ] **A2A (Agent-to-Agent)** (Google) — emerging standard
- [ ] OpenAPI specs for tool definitions

---

## 9.5 Frameworks 🔴

### 9.5.1 LangChain
- [ ] LCEL (LangChain Expression Language) — `|` pipe operator for chaining
- [ ] `ChatPromptTemplate`, `SystemMessage`, `HumanMessage`
- [ ] `ChatOpenAI`, `ChatAnthropic` — LLM wrappers
- [ ] Output parsers: `StrOutputParser`, `JsonOutputParser`, `PydanticOutputParser`
- [ ] Runnables: `RunnablePassthrough`, `RunnableLambda`, `RunnableParallel`
- [ ] Memory: `ConversationBufferMemory`, `ConversationSummaryMemory`

### 9.5.2 LlamaIndex
- [ ] Document loading — `SimpleDirectoryReader`, various loaders
- [ ] Node parsing and indexing
- [ ] `VectorStoreIndex` — builds RAG pipeline
- [ ] Query engines — `as_query_engine()`
- [ ] Sub-question query engine — breaks complex queries into sub-questions
- [ ] Knowledge graphs with `KnowledgeGraphIndex`

### 9.5.3 AutoGen / AG2
- [ ] Conversational multi-agent: agents talk to each other
- [ ] `ConversableAgent`, `AssistantAgent`, `UserProxyAgent`
- [ ] Group chats with routing
- [ ] Code execution agent

### 9.5.4 CrewAI
- [ ] Role-based agents: each agent has role, goal, backstory
- [ ] Tasks assigned to agents
- [ ] Sequential or hierarchical process

### 9.5.5 DSPy
- [ ] Programmatic prompting — replace manual prompts with learnable modules
- [ ] Signatures: `question -> answer` declarative specs
- [ ] Modules: `dspy.Predict`, `dspy.ChainOfThought`, `dspy.ReAct`
- [ ] Optimizers: `BootstrapFewShot`, `MIPRO` — auto-optimize prompts

---

## 9.6 Coding Agents 🟡

### 9.6.1 SWE-bench
- [ ] Benchmark: 2294 GitHub issues from real repos
- [ ] Agent must submit a patch that fixes the issue
- [ ] SWE-bench Verified — human-verified subset

### 9.6.2 Coding Agent Architectures
- [ ] File system access + code execution + web search
- [ ] Iterative edit-execute-observe loop
- [ ] Test-driven development approach: write tests, fix code until tests pass
- [ ] Code review and static analysis tools

### 9.6.3 Key Coding Agent Systems
- [ ] **Claude Code** (Anthropic) — CLI agent for software engineering
- [ ] **GitHub Copilot Workspace** — end-to-end from issue to PR
- [ ] **Devin** (Cognition) — autonomous software engineer
- [ ] **SWE-agent** (Princeton) — open-source, strong baseline

---

---

# 10. MLOps & Production AI

## 10.1 Experiment Tracking 🔴

### 10.1.1 Weights & Biases (W&B)
- [ ] `wandb.init(project, config)` — start a run
- [ ] `wandb.log({"loss": loss, "accuracy": acc})` — log metrics
- [ ] `wandb.log({"chart": wandb.Image(fig)})` — log images/charts
- [ ] Artifacts: save datasets, models, results
- [ ] Sweeps: hyperparameter search (grid, random, Bayesian)
- [ ] W&B Tables: compare model outputs visually

### 10.1.2 MLflow
- [ ] `mlflow.start_run()`
- [ ] `mlflow.log_param()`, `mlflow.log_metric()`, `mlflow.log_artifact()`
- [ ] Model registry — version models, stage transitions
- [ ] Open-source, self-hostable

---

## 10.2 Data Versioning 🟡

### 10.2.1 DVC (Data Version Control)
- [ ] Git for data: `dvc add data.csv` → stores in remote, commits pointer in git
- [ ] `dvc pull`, `dvc push` — sync data
- [ ] DVC pipelines: `dvc run` — reproducible ML pipelines
- [ ] Integrate with S3, GCS, Azure Blob

---

## 10.3 Model Serving 🔴

### 10.3.1 vLLM 🔴
- [ ] PagedAttention — manages KV cache like OS manages memory pages
- [ ] Continuous batching — handle requests without waiting for batch to fill
- [ ] `AsyncLLMEngine` for async serving
- [ ] OpenAI-compatible API: drop-in replacement
- [ ] Tensor parallelism: `tensor_parallel_size=N` for multi-GPU

### 10.3.2 FastAPI for AI Services
- [ ] `@app.post("/generate")` — streaming endpoint
- [ ] `StreamingResponse` — stream tokens to client
- [ ] Pydantic models for request/response validation
- [ ] Background tasks, async handlers
- [ ] Integration with your Java microservices via HTTP

### 10.3.3 Ollama
- [ ] Pull and run models locally: `ollama pull llama3.2`
- [ ] REST API: `POST /api/generate`
- [ ] `Modelfile` for custom models
- [ ] Use case: local development, privacy-sensitive applications

### 10.3.4 Monitoring
- [ ] Latency: time to first token (TTFT), time per output token (TPOT)
- [ ] Throughput: tokens/second, requests/second
- [ ] Error rates
- [ ] GPU utilization, memory usage
- [ ] Hallucination monitoring — LLM-as-judge evaluation

---

## 10.4 LLM Evaluation 🔴

### 10.4.1 Automatic Evaluation
- [ ] `lm-evaluation-harness` (EleutherAI) — standardized benchmarks
- [ ] MMLU (57 subjects, multiple choice)
- [ ] HellaSwag (commonsense reasoning)
- [ ] HumanEval (code generation, pass@k)
- [ ] GSM8K (grade school math)
- [ ] TruthfulQA (factual accuracy)

### 10.4.2 LLM-as-Judge
- [ ] Use a strong LLM (GPT-4, Claude 3.5) to evaluate outputs
- [ ] MT-Bench — multi-turn conversation quality
- [ ] AlpacaEval — compares to GPT-4 output
- [ ] G-Eval — structured LLM evaluation rubric

### 10.4.3 Human Evaluation
- [ ] Chatbot Arena (LMSYS) — ELO-based human preference
- [ ] A/B testing user preferences
- [ ] Red-teaming — adversarial evaluation

---

---

# 11. AI Safety & Alignment

## 11.1 The Alignment Problem 🔴

### 11.1.1 Why Alignment Matters
- [ ] Outer alignment: reward function ≠ intended goal
- [ ] Inner alignment: what model optimizes ≠ reward function
- [ ] Goodhart's Law: "When a measure becomes a target, it ceases to be a good measure"
- [ ] Reward hacking — model finds unexpected ways to maximize reward
- [ ] Mesa-optimization — trained model is itself an optimizer with its own goals

### 11.1.2 Corrigibility
- [ ] AI that allows humans to correct and control it
- [ ] Shutdown problem: rational agent resists being turned off
- [ ] Corrigible vs autonomous AI spectrum
- [ ] Building off-switches that models don't work around

### 11.1.3 Robustness
- [ ] Distributional shift — model fails on data different from training
- [ ] Adversarial examples — small perturbations cause big failures
- [ ] Safe behavior under uncertainty

---

## 11.2 Interpretability / Mechanistic Interpretability 🟢

### 11.2.1 What is Interpretability
- [ ] Understanding *how* neural networks compute what they compute
- [ ] Reverse engineering the "algorithms" inside neural networks

### 11.2.2 Circuits Research (Anthropic)
- [ ] Circuits — subgraphs of network implementing recognizable algorithms
- [ ] Features — directions in activation space that represent concepts
- [ ] Superposition hypothesis — network encodes more features than dimensions
- [ ] Polysemantic neurons — one neuron responds to multiple unrelated concepts

### 11.2.3 Sparse Autoencoders (SAEs) 🟢
- [ ] Train sparse autoencoder on model activations
- [ ] Recover monosemantic features from superposition
- [ ] Anthropic's "Scaling Monosemanticity" paper (2024)

### 11.2.4 Tools
- [ ] **TransformerLens** — mechanistic interpretability library
  - [ ] Hook points, activation patching, logit lens

---

## 11.3 Red-Teaming and Safety Testing 🔴

### 11.3.1 Types of Attacks
- [ ] Jailbreaking — bypassing safety guardrails
- [ ] Prompt injection — malicious input that hijacks agent
- [ ] Data poisoning — corrupting training data
- [ ] Model extraction — stealing model via API queries

### 11.3.2 Defense Techniques
- [ ] Input sanitization and filtering
- [ ] Constitutional AI / self-critique
- [ ] Reinforcement learning from human feedback
- [ ] Output classifiers (harm detection)
- [ ] Sandboxing agent actions

---

---

# 12. Frontier & Advanced Topics

## 12.1 Mixture of Experts (MoE) 🔴

### 12.1.1 Architecture
- [ ] Dense model: all parameters used for every token
- [ ] MoE: each token only activates a subset of "expert" FFN layers
- [ ] Router: small network that selects top-k experts per token
- [ ] Expert: standard FFN layer (one of N experts)
- [ ] Total params >> active params per token

### 12.1.2 Key Concepts
- [ ] Top-1 vs Top-2 routing (Mixtral uses top-2)
- [ ] Load balancing loss — ensures all experts used equally
- [ ] Expert capacity — max tokens an expert can process per batch
- [ ] Token dropping — if expert full, token is skipped
- [ ] Communication overhead in distributed MoE

### 12.1.3 Key MoE Models
- [ ] **Switch Transformer** (Google, 2021) — first large MoE transformer
- [ ] **Mixtral 8x7B** (Mistral, 2023) — open-source, 8 experts, top-2 routing
- [ ] **GPT-4** — widely believed to be MoE
- [ ] **DeepSeek-V3** (2024) — auxiliary-loss-free load balancing

---

## 12.2 Reasoning Models 🔴

### 12.2.1 Chain-of-Thought Scaling
- [ ] More thinking tokens = better accuracy
- [ ] "Scaling LLM Test-Time Compute" (DeepMind, 2024)
- [ ] Process Reward Models (PRMs) — reward each reasoning step
- [ ] Outcome Reward Models (ORMs) — reward only final answer

### 12.2.2 Key Reasoning Models
- [ ] **OpenAI o1** — extended thinking before answering
- [ ] **OpenAI o3** — stronger reasoning, stronger on math/code
- [ ] **DeepSeek-R1** 🔴 (2025) — open-source reasoning model
  - [ ] Trained with GRPO (Group Relative Policy Optimization)
  - [ ] Long chain-of-thought reasoning
  - [ ] Matched o1 on math/code benchmarks
- [ ] **Claude 3.7 Sonnet** — extended thinking mode
- [ ] **Qwen QwQ** — open-source reasoning

### 12.2.3 Training Reasoning Models
- [ ] Start from strong base model (SFT on CoT data)
- [ ] RL with process rewards or outcome rewards
- [ ] MCTS for exploration during RL training
- [ ] "Thinking budget" — test-time compute control

---

## 12.3 State Space Models (SSMs) 🟢

### 12.3.1 S4 and S6
- [ ] S4 — Structured State Spaces for Sequences
  - [ ] HiPPO initialization for capturing long-range dependencies
  - [ ] O(n log n) computation vs O(n²) for attention
- [ ] S6 / Mamba — **Selective** state space model
  - [ ] Key innovation: state transition matrices depend on input (selective)
  - [ ] Linear time O(n) with hardware-efficient scan
  - [ ] Competitive with transformers on language benchmarks

### 12.3.2 Hybrid Models
- [ ] Jamba (AI21) — interleaved Mamba + Transformer blocks
- [ ] Zamba — Mamba-based LLM
- [ ] Are SSMs the future? Current verdict: unclear, transformers still dominant for largest scale

---

## 12.4 Long Context Models 🔴

### 12.4.1 RoPE Scaling
- [ ] Default RoPE trained at specific max length (e.g., 4K)
- [ ] **Position Interpolation** — compress position indices to fit in trained range
- [ ] **YaRN** — Yet another RoPE extensioN — better interpolation
- [ ] **LongRoPE** — progressive extension, handles 2M tokens
- [ ] **Ring Attention** — distribute long sequences across GPUs (O(1) memory per GPU)

### 12.4.2 Long Context Challenges
- [ ] "Lost in the middle" — models ignore information in middle of context
- [ ] Memory during training — KV cache grows linearly with length
- [ ] Evaluation: RULER, NIAH (needle-in-a-haystack) benchmarks

---

## 12.5 Inference Optimization 🔴

### 12.5.1 Speculative Decoding
- [ ] Problem: autoregressive generation is sequential (slow)
- [ ] Draft model (small, fast) generates k candidate tokens
- [ ] Target model (large) verifies all k tokens in one forward pass
- [ ] Accept verified tokens, reject rest, resample
- [ ] 2–3× speedup with no quality degradation
- [ ] Models: Eagle, Medusa (multi-head draft), DRAFT

### 12.5.2 Batching Strategies
- [ ] Static batching — wait for full batch, process together (wastes time)
- [ ] **Continuous batching** 🔴 — add new requests while others are mid-generation
  - [ ] Critical for production serving throughput
- [ ] Chunked prefill — split long prefill into chunks to reduce memory spikes

### 12.5.3 Hardware and Kernels
- [ ] GPU memory hierarchy: HBM (slow, large) → L2 cache → SRAM (fast, small)
- [ ] Roofline model: memory bandwidth bound vs compute bound
- [ ] Kernel fusion — fuse multiple ops into one GPU kernel
- [ ] Triton — Python-like language for writing GPU kernels
- [ ] FlashAttention is an example of kernel fusion for attention

---

---

# 13. Indic / Indian Language AI ⭐

## 13.1 Linguistic Landscape of India

### 13.1.1 Languages and Scripts
- [ ] 22 scheduled languages in India (8th Schedule of Constitution)
- [ ] 4 script families:
  - [ ] Devanagari: Hindi, Marathi, Sanskrit, Nepali
  - [ ] Dravidian scripts: Tamil, Telugu, Kannada, Malayalam (each unique)
  - [ ] Bengali-Assamese script: Bengali, Assamese, Maithili
  - [ ] Perso-Arabic: Urdu
  - [ ] Others: Gujarati, Punjabi (Gurmukhi), Odia, etc.
- [ ] Morphological characteristics:
  - [ ] Hindi: fusional, gender (masculine/feminine)
  - [ ] Tamil: agglutinative (words built by suffixes)
  - [ ] Telugu: agglutinative
  - [ ] Urdu: right-to-left script

### 13.1.2 NLP Challenges Specific to Indian Languages
- [ ] Over-tokenization with English-trained BPE: Hindi word → 5–20 tokens
- [ ] Script normalization: multiple Unicode representations for same character
- [ ] Code-switching: Hinglish ("mujhe bahut hungry lag raha hai")
- [ ] Transliteration: same text in Latin script ("aap kaise hain")
- [ ] Diglossia: formal written Hindi vs spoken colloquial Hindi
- [ ] Low resource: Santali, Bodo, Dogri have very little digital text

---

## 13.2 Datasets for Indian Language AI ⭐

### 13.2.1 Text Corpora
- [ ] **IndicCorp v2** (AI4Bharat) — 20.9B tokens, 23 Indian languages
- [ ] **Sangraha** — curated, quality-filtered Indic web data for LLM training
- [ ] **CulturaX Indic** — multilingual web data
- [ ] **ROOTS/OSCAR** — multilingual CommonCrawl with Indic languages

### 13.2.2 Parallel Corpora (Translation)
- [ ] **Samanantar** (AI4Bharat) — 49.6M sentence pairs, 11 Indic languages
- [ ] **OPUS** — multilingual parallel corpus
- [ ] **Flores-200** (Meta) — 200 languages, 1000 sentences each, standard benchmark
- [ ] **IN22** (AI4Bharat) — 22 Indic languages translation benchmark

### 13.2.3 Instruction and Alignment Datasets
- [ ] **Anudesh** (AI4Bharat) — Hindi instruction dataset
- [ ] **IndicAlign** — multilingual alignment data
- [ ] Building synthetic Indic instruction data with GPT-4 + translation

### 13.2.4 Speech Datasets
- [ ] **Shrutilipi** — 6,400 hours labeled speech, 12 Indic languages
- [ ] **IndicSUPERB** — speech benchmark
- [ ] **MUCS** — multilingual Indian language speech
- [ ] **Kathbath** — 1,684 hours across 12 languages

### 13.2.5 Benchmark Datasets
- [ ] **IndicGLUE** — NLU benchmark: NLI, QA, paraphrase, sentiment
- [ ] **IndicXTREME** — cross-lingual transfer benchmark
- [ ] **IN22** — translation benchmark
- [ ] **IndicSentiment** — sentiment across 13 languages
- [ ] **IndicHeadline** — headline generation
- [ ] **IndicQA** — extractive QA

---

## 13.3 Existing Indian AI Models ⭐

### 13.3.1 Language Models
- [ ] **IndicBERT v2** (AI4Bharat) — BERT for 24 Indic languages
  - [ ] Trained on IndicCorp v2, 278M parameters
  - [ ] Best for: classification, NER, sentence embeddings in Indic
- [ ] **MuRIL** (Google) — BERT pretrained on 17 Indian languages
- [ ] **Sarvam-1** (Sarvam AI) — decoder LLM with Hindi focus
- [ ] **Sarvam-2B** — 2B parameter open model
- [ ] **OpenHathi** (Sarvam AI) — Hindi instruction model based on LLaMA
- [ ] **Navarasa** (Tensoic) — multilingual SFT on 9 Indic languages
- [ ] **Krutrim** (Ola) — large multimodal model, commercial

### 13.3.2 Translation Models
- [ ] **IndicTrans2** (AI4Bharat) — SOTA translation for 22 Indic languages
- [ ] **NLLB-200** (Meta) — covers all Indian languages (varying quality)

### 13.3.3 Speech Models
- [ ] **Vakyansh** (AI4Bharat) — ASR for 9 Indian languages
- [ ] **Whisper** (OpenAI) — multilingual, decent Hindi but poor for other Indian languages
- [ ] **IndicWhisper** (AI4Bharat) — Whisper fine-tuned for Indian languages
- [ ] **AI4Bharat TTS** — 13 language TTS system

---

## 13.4 Building Indic AI — Technical Guide ⭐

### 13.4.1 Indic Tokenizer
- [ ] Train SentencePiece BPE on Sangraha + English + code corpus
- [ ] Joint vocabulary: Indic scripts + Latin (English, code)
- [ ] Vocabulary size: 64K–128K (larger than typical 32K for more languages)
- [ ] Ensure script coverage: all Unicode blocks for supported scripts
- [ ] Evaluate: average tokens per word in each language

### 13.4.2 Pretraining Data Pipeline
- [ ] Collect from Sangraha, IndicCorp, mC4, OSCAR
- [ ] Language identification per document
- [ ] Quality filtering (perplexity, classifier)
- [ ] Deduplication (MinHash at document level)
- [ ] Mix with English (typically 20–40% English for zero-shot English capability)
- [ ] Format for training: tokenize, pack into `max_seq_len` chunks

### 13.4.3 Model Architecture Choice
- [ ] LLaMA-style decoder-only transformer (current best practice)
- [ ] Parameter sizes to target:
  - [ ] 1B — proof of concept, cheap to train
  - [ ] 7B — practical capability, Chinchilla: ~140B tokens needed
  - [ ] 70B — strong capability (requires significant compute budget)
- [ ] Training with SwiGLU, RMSNorm, RoPE, GQA

### 13.4.4 Instruction Tuning for Indic
- [ ] Translate existing English instruction datasets (Alpaca, OpenHermes) to Indic languages
- [ ] Create native Indic instruction data (don't just translate)
- [ ] Include code-switching examples (Hinglish, Tanglish)
- [ ] Cultural context: Indian names, places, customs, festivals

### 13.4.5 Evaluation
- [ ] IndicGLUE — all 12 tasks
- [ ] Flores-200 — translation quality (chrF++, BLEU)
- [ ] IndicSentiment — sentiment accuracy
- [ ] Human evaluation: native speakers of each language

### 13.4.6 Key Organizations to Contribute To ⭐
- [ ] **AI4Bharat** (ai4bharat.org) — GitHub: github.com/AI4Bharat
- [ ] **Sarvam AI** (sarvam.ai) — commercial, research-driven
- [ ] **CDAC Bhashini** (bhashini.gov.in) — government translation platform
- [ ] **Microsoft Research India** — NLP and speech research
- [ ] **Google Research India** — ML and language research

---

---

# 14. Key Papers Checklist

> Read these papers in order. Mark each when you've read AND understood AND can explain it.

## Foundational Architecture
- [ ] **Attention Is All You Need** — Vaswani et al. (2017) — The transformer
- [ ] **BERT** — Devlin et al. (2018) — Encoder-only pretraining
- [ ] **GPT-2** — Radford et al. (2019) — Language models as multitask learners
- [ ] **GPT-3** — Brown et al. (2020) — Few-shot learners at scale

## Scaling
- [ ] **Scaling Laws** — Kaplan et al. (2020) — Power laws for language models
- [ ] **Chinchilla** — Hoffmann et al. (2022) — Compute-optimal training

## Efficient Transformers
- [ ] **FlashAttention** — Dao et al. (2022) — IO-aware efficient attention
- [ ] **FlashAttention-2** — Dao (2023) — Further optimizations
- [ ] **RoPE** — Su et al. (2021) — Rotary position embeddings

## Open LLMs
- [ ] **LLaMA** — Touvron et al. (2023) — Open efficient LLMs
- [ ] **LLaMA 2** — Touvron et al. (2023) — With RLHF
- [ ] **Mistral 7B** — Jiang et al. (2023) — Sliding window + GQA

## Alignment
- [ ] **InstructGPT** — Ouyang et al. (2022) — RLHF for instruction following
- [ ] **Constitutional AI** — Bai et al. (2022) — AI self-critique
- [ ] **DPO** — Rafailov et al. (2023) — Direct preference optimization

## Fine-Tuning
- [ ] **LoRA** — Hu et al. (2021) — Low-rank adaptation
- [ ] **QLoRA** — Dettmers et al. (2023) — 4-bit fine-tuning

## Reasoning
- [ ] **Chain-of-Thought** — Wei et al. (2022) — Step-by-step reasoning
- [ ] **Self-Consistency** — Wang et al. (2022) — Sample and vote
- [ ] **DeepSeek-R1** — DeepSeek (2025) — Open-source reasoning model

## Multimodal
- [ ] **CLIP** — Radford et al. (2021) — Image-text contrastive learning
- [ ] **LLaVA** — Liu et al. (2023) — Visual instruction tuning

## Diffusion
- [ ] **DDPM** — Ho et al. (2020) — Denoising diffusion
- [ ] **Latent Diffusion** — Rombach et al. (2022) — Stable Diffusion basis

## Mixture of Experts
- [ ] **Switch Transformer** — Fedus et al. (2021)
- [ ] **Mixtral** — Jiang et al. (2023)

## Indic AI ⭐
- [ ] **Samanantar** — Ramesh et al. (2021) — AI4Bharat parallel corpus
- [ ] **IndicBERT v2** — Doddapaneni et al. (2022)
- [ ] **IndicTrans2** — Gala et al. (2023)

---

*This document covers every topic you need to study to reach the top 1% of AI engineers globally. Work through it systematically. Each checkbox is a unit of learning.*

*Last updated: May 2026*
