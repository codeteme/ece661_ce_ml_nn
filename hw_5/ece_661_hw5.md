# 1. True or False (20 points)

1. False. Stacking layers widens the receptive field. Layer 2 reads outputs that already mixed in their own window, so after L layers a position can see about L × w tokens away, i.e. like stacked convolutions in a CNN.

2. False. H2O does not use just the current query's attention. It ranks tokens by accumulated attention, i.e. column sum over all past queries, always keeps the most recent tokens, and evicts the older token with the lowest total.

3. False. AWQ picks the ~1% salient channels by the size of their activations,  i.e. a weight matters because of the input it gets multiplied by. It also does not keep them in FP16. It multiplies salient weights by s and divides their inputs by s, so the product stays the same, all weights are still quantized, and the error is small next to the bigger weight.

4. True. With 64 experts the layer holds 64 copies of the FFN, so the parameter count goes up about 64x. But each token is only sent to one expert (top-1), so the compute per token stays about the same, plus a small router cost.

5. False. Flamingo uses feature-level fusion. It extracts visual features with a CLIP-based encoder and feeds them into the frozen LLM through cross-attention layers inserted between the LLM's layers. Token-level fusion would mean turning visual features into tokens and concatenating them with text tokens at the input is, e.g. PaLM-E.

6. True. Reflexion does not fine-tune the LLM. The actor generates a trajectory, the evaluator scores it, and the self-reflection model turns the reward and trajectory into verbal feedback, which is stored in long-term memory that the actor reads on later trials.

7. True. With T < 1 the power 1/T > 1 shrinks small probabilities more than large ones, so after renormalizing, the largest class gets a bigger share and the entropy goes down. Training the model toward these sharper guessed labels pushes it to make confident, low-entropy predictions on unlabeled data, i.e. entropy minimization.

8. True. For view i, the denominator of ℓ(i, j) sums over all 2N − 1 other views. One of them is the positive j, so the other 2N − 2 = 2(N − 1) views are negatives. After pretraining, g(·) is thrown away and the encoder f(·) is kept, because the representation h is used for downstream tasks.

9. False. A standard autoencoder only learns to reconstruct its inputs, so nothing makes its codes fill N(0, I). The codes can sit anywhere with gaps between them, so a random z ~ N(0, I) usually lands where the decoder never trained and decodes to garbage. A VAE adds a KL term that pulls each code distribution toward N(0, I), which is what makes sampling from the prior work.

10. False. Because Gaussian noise adds up in variance, the whole chain collapses into one closed form q(x_t | x_0) = N(√ᾱ_t x_0, (1 − ᾱ_t) I), i.e. x_t = √ᾱ_t x_0 + √(1 − ᾱ_t) ε. Training samples a random t and builds x_t in one step, with no chain.



# 2 Short Answers (40 points)

## 2.1 Routing in a Switch Transformer layer (10 points)

**(a)** Each token goes to the expert with the highest router probability (top-1):

| Token | p1 | p2 | p3 | Expert |
| --- | --- | --- | --- | --- |
| x1 | 0.70 | 0.20 | 0.10 | E1 |
| x2 | 0.60 | 0.30 | 0.10 | E1 |
| x3 | 0.55 | 0.25 | 0.20 | E1 |
| x4 | 0.50 | 0.40 | 0.10 | E1 |
| x5 | 0.20 | 0.70 | 0.10 | E2 |
| x6 | 0.10 | 0.30 | 0.60 | E3 |

So E1 gets 4 tokens, E2 gets 1 and E3 gets 1. Tokens are placed in order, so the later tokens overflow when E1 is full.

Capacity factor 1.0: capacity = 6/3 × 1.0 = 2.
- E1 keeps x1, x2; x3 and x4 overflow.
- E2 keeps x5, with 1 empty slot. E3 keeps x6, with 1 empty slot.
- Overflow: x3, x4. Empty slots: 2 (out of 6 allocated).

Capacity factor 1.5: capacity = 6/3 × 1.5 = 3.
- E1 keeps x1, x2, x3; x4 overflows.
- E2 keeps x5, with 2 empty slots. E3 keeps x6, with 2 empty slots.
- Overflow: x4. Empty slots: 4 (out of 9 allocated).

The larger capacity factor drops one fewer token but wastes twice as many slots, i.e. the trade-off between overflow and wasted compute and memory.

**(b)** With capacity factor 1.0, the Switch FFN output is y = p_e(x) E_e(x) for kept tokens and 0 for dropped tokens.

- x5 is kept by E2: y5 = p2(x5) E2(x5) = 0.7 · E2(x5).
- x4 overflows E1: y4 = 0, i.e. its computation is skipped.

After the residual Add & Normalize, x4 becomes Norm(x4 + 0) = Norm(x4). So the next layer receives x4's own input representation, carried unchanged by the residual connection, without any expert processing.

**(c)** f_i is the fraction of tokens whose argmax is expert i (counted before dropping), and P_i is the average router probability for expert i:

- f = (4/6, 1/6, 1/6) = (0.667, 0.167, 0.167)
- P1 = (0.70 + 0.60 + 0.55 + 0.50 + 0.20 + 0.10)/6 = 2.65/6 = 0.4417
- P2 = (0.20 + 0.30 + 0.25 + 0.40 + 0.70 + 0.30)/6 = 2.15/6 = 0.3583
- P3 = (0.10 + 0.10 + 0.20 + 0.10 + 0.10 + 0.60)/6 = 1.20/6 = 0.2000

Σ f_i P_i = 0.667 × 0.4417 + 0.167 × 0.3583 + 0.167 × 0.2000 = 0.2944 + 0.0597 + 0.0333 = 0.3875

N Σ f_i P_i = 3 × 0.3875 = 1.1625, so the loss = 0.01 × 1.1625 = 0.011625.

Under perfectly uniform routing f_i = P_i = 1/3, so N Σ f_i P_i = 3 × 3 × (1/9) = 1 and the loss = 0.01. Our routing is 16.25% above that, because E1 gets 2/3 of the tokens and the largest average probability, so the loss penalizes the crowding on E1. (This matches the Lab 5 check, 1.1625.)

**(d)** Treat f_i as a constant. The loss depends on token x only through P_i, and P_i = (1/T) Σ_x p_i(x), so

∂loss/∂p_i(x) = αN f_i / T.

The softmax derivative is ∂p_i/∂z_k = p_i (δ_ik − p_k), where δ_ik = 1 if i = k and 0 otherwise. By the chain rule:

∂loss/∂z_k(x) = Σ_i (αN f_i / T) p_i(x) (δ_ik − p_k(x))
= (αN / T) [ f_k p_k(x) − p_k(x) Σ_i f_i p_i(x) ]
= (αN / T) p_k(x) ( f_k − Σ_i f_i p_i(x) ).

For x1, p(x1) = (0.7, 0.2, 0.1) and αN/T = 0.01 × 3/6 = 0.005.

Σ_i f_i p_i(x1) = (2/3)(0.7) + (1/6)(0.2) + (1/6)(0.1) = 0.4667 + 0.0333 + 0.0167 = 0.5167

- ∂loss/∂z1 = 0.005 × 0.7 × (0.6667 − 0.5167) = 0.005 × 0.7 × 0.15 = +5.25 × 10^-4
- ∂loss/∂z2 = 0.005 × 0.2 × (0.1667 − 0.5167) = 0.005 × 0.2 × (−0.35) = −3.5 × 10^-4
- ∂loss/∂z3 = 0.005 × 0.1 × (0.1667 − 0.5167) = 0.005 × 0.1 × (−0.35) = −1.75 × 10^-4

The three sum to 0, as expected for softmax logits. Gradient descent moves each logit against its gradient, so it decreases z1 (x1's logit for E1) and increases z2 and z3. In words, E1 is overloaded (f1 = 2/3 is above x1's weighted average 0.5167), so the loss pushes x1 away from E1 and toward the underused experts E2 and E3.


## 2.2 Memory for data-parallel training (10 points)

Ψ = 20 × 10^9, K = 12, so each parameter needs 2 (fp16 weight) + 2 (fp16 gradient) + 12 (optimizer state) = 16 bytes. In GB, 2Ψ = 40, 4Ψ = 80, KΨ = 240 and 16Ψ = 320. Budget: 70 GB of model states per GPU.

**(a)** Per-GPU model-state memory with N_d = 32:

| Method | Formula | Memory (GB) | Fits 70 GB? |
| --- | --- | --- | --- |
| Baseline DP | (2 + 2 + K)Ψ | 320 | No |
| P_os | (2 + 2)Ψ + KΨ/N_d = 80 + 240/32 | 87.5 | No |
| P_os+g | 2Ψ + (2 + K)Ψ/N_d = 40 + 280/32 | 48.75 | Yes |
| P_os+g+p | (2 + 2 + K)Ψ/N_d = 320/32 | 10 | Yes |

Only P_os+g and P_os+g+p fit.

**(b)** Smallest N_d for each stage:

- P_os: 80 + 240/N_d ≤ 70 has no solution. The unsharded fp16 weights and gradients alone take 4Ψ = 80 GB on every GPU, which is already over 70 GB, so no N_d works.
- P_os+g: 40 + 280/N_d ≤ 70 → N_d ≥ 9.33, so N_d = 10 (40 + 28 = 68 GB). N_d = 9 gives 71.1 GB, which does not fit.
- P_os+g+p: 320/N_d ≤ 70 → N_d ≥ 4.57, so N_d = 5 (64 GB). N_d = 4 gives 80 GB, which does not fit.

(If N_d must be a power of 2, these become 16 and 8.)

P_os+g+p pays with extra communication. Each GPU only holds a shard of the weights, so before every layer's forward and backward pass the full weights must be gathered from the other GPUs, i.e. about 1.5x the communication of plain data parallelism (3Ψ vs 2Ψ per step). This makes training more sensitive to network bandwidth and latency.

**(c)** ZeRO-Offload on one GPU:

- GPU memory: fp16 weights only, 2Ψ = 40 GB (fits in 70 GB).
- CPU memory: fp32 weights, momentum and variance KΨ = 240 GB, plus the streamed fp16 gradients 2Ψ = 40 GB, i.e. 280 GB.
- Traffic per step: 2Ψ = 40 GB of gradients GPU → CPU, plus 2Ψ = 40 GB of new weights CPU → GPU, i.e. 4Ψ = 80 GB.
- PCIe Gen4 at 64 GB/s with no overlap: 80 / 64 = 1.25 s per step.
- NVLink at 600 GB/s: 80 / 600 ≈ 0.133 s per step.

**(d)** The forward and backward passes do work proportional to parameters × tokens in the batch, so they need the GPU's compute. The parameter update only does a few operations per parameter once per step, i.e. light compute, but it touches the biggest memory, the 12-byte optimizer state. Moving the update to the CPU puts the memory-heavy, compute-light work where memory is cheap, and the traffic stays fixed at 4Ψ per step no matter how big the batch is. Moving forward and backward instead would mean sending activations back and forth at every layer, and the CPU would be far too slow for that compute.

One technique that hides the remaining communication is to overlap the gradient transfer with backward, i.e. stream each layer's gradients to the CPU as soon as they are produced while backward continues on earlier layers. ZeRO-Offload also uses a one-step delayed parameter update, so the CPU update for step t runs while the GPU computes step t + 1.


## 2.3 The GAN objective and the optimal discriminator (10 points)

**(a)** For a fixed G, write V as one integral over x:

V(D, G) = ∫ [ p_data(x) ln D(x) + p_g(x) ln(1 − D(x)) ] dx

D can choose its value separately at every x, so V is maximized by maximizing the integrand at each x. With a = p_data(x), b = p_g(x) and y = D(x), maximize h(y) = a ln y + b ln(1 − y) on (0, 1):

h'(y) = a/y − b/(1 − y) = 0 → a(1 − y) = b y → y = a / (a + b)

h''(y) = −a/y² − b/(1 − y)² < 0, so this is a maximum. Therefore

D*(x) = p_data(x) / (p_data(x) + p_g(x)).

**(b)**

| | u1 | u2 | u3 | u4 |
| --- | --- | --- | --- | --- |
| p_data | 0.40 | 0.40 | 0.20 | 0 |
| p_g | 0.25 | 0.25 | 0.25 | 0.25 |
| D*(u_k) | 0.40/0.65 = 0.615 | 0.615 | 0.20/0.45 = 0.444 | 0/0.25 = 0 |

V(D*, G) = Σ p_data ln D* + Σ p_g ln(1 − D*)

Real-data part: 0.4 ln 0.615 + 0.4 ln 0.615 + 0.2 ln 0.444 + 0 = −0.1942 − 0.1942 − 0.1622 = −0.5506 (the u4 term is 0 because p_data(u4) = 0).

Generated part: 0.25 [ln 0.385 + ln 0.385 + ln 0.556 + ln 1] = 0.25 (−0.9555 − 0.9555 − 0.5878 + 0) = −0.6247.

V(D*, G) ≈ −0.5506 − 0.6247 = −1.1753.

Compared with −ln 4 ≈ −1.3863, V is higher by 0.2110. With the optimal discriminator, V(D*, G) = −ln 4 + 2·JSD(p_data ‖ p_g), so the gap is 2·JSD and JSD ≈ 0.1055. A positive gap means p_g ≠ p_data, i.e. the discriminator can still tell real from fake and the generator is not optimal yet.

At u4, real data never appears but the generator puts 25% of its samples there, so D*(u4) = 0, i.e. the discriminator is certain that anything at u4 is fake. Those samples are always caught, and training pushes the generator to move that probability mass toward u1 to u3, where the real data is.

**(c)** When p_g = p_data, D*(x) = p_data / (2 p_data) = 1/2 everywhere, i.e. the discriminator can only guess. Then V(D*, G) = ln(1/2) + ln(1/2) = −ln 4 ≈ −1.386, the global minimum of the generator's objective.

With D = σ(a) and dσ/da = σ(1 − σ):

- ∂/∂a ln(1 − σ(a)) = −σ(1 − σ)/(1 − σ) = −σ(a) = −0.01
- ∂/∂a ln σ(a) = σ(1 − σ)/σ = 1 − σ(a) = 0.99

Early in training D(G(z)) = 0.01, i.e. the discriminator easily spots the fakes. The original objective ln(1 − D) saturates there: its gradient is only 0.01, so the generator gets almost no signal exactly when it is worst. The alternative, maximizing ln D(G(z)), has gradient 0.99, about 99 times larger, so it gives the generator a useful learning signal. Both objectives push D(G(z)) in the same direction, so they have the same goal.

**(d)** Using out = (in − 1) · stride − 2 · padding + kernel with kernel 4, stride 2, padding 1:

- After the linear layer: 256 × 7 × 7
- First transposed conv: (7 − 1) · 2 − 2 · 1 + 4 = 14, i.e. 14 × 14
- Second transposed conv: (14 − 1) · 2 − 2 · 1 + 4 = 28, i.e. 1 × 28 × 28, the MNIST image size

Slide examples (no padding):

- 4 × 4 input, 3 × 3 kernel, stride 1: (4 − 1) · 1 − 0 + 3 = 6, i.e. 6 × 6 output
- 2 × 2 input, 3 × 3 kernel, stride 2: (2 − 1) · 2 − 0 + 3 = 5, i.e. 5 × 5 output


## 2.4 A retrieval-augmented course assistant (10 points)

**(a)** The staff should use RAG.

Reason 1: The logistics change every week. With RAG the staff just update the documents, while SFT would need retraining every time the information changes.

Reason 2: SFT needs a large labeled dataset of questions and answers, which the staff do not have. RAG works directly from the existing slides and course pages, and the answers can point back to the source slide, which helps reduce hallucinations.

Cost: RAG is slower at inference because it has to fetch documents for every question, and the answers are only as good as the retriever. Here that is harder than usual because many slides are mostly figures, so text-only retrieval can miss them.

**(b)**

Indexing (done once, offline): split the 60 slide decks and the logistics pages into chunks, e.g. one chunk per slide. Encode each chunk into a vector with the document encoder d(z), using the slide text plus a caption or CLIP image embedding for figure-heavy slides, and store the vectors in a vector database such as FAISS. Re-index the logistics pages whenever they change.

Retrieval: encode the student's question with the query encoder q(x) and retrieve the top-k chunks by inner product d(z)^T q(x).

Generation: combine the question and the retrieved chunks into one prompt, and the LLM generates the answer from them.

RAG computation. Scores d(z)^T q(x) with q(x) = (1, 0, 1):
- z1: (1, 1, 1) · (1, 0, 1) = 2
- z2: (0, 1, 1) · (1, 0, 1) = 1
- z3: (0, 1, 0) · (1, 0, 1) = 0

With k = 2 the top-2 documents are z1 and z2. Softmax over the top-2:
- p(z1 | x) = e^2 / (e^2 + e^1) = 1 / (1 + e^-1) ≈ 0.731
- p(z2 | x) = e^1 / (e^2 + e^1) ≈ 0.269

Answer probability given each document:
- z1: 0.8 × 0.75 = 0.60
- z2: 0.4 × 0.25 = 0.10

p(y | x) = 0.731 × 0.60 + 0.269 × 0.10 ≈ 0.4387 + 0.0269 ≈ 0.466

Lewis et al. fine-tuned only the query encoder because changing the document encoder would change every document vector, i.e. the whole corpus would have to be re-encoded and re-indexed, which is very costly. Updating only q(x) gives most of the benefit while the index stays fixed.

**(c)** ReAct trace (the grading policy is invented):

```
Question: My average on HW1-HW4 and HW6 is 90, my midterm is 80, and my project is 88.
What will my final grade be if I score 85 on HW5?

Thought: I need the grading policy to know how HW, midterm and project are weighted.
Action: Search[ECE 661 grading policy]
Observation: Homework 40% (all 6 HWs averaged equally), midterm 25%, project 35%.
Thought: First find the HW average. Five HWs average 90, so they sum to 450. Add HW5 = 85 and divide by 6.
Action: Calculator[(5*90 + 85) / 6]
Observation: 89.1667
Thought: Now apply the weights.
Action: Calculator[0.40*89.1667 + 0.25*80 + 0.35*88]
Observation: 86.4667
Thought: I have the answer.
Action: Finish[About 86.5, using the policy HW 40%, midterm 25%, project 35%.]
```

ReAct vs Toolformer using the agent summary slide:

| | ReAct | Toolformer |
| --- | --- | --- |
| Memory | Short-term: the trace stays in the prompt | None |
| Planning | With feedback: each thought uses the last observation | Without feedback: calls are inserted in one pass |
| Action | Uses tools | Uses tools |
| Capability acquisition | Fine-tuned on the slide (also works with prompting alone) | Fine-tuned |

For this task, ReAct fits better because the answer depends on what the search returns: it has to read the grading policy first and then plan the calculation from it, and it can retry if the search misses. Toolformer only learns when to insert API calls while generating text, so it cannot plan around feedback from the search result, and adding new tools or a new policy format means fine-tuning again.

**(d)** 

(i) CLIP is trained on image and caption pairs so that matching images and text end up close together in one shared embedding space. To retrieve a figure, encode every slide figure once with CLIP's image encoder and store the vectors, encode the text question with CLIP's text encoder, and return the figure with the highest cosine similarity. No task-specific training is needed because CLIP is already aligned, i.e. zero-shot.

(ii) A typical multimodal LLM has three components: an encoder (e.g. a CLIP vision encoder) that turns the figure into features, a connector that bridges the vision features to the LLM, and the LLM that reads them together with the text and writes the answer. Feature-level fusion example: Flamingo, which feeds visual features into the LLM through cross-attention layers. Token-level fusion example: PaLM-E, which turns visual features into tokens placed alongside the text tokens at the input.

# 3 Labs (40 points + 10 bonus points)

## 3.1 Lab 1. Transfer learning with few labels (8 points)

**(a)**  Source test accuracy: 0.9981.

**(b)** 
```python
def make_target_model(source, mode, n_classes=5):
    """Return a SmallCNN for the target task with a new, randomly initialized n_classes-way head.
    mode='scratch' : random initialization, all weights trainable
    mode='feature' : copy source.features and freeze them (fixed feature extractor); only the head trains
    mode='finetune': copy source.features; all weights trainable
    """
    device_ = next(source.parameters()).device
    model = SmallCNN(n_classes=n_classes).to(device_)                    # new trunk + new 5-way head
    if mode in ('feature', 'finetune'):
        model.features.load_state_dict(source.features.state_dict())    # copy the source trunk
    if mode == 'feature':
        for p in model.features.parameters():
            p.requires_grad_(False)                                       # freeze the trunk
    return model
```
```

420997 645 420997
420997 645 420997
```

Trainable parameters: 420997 645 420997. Feature mode only trains the new 5-way head, 128 × 5 + 5 = 645 weights, while scratch and finetune train the full 420,352-weight trunk plus the head.

**(c)**

| n per class | scratch | feature | finetune |
| --- | --- | --- | --- |
| 10 | 0.8023 | 0.8202 | 0.8391 |
| 100 | 0.9570 | 0.8842 | 0.9698 |

![Lab 1 target accuracy vs training step, n = 10](figures/lab1_n10_curves.png)

**(d)** At n = 10, fine-tuning is best (0.8391), followed by feature extraction (0.8202) and scratch (0.8023). At n = 100 the ranking changes: fine-tuning is still best (0.9698), but scratch (0.9570) now beats feature extraction (0.8842).

Scratch has to learn every weight from only 50 images, so it fits the training set quickly and stalls around 0.80 by step 50. Both transfer modes start from a trunk that already learned strokes and shapes on digits 0 to 4, and those features also help with digits 5 to 9, i.e. the pre-trained weights are a better starting point than random ones. Fine-tuning uses that starting point and can still adapt the trunk to the new digits, so it is best at both n. Feature extraction only trains the 645-weight head, so it cannot overfit much, but it is also stuck with features learned for a different task. That gives it a ceiling: with 10 labels per class it still beats scratch, but with 100 labels per class scratch and fine-tuning can learn features for 5 to 9 directly and pass it. Feature extraction also learns slowest, starting at 0.34 at step 25 and still rising at step 300, because only the randomly initialized head is training.

Full fine-tuning on only 50 images is risky because about 421,000 weights are trained on 50 examples. The model can memorize the training images and drift away from the useful source features, i.e. overfit, and the result can depend a lot on the learning rate and number of steps. Here it worked because MNIST digits are simple and the source and target tasks are very similar, but on a harder target task or with more training steps it could do worse than feature extraction.

## 3.2 Lab 2. Self-supervised pretraining with SimCLR (8 points)

**(a)**
```python
def nt_xent_loss(z1, z2, tau=0.5):
    """SimCLR (NT-Xent) loss. z1[k] and z2[k] (shape (N, d)) are projections of the two views of image k.
    Return the mean of l(i, j) over all 2N views, using cosine similarity and temperature tau."""
    N = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)          # (2N, d) unit vectors
    sim = z @ z.T / tau                                         # (2N, 2N) cosine similarity / tau
    self_mask = torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float('-inf'))             # exclude k = i
    partner = torch.cat([torch.arange(N, 2 * N), torch.arange(0, N)]).to(z.device)  # view i's positive
    return F.cross_entropy(sim, partner)                        # mean of l(i, j) over all 2N views
```

```
1.4200 1.4200
loss at initialization 6.928   log(2N - 1) = 6.930
```

The loss is 1.4200 for the provided z1, z2 and stays 1.4200 after multiplying z1 by 3 and z2 by 0.5, because the loss only uses cosine similarity, which ignores vector length. For the untrained network with N = 512, the loss is 6.928, close to log(2N − 1) = log(1023) = 6.930. An untrained encoder gives all views roughly the same similarity to each other, so the softmax over the 2N − 1 candidates is close to uniform. The cross-entropy of a uniform guess over 2N − 1 choices is log(2N − 1), i.e. the model cannot yet tell which view is the partner.

**(b)** 
```
epoch 1: loss 5.6687 (23s)
epoch 2: loss 5.3463 (22s)
epoch 3: loss 5.2710 (21s)
epoch 4: loss 5.2351 (22s)
epoch 5: loss 5.2126 (21s)
```

The loss drops from 6.93 at initialization to 5.21 after 5 epochs without using any labels, i.e. the encoder learns to match the two augmented views of each image against the other 1022 views in the batch. Most of the drop happens in the first epoch and it keeps slowly improving after that.

**(c)** 
```python
def linear_probe(H_train, Y_train, H_test, Y_test, n_per_class=None,
                 steps=500, lr=1e-2, seed=0):
    """Linear evaluation on frozen features. H_train holds the features of ALL training images.
    1. Standardize features with the mean and std of H_train (no labels needed).
    2. Keep n_per_class labeled examples per class (all of them if n_per_class is None).
    3. Train nn.Linear (zero-initialized) with full-batch Adam for `steps` steps; return test accuracy."""
    mean, std = H_train.mean(0), H_train.std(0) + 1e-6           # 1. stats from ALL training features
    H_train, H_test = (H_train - mean) / std, (H_test - mean) / std
    if n_per_class is not None:                                  # 2. keep n labeled examples per class
        H_train, Y_train = few_shot_subset(H_train, Y_train, n_per_class, seed=seed)
    n_classes = int(max(Y_train.max(), Y_test.max())) + 1
    clf = nn.Linear(H_train.shape[1], n_classes)
    nn.init.zeros_(clf.weight); nn.init.zeros_(clf.bias)         # 3. zero-initialized linear layer
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    for _ in range(steps):                                       # full-batch Adam
        loss = F.cross_entropy(clf(H_train), Y_train)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (clf(H_test).argmax(1) == Y_test).float().mean().item()
```

```
n/class  random init       SimCLR
10            0.6942       0.8916
100           0.8383       0.9643
all           0.9236       0.9834
```

The frozen SimCLR encoder beats the frozen random encoder at every n, and the gap is largest with the fewest labels: +19.7 points at n = 10, +12.6 at n = 100 and +6.0 with all labels. SimCLR's features already separate the digits, so a linear layer needs very few examples to find the boundaries. With only 10 labels per class, SimCLR (0.8916) already beats the random encoder trained on 100 per class (0.8383). The gap gets smaller with all labels because even random conv features give a linear layer enough to work with on MNIST when there is plenty of data.

**(d)** 
```
supervised source (Lab 1): target test accuracy 0.8202
             SimCLR source: target test accuracy 0.8655
```

The SimCLR source does better on the Lab 1 target task (0.8655 vs 0.8202, +4.5 points), and even beats full fine-tuning of the supervised source from Lab 1 (0.8391). The supervised source model saw the 30,596 labeled images of digits 0 to 4 and never saw a 5 to 9. The SimCLR encoder saw all 60,000 training images, including digits 5 to 9, but never any labels. So seeing the target digits without labels helped more than labels on different digits. The supervised source learned features for telling 0 to 4 apart, while SimCLR learned general features for all ten digits.

(ii) The projection z = g(h) is trained to be invariant to the augmentations, so g throws away information like position, size and stroke intensity that the contrastive loss does not need but downstream tasks might. h sits before that, so it keeps more general information, and SimCLR found that evaluating h gives much better linear-probe accuracy than z.

(iii) Horizontal flip is common for natural images but would hurt on digits, because a mirrored digit is no longer the same digit, e.g. a flipped 3 looks like ε and flipped 2 and 5 get confused, so the model would learn to treat different classes as the same. RotNet is weaker on MNIST because some digits look like rotations of each other or of themselves, e.g. 6 and 9, or 0, 1 and 8 under 180°, so the rotation label is often ambiguous. Digits are also simple, centered and grayscale, so the model can guess the rotation from low-level stroke cues. On ImageNet, objects have a clear natural "up" (sky, ground, gravity), so predicting rotation forces the model to recognize objects.

## 3.3 Lab 3. A denoising diffusion model on 2-D data (8 points)

**(a)**  
```python
def q_sample(x0, t, eps):
    """Sample x_t ~ q(x_t | x_0) in one shot. x0, eps: (B, 2); t: LongTensor (B,) with values in 1..T."""
    ab = alpha_bars[t][:, None]                       # (B, 1): alpha_bar_t for each sample
    return ab.sqrt() * x0 + (1 - ab).sqrt() * eps     # signal part + noise part
```

```
x_100 closed form: mean [ 0.946 -0.002]  std [0.32  0.322]
x_100 chain      : mean [ 0.946 -0.001]  std [0.322 0.32 ]
x_T from data    : mean [-0.004  0.003]  std [0.999 0.997]
```

The one-jump q_sample and the 100-step forward_chain agree: both give a mean of about (0.946, 0.000) and a std of about 0.32 per coordinate, i.e. √ᾱ_100 · (1, 0) and √(1 − ᾱ_100), matching the expected (0.947, 0.000) and 0.321. So the closed form gives the same distribution without running the chain.

ᾱ_T = 4.036e-05, so √ᾱ_T ≈ 0.006 and almost none of the data is left at t = T. x_T from data has mean about (0, 0) and std about 1 per coordinate, i.e. it is essentially pure N(0, I), which is why sampling can start from x_T ~ N(0, I).

**(b)** 
```python
def train_ddpm(model, steps=4000, batch_size=1024, lr=1e-3):
    """Algorithm 1 (L_simple). Returns the per-step losses."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        x0 = sample_data(batch_size)                          # real data
        t = torch.randint(1, T + 1, (batch_size,))            # t ~ Uniform{1, ..., T}
        eps = torch.randn_like(x0)                            # eps ~ N(0, I)
        x_t = q_sample(x0, t, eps)                            # one-jump noisy input
        loss = ((eps - model(x_t, t)) ** 2).sum(dim=1).mean() # L_simple: ||eps - eps_theta||^2
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses
```

![L_simple training loss](figures/lab3_loss.png)

Training took about 10 s. The loss drops from about 2 to about 0.5 within the first 300 steps, then levels off around 0.41, well above zero. MSE regression is minimized by predicting the average noise given the input, E[ε | x_t, t], not the exact ε. For a given x_t many pairs (x_0, ε) could have produced it, so the true ε is uncertain and that leftover variance cannot be learned away. This is worst at small t: there x_t ≈ x_0 plus a tiny bit of noise, and the noise is much smaller than the spread of the data itself (std 0.1 within each mode), so ε is almost impossible to separate from x_0.


**(c)** 
```python
@torch.no_grad()
def p_sample_loop(model, n, add_noise=True, keep=()):
    """Algorithm 2 with sigma_t^2 = beta_t. Returns samples x_0 (n, 2) and {t: x_t for t in keep}.
    add_noise=False replaces sigma_t * z by 0 at every step."""
    model.eval()
    x = torch.randn(n, 2)
    traj = {T: x.clone()} if T in keep else {}
    for t in range(T, 0, -1):
        t_batch = torch.full((n,), t, dtype=torch.long)           # same t for every sample
        eps_hat = model(x, t_batch)                               # predicted noise
        mean = (x - betas[t] / (1 - alpha_bars[t]).sqrt() * eps_hat) / alphas[t].sqrt()
        if t > 1 and add_noise:
            x = mean + betas[t].sqrt() * torch.randn_like(x)      # sigma_t z with sigma_t^2 = beta_t
        else:
            x = mean                                              # z = 0 at t = 1, or when add_noise=False
        if t - 1 in keep:
            traj[t - 1] = x.clone()
    return x, traj
```

![Data vs DDPM samples](figures/lab3_samples.png)

```
data: within 0.3 of a center: 0.989   per mode: [0.126 0.125 0.128 0.126 0.118 0.126 0.11  0.128]
DDPM: within 0.3 of a center: 0.945   per mode: [0.129 0.123 0.098 0.124 0.107 0.128 0.12  0.115]
```

The DDPM samples cover all 8 modes with roughly equal mass (0.098 to 0.129 per mode, close to 1/8 = 0.125), so there is no mode collapse. 94.5% of samples land within 0.3 of a center, compared with 98.9% for the data. The plot shows the difference: a few samples sit between neighboring clusters instead of inside one, i.e. the model is slightly less sharp than the data after only 4,000 training steps. Generating the batch takes T = 1000 evaluations of ε_θ, one per reverse step, each run on all 2,000 samples at once (2,000,000 per-sample evaluations in total).

**(d)** 

![Reverse-process snapshots](figures/lab3_snapshots.png)

At t = 1000 the samples are a round cloud of pure N(0, I) noise, and they still look like a round cloud at t = 750, 500 and 250. The 8 clusters only appear in the last stretch between t = 250 and t = 0. This fits the schedule: at t = 250 the noise std √(1 − ᾱ_250) ≈ 0.69 is still about as large as the signal √ᾱ_250 ≈ 0.72, so the data's shape is still buried, and most of the structure is formed in the final steps where the noise is small.

```
no noise: within 0.3 of a center: 1.000   per mode: [0.998 0.    0.    0.    0.    0.    0.    0.002]
```

![Sampling with sigma_t z = 0](figures/lab3_nonoise.png)

Without the noise term, the samples collapse. Every sample is within 0.3 of a center (1.000, vs 0.945 with noise), but 99.8% land on a single mode at (1.41, 0) and the other 0.2% on its neighbor near (1.0, −1.0). The other 6 modes get nothing, and each dot has almost no spread. So the samples are sharp but not diverse, i.e. the "within 0.3" score alone hides a near-total mode collapse.

Each reverse step is a draw from a distribution, not a single correct point. The mean step alone moves every sample to the average of where x_{t-1} could be, and the σ_t z term is what adds back the spread each step should have. Without it, nothing pushes the samples apart, so over 1000 steps they are pulled onto nearly the same path. At large t the model's predictions are almost the same for every sample, so its small biases push all samples the same way, and with no noise to break the symmetry they end up in the same cluster. So the noise term is what keeps both the spread within each mode and the coverage of all 8 modes. A deterministic sampler is possible (DDIM), but it needs a different update rule, not just deleting the noise from DDPM.


## 3.4 Lab 4. Post-training quantization: SmoothQuant and AWQ (8 points)

**(a)**  
```python
def quantize(x, n_bits, dim=None):
    """Symmetric round-to-nearest fake quantization: returns Delta * clamp(round(x / Delta), -qmax, qmax)
    with qmax = 2^(n_bits-1) - 1 and Delta = max|x| / qmax. dim=None uses one Delta for the whole tensor;
    otherwise max|x| is taken along `dim` (dim=0 on W gives one Delta per output channel, dim=1 on X one per token)."""
    if dim is None: 
        max_abs = x.abs().max()                         # one number for the whole tensor
    else: 
        max_abs = x.abs().amax(dim=dim, keepdim=True)   # one number per row or column
    qmax = 2**(n_bits-1) - 1
    delta = max_abs / qmax
    return delta * torch.clamp(torch.round(x / delta), -qmax, qmax)



print(quantize(torch.tensor([-1.2, -0.35, 0.1, 0.7]), 3))     # expected: tensor([-1.2000, -0.4000,  0.0000,  0.8000])
Wq8 = quantize(W, 8, dim=0)                                    # INT8 weights, one step per output channel
for name, Xq in [('FP activations', X), ('A8 per-tensor', quantize(X, 8)),
                 ('A8 per-token', quantize(X, 8, dim=1)), ('A8 per-channel', quantize(X, 8, dim=0))]:
    print(f'{name:>15}: relative error {rel_err(Xq @ Wq8):.4f}')
```
```
tensor([-1.2000, -0.4000,  0.0000,  0.8000])
 FP activations: relative error 0.0070
  A8 per-tensor: relative error 0.0699
   A8 per-token: relative error 0.0295
 A8 per-channel: relative error 0.0102
```
Per-channel gives each input channel its own delta. Each output is a sum over input channels, so the delta changes from term to term and cannot be pulled out of the sum, i.e. every product would need its own rescale, which kills the fast integer matmul. Per-token delta (one per row of X) and per-output-channel delta (one per column of W) stay the same across the whole sum, so we do the integer sum first and rescale once at the end.

Per-token does not solve outliers because the outliers sit in fixed channels, so every token has them. Each row's delta is still set by an outlier and the normal values get only a few grid levels. That is why per-token improves but stays about 4× above the FP activation error (0.0070).

**(b)** 
```python
def smooth(X, W, alpha):
    """SmoothQuant: s_j = max|X[:, j]|^alpha / max|W[j, :]|^(1 - alpha) for input channel j.
    Returns X diag(s)^-1, diag(s) W, s."""
    X_col_max = X.abs().amax(dim=0)          # one max per input channel (column of X)
    W_row_max = W.abs().amax(dim=1)          # one max per input channel (row of W)
    s = X_col_max ** alpha / W_row_max ** (1 - alpha)
    return X / s, W * s[:, None], s          # divide X's columns, multiply W's rows
```
```
tensor([1., 4., 1., 3.])
tensor([[ 1., -4.,  2.,  2.],
        [-2.,  2., -1., -3.]])
tensor([[ 2.,  1., -2.],
        [ 4., -4., -4.],
        [ 2., -1., -2.],
        [-3., -3.,  3.]])
max |X_hat W_hat - XW| = 3.814697265625e-06
alpha=0.0: W8A8 error 0.0744   max|X_hat|   30.14   max|W_hat|   1.000
alpha=0.1: W8A8 error 0.0492   max|X_hat|   21.44   max|W_hat|   1.406
alpha=0.2: W8A8 error 0.0332   max|X_hat|   15.25   max|W_hat|   1.976
alpha=0.3: W8A8 error 0.0230   max|X_hat|   10.85   max|W_hat|   2.778
alpha=0.4: W8A8 error 0.0166   max|X_hat|    7.72   max|W_hat|   3.905
alpha=0.5: W8A8 error 0.0132   max|X_hat|    5.49   max|W_hat|   5.490
alpha=0.6: W8A8 error 0.0118   max|X_hat|    3.91   max|W_hat|   7.717
alpha=0.7: W8A8 error 0.0125   max|X_hat|    2.78   max|W_hat|  10.848
alpha=0.8: W8A8 error 0.0154   max|X_hat|    1.98   max|W_hat|  15.250
alpha=0.9: W8A8 error 0.0205   max|X_hat|    1.41   max|W_hat|  21.438
alpha=1.0: W8A8 error 0.0292   max|X_hat|    1.00   max|W_hat|  30.136
```
![SmoothQuant W8A8 error vs alpha](figures/lab4b_smoothquant_alpha.png)

Sweeping alpha from 0.0 to 1.0 gives a U-shaped error plot, with the best alpha = 0.6 (error 0.0118, vs 0.0699 for plain per-tensor W8A8). Near 0 the activations keep their spikes (max|X_hat| = 30.14, max|W_hat| = 1.00), and near 1 the spikes move into the weights (max|X_hat| = 1.00, max|W_hat| = 30.14), so one side always has a dominant value that sets its delta. In the middle neither side has a dominant spike, i.e. both maxima are equal at alpha = 0.5 (5.49), and the error is lowest. The best alpha is slightly above 0.5 because weights use one delta per output channel while activations use one delta for the whole tensor, so the weights can handle a bit more range.

**(c)** 
```python
def w3_error(s=None, keep=None, n_bits=3):
    """Relative error of Y = XW when W is quantized per output channel to n_bits; activations stay in full precision.
    s: optional per-input-channel scale (AWQ): use (X diag(s)^-1) Q(diag(s) W) = X [diag(s)^-1 Q(diag(s) W)].
    keep: optional indices of input channels whose weights (rows of W) stay in full precision."""
    if s is None:
        s = torch.ones(C)                         # no scaling: plain round-to-nearest

    W_scaled = W * s[:, None]                     # step 1: scale each ROW of W (same trick as smooth)
    W_q = quantize(W_scaled, n_bits, dim=0)       # step 2: one Delta per OUTPUT channel

    if keep is not None:
        W_q[keep] = W_scaled[keep]                # step 3: kept rows skip rounding

    W_eff = W_q / s[:, None]                      # step 4: undo the scaling
    return rel_err(X @ W_eff)                     # step 5: compare with the true Y
```

```
RTN INT3                : 0.2946
keep 4 FP by activation : 0.0463
keep 4 FP by weight     : 0.2946
keep 4 FP at random     : 0.2906
```

Keeping just 4 of 256 channels (about 1.5%) in full precision cuts the error about 6x, but only when the channels are picked by average |activation|. Picking by average |weight| does not change the error at all, and random barely helps. This is because the output error on each weight is multiplied by its input, i.e. error ≈ activation × weight error, so a weight matters because of the activation it meets, not its own size.

The 4 activation-salient channels are the outlier channels with activations about 50x larger, so each adds about 50² = 2500x more squared error than a normal channel. That is 4 × 2500 = 10,000 vs 252 × 1 = 252, i.e. about 97% of the error. Removing it leaves √(252 / 10,252) ≈ 0.157 of the original error, and 0.2946 × 0.157 ≈ 0.046, which matches the measured 0.0463.

(c)(ii)
```
s=1    : error 0.2946   salient-weight error ratio 1.000 (1/s = 1.000)   mean Delta'/Delta 1.000
s=1.25 : error 0.2442   salient-weight error ratio 0.822 (1/s = 0.800)   mean Delta'/Delta 1.007
s=1.5  : error 0.2049   salient-weight error ratio 0.673 (1/s = 0.667)   mean Delta'/Delta 1.026
s=2    : error 0.1636   salient-weight error ratio 0.496 (1/s = 0.500)   mean Delta'/Delta 1.130
s=3    : error 0.1484   salient-weight error ratio 0.385 (1/s = 0.333)   mean Delta'/Delta 1.491
s=4    : error 0.1558   salient-weight error ratio 0.361 (1/s = 0.250)   mean Delta'/Delta 1.938
s=8    : error 0.1857   salient-weight error ratio 0.353 (1/s = 0.125)   mean Delta'/Delta 3.839
```

(c)(iii)
```
AWQ errors: [0.2946 0.2079 0.1552 0.15   0.1641 0.1814 0.1941 0.2    0.2021 0.2027
 0.2029] -> best alpha 0.3, error 0.1500
```

The AWQ search finds the same sweet spot as the hand sweep. The outlier channels have an average activation of about 40, and 40^0.3 ≈ 3, i.e. the best alpha scales them by about the best s from (ii), while normal channels get s ≈ 1.

**(d)** Up to s = 2 the salient-weight error ratio follows 1/s closely (0.822 vs 0.800, 0.673 vs 0.667, 0.496 vs 0.500) and Δ'/Δ stays near 1 (at most 1.13), so the slide's argument holds. Beyond about s = 2 to 3 it fails: Δ'/Δ grows to 1.49, 1.94 and 3.84, and the ratio plateaus around 0.35 instead of following 1/s. Once the scaled salient weight becomes the largest value in its output column, it sets that column's Δ, so Δ' grows with s and cancels the benefit. The bigger Δ' also applies to the other weights in that column, so their rounding error grows and the output error rises again after s = 3 (0.1484 → 0.1558 → 0.1857).

## 3.5 Lab 5. A Switch-style MoE layer (8 points)

**(a)**  
```python
def switch_route(logits, capacity_factor):
    """Top-1 (Switch) routing with expert capacity. logits: (T, N) router logits.
    Returns expert (T,), gate (T,), keep (T,) bool, f (N,), P (N,), capacity (int).
    capacity = int(T / N * capacity_factor). Tokens are kept in order until their expert is full.
    f_i: fraction of tokens whose argmax is expert i (before dropping); P_i: mean router probability of expert i."""
    num_tokens, num_experts = logits.shape
    probs = torch.softmax(logits, dim=-1)                      # router probabilities p(x)
    gate, expert = probs.max(dim=-1)                           # top-1: chosen expert and its probability
    capacity = int(num_tokens / num_experts * capacity_factor)

    one_hot = torch.nn.functional.one_hot(expert, num_experts)  # (T, N): 1 in the chosen expert's column
    seat_number = (one_hot.cumsum(dim=0) * one_hot).sum(dim=1)  # 1st, 2nd, 3rd... token in its expert
    keep = seat_number <= capacity                             # kept until the expert is full

    f = one_hot.float().mean(dim=0)                            # fraction routed to each expert (before dropping)
    P = probs.mean(dim=0)                                      # average router probability per expert
    return expert, gate, keep, f, P, capacity

    
def load_balance_loss(f, P):
    """N * sum_i f_i * P_i (multiply by alpha outside)."""
    num_experts = f.shape[0]
    return num_experts * (f * P).sum()
```

```
[0, 0, 0, 0, 1, 2] [True, True, False, False, True, True] 1.1625
```

The output matches the expected check. With capacity 2, x3 and x4 overflow expert 1, and f = (4/6, 1/6, 1/6) is counted before dropping.

**(b)** 
```python
    def forward(self, x):
        """x: (T, d_model). Returns (y, aux) where y[t] = gate[t] * E_expert[t](x[t]) for kept tokens and
        y[t] = 0 for dropped tokens (the residual connection outside this layer carries them), and
        aux = N * sum_i f_i P_i."""
        expert, gate, keep, f, P, cap = switch_route(self.router(x), self.capacity_factor)
        y = torch.zeros_like(x)                                # dropped tokens stay 0
        for i, expert_net in enumerate(self.experts):
            mine = (expert == i) & keep                        # tokens sent to expert i that got a seat
            if mine.any():
                y[mine] = gate[mine, None] * expert_net(x[mine])
        aux = load_balance_loss(f, P)
        return y, aux
```

```
True 1.0
2 2 True
```

Both checks match. With one expert every token is kept with gate 1, so the output equals the expert's output and the auxiliary loss is 1. With every token pushed to expert 0, only capacity = 2 tokens are kept and the rest have zero output.

**(c)** 
```
tokens per expert (skewed): [382, 242, 135, 89, 86, 41, 33, 16]
CF      skewed drop  skewed util  unbiased drop  unbiased util
1.0           0.366        0.634        0.028        0.972
1.25          0.297        0.562        0.000        0.800
1.5           0.234        0.510        0.000        0.667
2.0           0.123        0.438        0.000        0.500
3.0           0.000        0.333        0.000        0.333
```

A bigger capacity factor drops fewer tokens but leaves more slots empty, i.e. the trade-off on the slides between overflow and wasted memory, compute and communication. With the skewed router, expert 1 gets 382 tokens while capacity at CF 1.0 is only 128, so 36.6% of tokens are dropped. It takes CF 3.0 (capacity 384) to drop nothing, and by then only 33% of slots are used. With the unbiased router, CF 1.0 already drops only 2.8% with 97% of slots used, and CF 1.25 drops nothing with 80% used. Beyond that, raising CF only adds waste. This matches Switch Transformer's finding that low capacity factors (1.0, 1.25) work best, but only when routing is balanced, which is why the load-balancing loss is needed.


**(d)** 
```
step   0: aux 2.2776   drop 0.875   f = [1. 0. 0. 0. 0. 0. 0. 0.]
step  25: aux 1.0562   drop 0.148   f = [0.151 0.178 0.187 0.116 0.087 0.111 0.133 0.037]
step  50: aux 1.0005   drop 0.034   f = [0.137 0.111 0.11  0.124 0.12  0.136 0.136 0.126]
step 100: aux 0.9998   drop 0.010   f = [0.124 0.127 0.124 0.121 0.129 0.127 0.121 0.127]
step 200: aux 0.9999   drop 0.004   f = [0.125 0.125 0.125 0.122 0.128 0.126 0.124 0.125]
```

At step 0 the router is collapsed: every token picks E1, so f = (1, 0, ..., 0) and only capacity = 128 of 1024 tokens are kept, i.e. 87.5% are dropped. The auxiliary loss is 2.28, well above the uniform value of 1. By step 50 the loss is about 1 and f is close to 1/8 for every expert, and by step 200 almost no tokens are dropped (0.4%).

This follows from the gradient in Problem 2.1(d): ∂loss/∂z_k(x) = (αN/T) p_k(x) (f_k − Σ_i f_i p_i(x)). For E1, f_1 = 1 is above the weighted average, so gradient descent pushes its logit down for every token. For the other experts f_k = 0 is below the average, so their logits are pushed up. The overloaded expert loses tokens until every f_i ≈ 1/8, where the push goes to about zero. Because W starts at 0 and gets gradients through the token features h, different tokens can move to different experts instead of all moving together. The loss can dip just below 1 because f and P are not exactly equal vectors.

In real training α must be small (e.g. 0.01) because this loss only cares about spreading tokens evenly, not about which expert is good for a token. The task loss is what makes experts specialize. If α were large, the router would send tokens to the wrong experts just to keep the load even, and model quality would drop.

## 3.6 Bonus. Heavy-hitter KV-cache eviction on GPT-2 (10 points)


**(a)**  

```python
def simulate_cache(A, budget, n_recent):
    num_tokens = A.shape[0]
    cached_tokens = []                          # tokens currently stored, oldest first
    accumulated_attention = np.zeros(num_tokens)  # running total of attention each token received
    retained_per_step = []                      # retained mass at each step t >= budget

    for t in range(num_tokens):
        # Rule 1: the new token joins the cache
        cached_tokens.append(t)

        # Rule 2: if over budget, evict the least-attended non-recent token
        if len(cached_tokens) > budget:
            evictable_tokens = cached_tokens[:len(cached_tokens) - n_recent]
            token_to_evict = min(evictable_tokens, key=lambda j: accumulated_attention[j])
            cached_tokens.remove(token_to_evict)

        # Rule 3: how much of token t's attention lands on tokens still cached
        retained_mass = A[t, cached_tokens].sum()
        if t >= budget:
            retained_per_step.append(retained_mass)

        # Rule 4: rescale to sum to 1, then add each token's share to its running total
        accumulated_attention[cached_tokens] += A[t, cached_tokens] / retained_mass

    return float(np.mean(retained_per_step)), sorted(cached_tokens)
```
```
n_recent=3: retained mass 0.45, final cache [3, 4, 5]
n_recent=1: retained mass 0.85, final cache [0, 1, 5]
```

**(b)** 
```
B= 16: sliding window 0.388   H2O 0.754
B= 32: sliding window 0.450   H2O 0.835
B= 64: sliding window 0.511   H2O 0.905
```
H2O keeps far more attention than the sliding window at every budget. 
Both improve as B grows and the gap gets smaller, since a big enough cache keeps almost everything either way.

**(c)** 
```
position   0          'The': kept by 12/12 heads
position   3   ' computers': kept by 7/12 heads
position  24            '.': kept by 6/12 heads
position  57            '.': kept by 6/12 heads
position   8    ' consumed': kept by 5/12 heads
```

"The" is kept by all 12 heads even though it does not carry much meaning. Same goes for the "." marks. Heads with nothing useful to look at still have to spread 100% of their weight, so they park it on the first token and on sentence boundaries, i.e. attention sinks (Xiao et al., 2023, "Efficient Streaming Language Models with Attention Sinks"). "computers" and "consumed" on the other hand carry real meaning from the first sentence. All of this suggests that GPT-2's attention is concentrated on a few tokens, some meaningful and some just sinks, which is why a small cache with heavy hitters retains so much.

**(d)** 

One step's attention only reflects one query, so it is noisy. A token can get little attention now and a lot later. Accumulated attention shows which tokens matter to many queries, i.e. a better guess of future use, and this matters because an evicted token can never come back.

The simulation can differ from real generation for two reasons. First, we recorded A from GPT-2 when it could see every token, then pretended some were missing. In real generation, missing tokens change what the first layer computes, which changes what the next layer sees, and so on, so the real attention would look different and small errors pile up. Second, our passage is already written. A real model with a smaller memory writes its own next tokens, so one different word early on can send it down a different path, and its attention changes from there.