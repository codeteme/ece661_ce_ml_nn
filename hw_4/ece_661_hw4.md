# 1. True/False Questions
**Problem 1.1** False. With SGD, the L1 penalty acts through its subgradient, which shrinks each weight by a fixed amount per step. Near zero this step overshoots, so weights oscillate around zero and become very small but not exactly zero. A final pruning step with a small threshold is still needed. Exact zeros come from proximal updates (soft thresholding), not from plain SGD.

**Problem 1.2**: False. Iterative pruning with PGD keeps the largest weights and zeros the smallest individually, which gives unstructured (element-wise) sparsity. Its zeros are scattered, so it brings little speedup on GPUs and needs specialized hardware. It does save storage. Structured sparsity requires a method like Group Lasso, which zeros whole filters or channels.

**Problem 1.3**: False. Weight sharing reduces storage because each weight is replaced by a small cluster index plus a short codebook (for example, 4 clusters cut N x 32 bits to N x 2 + 4 x 32 bits, almost 16x). It does not reduce computation, because the arithmetic still uses full-precision values.

**Problem 1.4**: False. The roles are reversed. Standard Lasso zeros individual weights, which gives unstructured sparsity. Group Lasso zeros whole groups (filters or channels), which gives structured sparsity. Structured sparsity is more hardware-friendly because it produces smaller dense layers. On AlexNet, Group Lasso (SSL) reached higher GPU speedups (up to 4.94x) than Lasso (up to 1.38x), even with less overall sparsity.

**Problem 1.5**: False. In TTQ, the scaling coefficients for positive and negative weights (Wp and Wn) are learned by gradient descent, not fixed. Their gradients are the sums of the gradients of the weights assigned to them. A latent full-precision copy of the weights is also trained with the straight-through estimator, and the ternary assignments are recomputed from it. So the statement is wrong on both counts.

# 2 Lab 1: Sparse optimization of linear models (30 pts)

## (a)


Let $e_i = X_i W - y_i$, which is a scalar since $X_i \in \mathbb{R}^{1\times 5}$ and $W \in \mathbb{R}^{5\times 1}$. The loss is

$$L = \sum_{i=1}^{3} (X_i W - y_i)^2 = \sum_{i=1}^{3} e_i^2 .$$

By the chain rule, the gradient of one term is

$$\frac{\partial e_i^2}{\partial W} = 2\, e_i \,\frac{\partial e_i}{\partial W} = 2\, X_i^T (X_i W - y_i),$$

which is a $5\times 1$ vector. Summing over the three data points gives

$$\nabla_W L = 2\sum_{i=1}^{3} X_i^T (X_i W - y_i).$$

One step of full-batch gradient descent with learning rate $\mu$ is therefore

$$W_{k+1} = W_k - 2\mu \sum_{i=1}^{3} X_i^T \left(X_i W_k - y_i\right).$$

In matrix form, with $X \in \mathbb{R}^{3\times 5}$ stacking the rows $X_i$ and $y \in \mathbb{R}^{3}$ stacking the targets, this is $W_{k+1} = W_k - 2\mu X^T (X W_k - y)$.

Since $L$ is a sum and not a mean, there is no $1/3$ factor. The factor $2$ from differentiating the square stays, so the effective step size is $2\mu$, not $\mu$.

## (b)

```python
W = np.zeros(5)
for k in range(200):
    W = W - mu * 2 * X.T @ (X @ W - y)   # full-batch gradient descent
```

![Loss](lab1_b_loss.png)

![Weights](lab1_b_weights.png)

Final weights: W = [-0.2694, 0.6770, 0.0259, 0.2401, -1.0812]. Final loss: about 7e-24 (it starts at 11).

Plain gradient descent converges to an optimal solution, but not to a sparse one. The loss starts at 11 and falls in a straight line on the log plot to about 1e-24, which is zero up to floating-point error, so it reaches the global minimum. The weights settle by about step 50 at W = [-0.2694, 0.6770, 0.0259, 0.2401, -1.0812]. All five are nonzero, so the solution has 5 nonzeros instead of the required 2. This happens because there are 3 equations and 5 unknowns, so many weight vectors give zero loss, and gradient descent starting from zero ends at the dense minimum-norm one. The loss does not prefer sparsity, so a sparsity-inducing method is needed.

## (c)

```python
def project(W, n=2):
    W = W.copy()
    W[np.argsort(np.abs(W))[:-n]] = 0.0   # keep the n largest |W_j|, zero the rest
    return W

W = np.zeros(5)
for k in range(200):
    W = project(W - mu * 2 * X.T @ (X @ W - y), n=2)   # gradient step, then prune
```

![Loss](lab1_c_loss.png)

![Weights](lab1_c_weights.png)

Projected gradient descent converges to an optimal solution, and it is also sparse. After each gradient step, only the two largest weights are kept, so the model never has more than 2 nonzeros. The final weights are W = [0, 1, 0, 0, -1] and the loss reaches about 5e-21, which is zero up to floating-point error. This is one of the two exact solutions with at most 2 nonzeros (the other is [0, 0, 3, 7, 0]). The first steps are interesting. For about 13 steps the two largest weights are W1 and W2, and the loss sits on a plateau near 3.4, because the wrong pair is kept. Pruned weights still get a gradient on the next step, so W5 grows until it overtakes W1. Then the kept pair becomes W2 and W5, and the loss drops steeply to zero.

## (d)

```python
for lam in [0.2, 0.5, 1.0, 2.0]:
    W = np.zeros(5)
    for k in range(200):
        W = W - mu * (2 * X.T @ (X @ W - y) + lam * np.sign(W))   # gradient of L + lam*||W||_1
```

![Loss](lab1_d_loss.png)

![Weights](lab1_d_weights.png)

| λ | Final W | Final L |
| :---: | :---: | :---: |
| 0.2 | [-0.0745, 0.9061, -0.0086, 0.0038, -0.9983] | 0.0057 |
| 0.5 | [-0.0021, 0.9608, 0.0090, 0.0017, -0.9181] | 0.0318 |
| 1.0 | [-0.0341, 0.9303, 0.0185, 0.0043, -0.8351] | 0.1047 |
| 2.0 | [0.0047, 0.8640, -0.0220, 0.0343, -0.6698] | 0.4786 |

With ℓ1 regularization and plain gradient descent, the weights move toward the sparse pattern, but the loss does not reach zero, and λ sets a trade-off. In every case W2 and W5 stay large while W1, W3 and W4 shrink toward zero. Larger λ gets there faster: the small weights are near zero by about step 50 for λ = 2 and by about step 100 for λ = 0.5 and 1. For λ = 0.2 they are still shrinking at step 200 (W1 is −0.07 and W2 is still rising), so that run has not fully converged. The loss levels off on a plateau that is higher for larger λ, from 0.006 at λ = 0.2 to 0.48 at λ = 2. This is because ℓ1 also shrinks the two large weights (W5 goes from about −1.0 to −0.67 at λ = 2), so the model fits the data worse. The small weights never become exactly zero. Each step moves a weight by a fixed amount μλ, so the small weights bounce around zero by about that size, which gives the visible jitter for larger λ. A small λ keeps the fit close to optimal but sparsifies slowly, and a large λ gives a sparse pattern quickly at the cost of a worse fit.

## (e)

```python
def soft(w, t):
    return np.sign(w) * np.maximum(np.abs(w) - t, 0.0)   # soft thresholding

for t in [0.004, 0.01, 0.02, 0.04]:                      # t = mu * lambda
    W = np.zeros(5)
    for k in range(200):
        W = soft(W - mu * 2 * X.T @ (X @ W - y), t)      # gradient step, then prox
```

![Loss](lab1_e_loss.png)

![Weights](lab1_e_weights.png)

| Threshold (λ in (d)) | Final W | Final L | Zero pattern final from step |
| :---: | :---: | :---: | :---: |
| 0.004 (0.2) | [-0.0730, 0.9084, -0.0098, 0, -0.9979] | 0.0057 | not reached |
| 0.01 (0.5) | [0, 0.9687, 0, 0, -0.9167] | 0.0286 | 120 |
| 0.02 (1.0) | [0, 0.9375, 0, 0, -0.8333] | 0.1146 | 67 |
| 0.04 (2.0) | [0, 0.8750, 0, 0, -0.6667] | 0.4583 | 37 |

Proximal gradient optimizes the same objective as (d), and it reaches almost the same loss, but it gives exact zeros and a smooth loss curve. The final losses (0.006, 0.029, 0.115, 0.458) are close to the ones in (d) (0.006, 0.032, 0.105, 0.479), and W2 and W5 are shrunk by the same amount, so ℓ1 has the same bias in both methods and larger thresholds fit the data worse. The difference is how the small weights behave. Soft thresholding sets any weight smaller than the threshold exactly to zero, so for thresholds 0.01, 0.02 and 0.04, W1, W3 and W4 are exactly zero from step 120, 67 and 37, and the loss is perfectly flat afterwards. In (d), the small weights keep bouncing around zero and the loss keeps jittering. A larger threshold reaches the sparse pattern faster but at a higher loss. For the smallest threshold, 0.004, the speed of convergence is the same as in (d): W1 is still −0.073 at step 200, so it has not yet become sparse.

## (f)

```python
def trimmed_prox(W, t, h=2):
    W = W.copy()
    idx = np.argsort(np.abs(W))[:len(W) - h]    # the 3 smallest |W_j|
    W[idx] = soft(W[idx], t)                    # penalize only these
    return W

for lam, t in zip([1, 2, 5, 10], [0.02, 0.04, 0.1, 0.2]):   # t = mu * lambda
    W = np.zeros(5)
    for k in range(200):
        W = trimmed_prox(W - mu * 2 * X.T @ (X @ W - y), t)
```

![Loss](lab1_f_loss.png)

![Weights](lab1_f_weights.png)

![Early steps](lab1_f_early.png)

| λ (threshold) | Final W | Final L | Zero pattern final from step |
| :---: | :---: | :---: | :---: |
| 1 (0.02) | [0, 1, 0, 0, -1] | 7e-26 | 29 |
| 2 (0.04) | [0, 1, 0, 0, -1] | 1e-22 | 17 |
| 5 (0.1) | [0, 1, 0, 0, -1] | 9e-22 | 12 |
| 10 (0.2) | [0, 1, 0, 0, -1] | 5e-21 | 14 |

Trimmed ℓ1 converges to the exact sparse solution for every λ, while ℓ1 does not. All four runs end at W = [0, 1, 0, 0, -1] with a loss of about 1e-21 or lower, whereas ℓ1 in (d) and (e) stopped at losses between 0.006 and 0.48, with W2 and W5 shrunk below 1 and −1. The reason is that ℓ1 shrinks every nonzero weight by the same amount, which biases the large weights. Trimmed ℓ1 only penalizes the three smallest weights, so the two large ones are never shrunk and the loss keeps falling in a straight line on the log plot. The zero pattern settles at step 29 for λ = 1 and at steps 17, 12 and 14 for λ = 2, 5 and 10, so the larger values prune faster. For λ = 1 the loss bends around step 30, while W1 is still being shrunk toward zero, and drops steeply once W1 reaches zero. The final loss is lowest for the smallest λ (7e-26, against 5e-21 for λ = 10), but all four are zero up to floating-point error.

The early steps depend on the threshold. Iterative pruning (PGD) zeroes the three smallest weights at step 1, keeps W1 and W2, and keeps W5 at exactly 0 until about step 14, so its loss stays high (3.5 at step 10). Trimmed ℓ1 with a small threshold (t = 0.02) only shrinks the small weights, so W5 starts growing from step 1 (−0.1, then −0.48 at step 5, then −0.77 at step 10) and the loss is already 0.34 at step 10. W1 is also removed more slowly (final pattern at step 29, against step 14 for PGD). With the largest threshold (t = 0.2), every weight below 0.2 is zeroed at step 1, and its trajectory is identical to iterative pruning. So Trimmed ℓ1 behaves like a soft version of iterative pruning that keeps small weights alive, and with a large threshold it turns into iterative pruning.

# 3 Lab 2: Pruning ResNet-20 model (25 pts)

## (a)

Test accuracy of the floating-point pretrained model: 91.51% (test loss 0.3231).

## (b)

```python
def prune_by_percentage(layer, q=70.0):
    # Convert the weight of "layer" to numpy array
    weights = layer.weight.data.cpu().numpy()

    # Compute the q-th percentile of the abs of the converted array
    abs_weights = np.abs(weights)
    threshold = np.percentile(abs_weights, q)

    # Generate a binary mask same shape as weight to decide which element to prune
    mask = (abs_weights > threshold).astype(np.float32)

    # Convert mask to torch tensor and put on GPU
    mask_tensor = torch.from_numpy(mask).to(layer.weight.device)

    # Multiply the weight by mask to perform pruning
    layer.weight.data.mul_(mask_tensor)
```

| Pruning percentage (q) | Test accuracy (no finetuning) |
| :---: | :---: |
| 10% | 91.45% |
| 30% | 90.28% |
| 50% | 82.10% |
| 70% | 42.23% |
| 90% | 10.00% |

- Pruning up to 30% of the weights lowers accuracy by only 1.23 points, so many small weights are not needed.
- Accuracy falls quickly beyond 50%. At 90% it is 10.00%, which is random guessing for the 10-class CIFAR-10 dataset.

## (c)

```python
def finetune_after_prune(net, trainloader, criterion, optimizer, prune=True):
    # Mask: 1 for nonzero weights, 0 for pruned weights
    weight_mask = {}
    for name, layer in net.named_modules():
        if (isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear)) and 'id_mapping' not in name:
            weight_mask[name] = (layer.weight != 0).float()

    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        if prune:
            for name, layer in net.named_modules():
                if (isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear)) and 'id_mapping' not in name:
                    # Keep pruned weights at zero
                    layer.weight.data.mul_(weight_mask[name])
        # (loss and accuracy logging omitted)
```

Pruning to 85% before finetuning, and the sparsity check afterwards:

```python
prune_by_percentage(layer, q=85)   # applied to every conv/linear layer

net.load_state_dict(torch.load("net_after_finetune.pt", map_location=device))
for name, layer in net.named_modules():
    if (isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear)) and 'id_mapping' not in name:
        np_weight = layer.weight.data.cpu().numpy()
        zeros = np_weight.size - np.count_nonzero(np_weight)
        print(f'Sparsity of {name}: {zeros / np_weight.size:.4f}')
```

- Best test accuracy during 20 epochs of finetuning: 85.55% (test loss 0.4369), reached at epoch 18.
- Accuracy after the first finetuning epoch was 75.36%, and it rose steadily to 85.55%.
- Sparsity is preserved: every layer stays at about 85% zeros (0.8495 to 0.8500, with `final_fc.linear` at exactly 0.85).

## (d)

```python
for epoch in range(20):
    net.train()
    if epoch < 10:
        for name, layer in net.named_modules():
            if (isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear)) and 'id_mapping' not in name:
                q = 8.5 * (epoch + 1)            # 8.5%, 17%, ..., 85% at epoch 9
                prune_by_percentage(layer, q=q)
    if epoch < 9:
        finetune_after_prune(net, trainloader, criterion, optimizer, prune=False)  # pruned weights may recover
    else:
        finetune_after_prune(net, trainloader, criterion, optimizer)               # zeros kept from epoch 9 on
```

| Method | Target sparsity | Best test accuracy |
| :--- | :---: | :---: |
| Single-step pruning + finetuning (c) | 85% | 85.55% |
| Iterative pruning + finetuning (d) | 85% | 84.61% |

- Both models reach 85% unstructured (element-wise) sparsity in every layer.
- Iterative pruning ended 0.94 points lower than single-step pruning. Its final 85% mask was only enforced from epoch 9, so it had about half the finetuning time at the final sparsity. The single-step model had all 20 epochs.
- Accuracy dropped to 78.36% at epoch 9, when the last pruning step was applied, and then recovered. With a longer schedule, iterative pruning might do better, but this run does not show it.

## (e)

```python
def global_prune_by_percentage(net, q=70.0):
    # Gather the absolute weights of all layers
    flattened_weights = []
    for name, layer in net.named_modules():
        if (isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear)) and 'id_mapping' not in name:
            flattened_weights.append(np.abs(layer.weight.data.cpu().numpy()).flatten())
    flattened_weights = np.concatenate(flattened_weights)

    # One global threshold for all layers
    thres = np.percentile(flattened_weights, q)

    # Prune every layer with the global threshold
    for name, layer in net.named_modules():
        if (isinstance(layer, nn.Conv2d) or isinstance(layer, nn.Linear)) and 'id_mapping' not in name:
            weights = layer.weight.data.cpu().numpy()
            mask = (np.abs(weights) > thres).astype(np.float32)
            layer.weight.data.mul_(torch.from_numpy(mask).to(layer.weight.device))

# In the training loop (same schedule as (d)):
q = 8.5 * (epoch + 1)
global_prune_by_percentage(net, q=q)
```

Final test accuracy: 86.00% (test loss 0.4098). This is 1.39 points higher than layer-wise iterative pruning (84.61%). Total sparsity is 85.00%.

| Layer | Zeros |
| :--- | :---: |
| head_conv.0.conv | 34.49% |
| body_op.0.conv1.0.conv | 71.01% |
| body_op.0.conv2.0.conv | 69.44% |
| body_op.1.conv1.0.conv | 68.06% |
| body_op.1.conv2.0.conv | 70.14% |
| body_op.2.conv1.0.conv | 67.80% |
| body_op.2.conv2.0.conv | 73.91% |
| body_op.3.conv1.0.conv | 68.88% |
| body_op.3.conv2.0.conv | 74.73% |
| body_op.4.conv1.0.conv | 78.52% |
| body_op.4.conv2.0.conv | 83.83% |
| body_op.5.conv1.0.conv | 78.57% |
| body_op.5.conv2.0.conv | 86.51% |
| body_op.6.conv1.0.conv | 79.90% |
| body_op.6.conv2.0.conv | 82.39% |
| body_op.7.conv1.0.conv | 83.44% |
| body_op.7.conv2.0.conv | 87.94% |
| body_op.8.conv1.0.conv | 90.14% |
| body_op.8.conv2.0.conv | 98.73% |
| final_fc.linear | 17.81% |
| Total | 85.00% |

- A single global threshold lets the sparsity differ across layers. Sparsity generally increases with depth, and the last block (`body_op.8.conv2`) is 98.73% zeros.
- The first conv (34.49%) and the final FC layer (17.81%) are pruned the least. They are small layers whose weights are larger on average, so the global threshold removes fewer of them.
- The shortcut (`id_mapping`) convolutions are not pruned.

# 4 Lab 3: Fixed-point quantization and finetuning (30 pts)

## (a)

```python
class STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, bit):
        if bit is None:            # no quantization: keep float weights
            wq = w
        elif bit == 0:             # 0 bits: all weights are zero
            wq = w * 0
        else:
            # Mask: 1 for nonzero (kept) weights, 0 for pruned weights
            weight_mask = (w != 0).float()
            nz = w[w != 0]         # nonzero weights only

            # Dynamic scaling from the nonzero weights
            alpha = nz.max() - nz.min()   # scale (range)
            beta = nz.min()               # bias (minimum)
            ws = (w - beta) / alpha       # nonzero entries now in [0, 1]

            # Linear k-bit quantizer: 2^k - 1 intervals
            step = 2 ** bit - 1
            R = torch.round(ws * step) / step   # snap to nearest level, back in [0, 1]

            wq = alpha * R + beta         # undo the scaling
            wq = wq * weight_mask         # pruned zeros stay exactly zero
        return wq

    @staticmethod
    def backward(ctx, g):
        return g, None             # straight-through: pass gradient unchanged
```

- Dynamic scaling: alpha is the range and beta is the minimum of the nonzero weights. Dividing (w - beta) by alpha maps them into [0, 1], so the quantizer adapts to each layer.
- Linear quantizer: with k bits there are 2^k levels and 2^k - 1 intervals. Multiplying by step, rounding, then dividing by step snaps each value to the nearest of the evenly spaced levels. alpha * R + beta maps the result back to the original range.
- Mask: zeros are treated as pruned weights. They are excluded from alpha and beta so they do not distort the range, and wq * weight_mask restores them, so the model keeps its sparsity.
- STE: the forward pass uses the quantized weights. The backward pass returns the gradient unchanged, so the float weights can still be trained even though rounding has zero gradient.
- Special cases: bit=None leaves the weights in floating point, and bit=0 sets them to zero.

## (b)

The residual blocks are quantized to Nbits. The first conv and final FC layer stay in float.

```python
Nbits = 5   # repeated for 5, 4, 3, 2
net = ResNetCIFAR(num_layers=20, Nbits=Nbits)
net = net.to(device)
net.load_state_dict(torch.load("pretrained_model.pt", map_location=device))
test(net)
```

| Precision | Test loss | Test accuracy |
| :--- | :---: | :---: |
| Float32 (pretrained) | 0.3231 | 91.51% |
| 5-bit | 0.3390 | 91.12% |
| 4-bit | 0.3861 | 89.72% |
| 3-bit | 0.9874 | 76.62% |
| 2-bit | 9.5441 | 8.99% |

- Accuracy drops as precision decreases. 5-bit loses 0.39 points and 4-bit loses 1.79 points. 3-bit loses 14.89 points, and 2-bit falls to 8.99%, below the 10% chance level for CIFAR-10.
- Each bit removed halves the number of allowed weight values, so weights are rounded farther from their true values. At 2 bits each layer has only 4 distinct values, and the errors add up across layers.
- The weights and BatchNorm statistics were trained in float and never saw the rounding, so the test loss rises sharply at low bits.

## (c)

Each quantized model was finetuned for 20 epochs with the provided settings. The table gives the best test accuracy during finetuning.

```python
finetune(net, epochs=20, batch_size=256, lr=0.002, reg=1e-4)
net.load_state_dict(torch.load("quantized_net_after_finetune.pt", map_location=device))
test(net)
```

| Precision | Before finetuning (b) | Best after finetuning | Gain |
| :--- | :---: | :---: | :---: |
| 5-bit | 91.12% | 91.55% | +0.43 |
| 4-bit | 89.72% | 91.40% | +1.68 |
| 3-bit | 76.62% | 90.56% | +13.94 |
| 2-bit | 8.99% | 85.98% | +76.99 |

The float baseline is 91.51%.

- Accuracy still falls as precision decreases, but much less than in (b). 5-bit and 4-bit are within about 0.1 points of float. 3-bit ends 0.95 points below float, and 2-bit ends 5.53 points below.
- Final training loss rises as bits drop, from about 0.05 at 5-bit to about 0.28 at 2-bit. A coarser grid limits how well the network can fit even the training data.
- Finetuning helps most where post-training quantization was worst: +0.43 points at 5-bit, +13.94 at 3-bit, and +76.99 at 2-bit, which goes from chance level to 85.98%.
- The straight-through estimator lets the full-precision weights keep updating while the forward pass uses quantized weights, and BatchNorm statistics re-adapt to the quantized activations.
- The numbers are the best test accuracy over 20 epochs, so they are slightly optimistic. 2-bit test accuracy fluctuates by several points between epochs.

## (d)

The 85%-sparse model from Lab 2 (e) was quantized and finetuned for 20 epochs with keep_sparsity=True, so pruned weights stay at zero.

```python
Nbits = 5   # repeated for 5, 4, 3, 2
net = ResNetCIFAR(num_layers=20, Nbits=Nbits)
net = net.to(device)
net.load_state_dict(torch.load("net_after_global_iterative_prune.pt", map_location=device))
test(net)    # accuracy before finetuning

finetune(net, epochs=20, batch_size=256, lr=0.002, reg=1e-4, keep_sparsity=True)
net.load_state_dict(torch.load("quantized_net_after_finetune.pt", map_location=device))
test(net)    # best accuracy after finetuning
```

| Model | Before finetuning | After finetuning | Dense, after finetuning (c) | Difference |
| :--- | :---: | :---: | :---: | :---: |
| Sparse float (Lab 2 e) | 86.00% | n/a | n/a | n/a |
| 5-bit | 86.00% | 87.69% | 91.55% | -3.86 |
| 4-bit | 82.93% | 87.71% | 91.40% | -3.69 |
| 3-bit | 61.48% | 86.97% | 90.56% | -3.59 |
| 2-bit | 10.00% | 82.31% | 85.98% | -3.67 |

- Before finetuning, the pruned model suffers more from quantization. Relative to its own float accuracy, it loses 0.00, 3.07, 24.52 and 76.00 points at 5, 4, 3 and 2 bits. The dense model in (b) loses 0.39, 1.79, 14.89 and 82.52 points.
- After finetuning, the pruned model stays 3.6 to 3.9 points below the dense one at every precision. This gap comes from the capacity lost to pruning, not from extra damage by quantization. Going from 5-bit to 2-bit costs about the same for both models (5.38 vs 5.57 points).
- Finetuning recovers +1.69, +4.78, +25.49 and +72.31 points at 5, 4, 3 and 2 bits. So pruning does not hurt quantization after finetuning, as Lecture 14 states, but it does hurt before finetuning. The finetuned models beat the 86.00% sparse float model at 5, 4 and 3 bits because of 20 extra epochs of training, not because quantization improves accuracy.
- Sparsity stays at 85% because keep_sparsity=True re-applies the mask after every optimizer step and the STE mask restores the zeros. The numbers are the best test accuracy over 20 epochs, so they are slightly optimistic.

# Bonus: A precision budget for a decision model (10 pts)

## (a)

```python
def quantize_rows(weight):
    w = weight.detach()                                   # never modify the input
    amax = w.abs().amax(dim=1, keepdim=True)              # max |W_ij| of each row, shape (rows, 1)
    scale = torch.where(amax > 0, amax / 127, torch.ones_like(amax))   # all-zero row gets scale 1
    q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
    return q, scale
```

Each row gets its own scale, the row's largest absolute weight divided by 127, so the largest weight maps to ±127 and the whole int8 range is used. The row is divided by its scale, rounded, clipped to [-127, 127] and converted to int8. An all-zero row would give a scale of 0 and a 0/0 division, so it gets a scale of 1, which gives zeros and a positive scale. The notebook check `hw.check(quantize_rows)` passed.

## (b)

```python
policy = {
    "embeddings": {"bits": 4, "clip": 0.95},
    "attention":  {"bits": 8, "clip": 1.00},
    "ffn":        {"bits": 8, "clip": 1.00},
}
```

The practice preview reports 96.8% agreement with the original model (5 of 154 decisions changed) and a size of 269.4 MB, which is under the 270 MB limit for 6 points. The official score is computed on held-out requests after the deadline, so this is only an estimate.

The token embeddings are 61% of the weights, so they were the main way to reduce size. Lowering them to 4 bits reached the 270 MB tier while keeping attention and feed-forward layers at 8 bits. Lowering attention and feed-forward to 4 bits as well (with 6-bit embeddings) gave only 79.9% agreement, so those layers are much more sensitive. With 4-bit embeddings, a larger clip value was better: the number of changed decisions was 10 at clip 0.65, 7 at 0.75 and 0.85, and 5 at 0.95 and 1.00. I chose 0.95. The remaining changes are mostly near-ties, where the original model's top probability was at most 0.50.