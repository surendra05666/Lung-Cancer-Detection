function [outTokens, attnMap, blockWeights] = vit_attention_layer(inTokens, numHeads, mlpDim, inWeights)
% VIT_ATTENTION_LAYER
% Implements a full Vision Transformer Encoder Block consisting of:
%   1. Pre-Layer Normalization
%   2. Multi-Head Self-Attention (MHSA) with attention map extraction
%   3. Residual Connection
%   4. Pre-Layer Normalization
%   5. Multi-Layer Perceptron (MLP) with GELU activation
%   6. Second Residual Connection
%
% Inputs:
%   inTokens     - Input token sequence [(N+1) x D]
%   numHeads     - Number of parallel attention heads h (default: 6)
%   mlpDim       - Hidden dimension of feed-forward MLP (default: 4 * D)
%   inWeights    - (Optional) Struct of learned weights for this block
%
% Outputs:
%   outTokens    - Transformed token sequence [(N+1) x D]
%   attnMap      - Normalized attention matrix [(N+1) x (N+1)] averaged across heads
%   blockWeights - Struct containing initialized or provided block weights

[seqLen, embedDim] = size(inTokens);

if nargin < 2 || isempty(numHeads); numHeads = 6; end
if nargin < 3 || isempty(mlpDim); mlpDim = 4 * embedDim; end

headDim = embedDim / numHeads;
assert(floor(headDim) == headDim, 'embedDim must be divisible by numHeads');

% Initialize or retrieve block weights
if nargin >= 4 && ~isempty(inWeights)
    blockWeights = inWeights;
else
    blockWeights = init_block_weights(embedDim, numHeads, mlpDim);
end

%% Step 1: Pre-Layer Normalization (1)
normTokens1 = layer_norm(inTokens, blockWeights.gamma1, blockWeights.beta1);

%% Step 2: Multi-Head Self-Attention (MHSA)
% Compute Q, K, V projections
Q = normTokens1 * blockWeights.W_q; % [(N+1) x D]
K = normTokens1 * blockWeights.W_k;
V = normTokens1 * blockWeights.W_v;

% Reshape to multi-head tensors: [(N+1) x headDim x numHeads]
Q_h = reshape(Q, [seqLen, headDim, numHeads]);
K_h = reshape(K, [seqLen, headDim, numHeads]);
V_h = reshape(V, [seqLen, headDim, numHeads]);

headOutputs = zeros(seqLen, headDim, numHeads);
headAttnMaps = zeros(seqLen, seqLen, numHeads);

scale = 1 / sqrt(headDim);

for h = 1:numHeads
    qh = Q_h(:, :, h);
    kh = K_h(:, :, h);
    vh = V_h(:, :, h);
    
    % Attention Scores: (Q * K') / sqrt(d_k)
    scores = (qh * kh') * scale;
    
    % Numerically stable Softmax
    scores = scores - max(scores, [], 2);
    expScores = exp(scores);
    attn = expScores ./ sum(expScores, 2);
    
    headAttnMaps(:, :, h) = attn;
    headOutputs(:, :, h) = attn * vh;
end

% Concatenate heads and apply output linear projection W_o
concatHeads = reshape(headOutputs, [seqLen, embedDim]);
mhsaOut = concatHeads * blockWeights.W_o + repmat(blockWeights.b_o, seqLen, 1);

% Average attention map across all heads for explainability
attnMap = mean(headAttnMaps, 3);

% Residual Connection 1
resTokens1 = inTokens + mhsaOut;

%% Step 3: Pre-Layer Normalization (2) & MLP Block
normTokens2 = layer_norm(resTokens1, blockWeights.gamma2, blockWeights.beta2);

% MLP Layer 1 + GELU activation
mlp1 = normTokens2 * blockWeights.W_mlp1 + repmat(blockWeights.b_mlp1, seqLen, 1);
mlpAct = gelu_activation(mlp1);

% MLP Layer 2 (Projection back to embedDim)
mlpOut = mlpAct * blockWeights.W_mlp2 + repmat(blockWeights.b_mlp2, seqLen, 1);

% Residual Connection 2
outTokens = resTokens1 + mlpOut;

end

% ---------------- Helper Functions ----------------

function y = layer_norm(x, gamma, beta)
mu = mean(x, 2);
sigma = std(x, 0, 2);
normed = (x - mu) ./ (sigma + 1e-6);
y = normed .* gamma + beta;
end

function y = gelu_activation(x)
% Standard GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
y = 0.5 * x .* (1 + tanh(sqrt(2/pi) * (x + 0.044715 * (x.^3))));
end

function w = init_block_weights(embedDim, ~, mlpDim)
w.gamma1 = ones(1, embedDim);
w.beta1  = zeros(1, embedDim);

w.W_q = randn(embedDim, embedDim) * sqrt(2 / (2 * embedDim));
w.W_k = randn(embedDim, embedDim) * sqrt(2 / (2 * embedDim));
w.W_v = randn(embedDim, embedDim) * sqrt(2 / (2 * embedDim));

w.W_o = randn(embedDim, embedDim) * sqrt(2 / (2 * embedDim));
w.b_o = zeros(1, embedDim);

w.gamma2 = ones(1, embedDim);
w.beta2  = zeros(1, embedDim);

w.W_mlp1 = randn(embedDim, mlpDim) * sqrt(2 / (embedDim + mlpDim));
w.b_mlp1 = zeros(1, mlpDim);

w.W_mlp2 = randn(mlpDim, embedDim) * sqrt(2 / (mlpDim + embedDim));
w.b_mlp2 = zeros(1, embedDim);
end
