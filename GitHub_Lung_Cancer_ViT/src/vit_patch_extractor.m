function [tokens, patchGridSize] = vit_patch_extractor(img, patchSize, embedDim, weights)
% VIT_PATCH_EXTRACTOR
% Splits a 2D lung CT slice into non-overlapping spatial patches, performs
% linear projection into latent embedding dimension D, prepends the learnable
% [CLS] token, and injects 1D sinusoidal/learnable positional encodings.
%
% Inputs:
%   img           - Input CT image [H x W] or [H x W x C], normalized to [0, 1]
%   patchSize     - Spatial patch size P (default: 16)
%   embedDim      - Latent token embedding dimension D (default: 192)
%   weights       - (Optional) Struct with projection and position weights
%
% Outputs:
%   tokens        - Sequence of embedded tokens [(N+1) x D] where N = (H*W)/(P^2)
%   patchGridSize - [gridH, gridW] patch grid dimensions (e.g., [14 14] for 224x224)

if nargin < 2 || isempty(patchSize); patchSize = 16; end
if nargin < 3 || isempty(embedDim); embedDim = 192; end

% Ensure input is 224x224 (standard ViT input)
if size(img, 1) ~= 224 || size(img, 2) ~= 224
    img = imresize(img, [224 224]);
end

if size(img, 3) == 1
    % Replicate across 3 channels for multi-channel feature representation
    img = repmat(img, [1 1 3]);
end

[H, W, C] = size(img);
P = patchSize;
gridH = H / P;
gridW = W / P;
numPatches = gridH * gridW; % 14 * 14 = 196
patchDim = P * P * C;       % 16 * 16 * 3 = 768

% Extract non-overlapping patches
patches = zeros(numPatches, patchDim);
pIdx = 1;
for r = 1:gridH
    for c = 1:gridW
        rStart = (r - 1) * P + 1;
        rEnd = r * P;
        cStart = (c - 1) * P + 1;
        cEnd = c * P;
        patch = img(rStart:rEnd, cStart:cEnd, :);
        patches(pIdx, :) = patch(:)';
        pIdx = pIdx + 1;
    end
end

% Linear Projection: patches * W_proj + b_proj
if nargin >= 4 && isfield(weights, 'W_proj')
    W_proj = weights.W_proj;
    b_proj = weights.b_proj;
    clsToken = weights.clsToken;
    posEmbed = weights.posEmbed;
else
    % Deterministic reproducible Xavier initialization
    rng(42);
    W_proj = randn(patchDim, embedDim) * sqrt(2 / (patchDim + embedDim));
    b_proj = zeros(1, embedDim);
    clsToken = randn(1, embedDim) * 0.02;
    
    % 1D Learnable / Sinusoidal Positional Encoding
    posEmbed = generate_sinusoid_position_encoding(numPatches + 1, embedDim);
end

% Project patches
projectedPatches = patches * W_proj + repmat(b_proj, numPatches, 1);

% Prepend [CLS] token: tokens matrix is [(numPatches + 1) x embedDim]
tokens = [clsToken; projectedPatches];

% Add positional embeddings
tokens = tokens + posEmbed;
patchGridSize = [gridH, gridW];

end

function posEmbed = generate_sinusoid_position_encoding(seqLen, embedDim)
% Generates 2D-compatible sinusoidal position encoding
pos = (0:seqLen-1)';
i = 0:(embedDim/2 - 1);
denom = 10000 .^ (2 * i / embedDim);

posEmbed = zeros(seqLen, embedDim);
posEmbed(:, 1:2:end) = sin(pos ./ denom);
posEmbed(:, 2:2:end) = cos(pos ./ denom);
end
