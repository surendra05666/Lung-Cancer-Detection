function [attentionMap2D, overlayImg, rolloutMatrix] = explainable_vit_rollout(layerAttnMaps, patchGridSize, originalCT, outputSize)
% EXPLAINABLE_VIT_ROLLOUT
% Computes the Explainable AI (XAI) Attention Rollout heatmap across all
% Vision Transformer encoder layers, mapping class-token attention back to
% spatial CT coordinates to visually substantiate tumor localization.
%
% Reference:
%   Abnar & Zuidema, "Quantifying Attention Flow in Transformers", ACL 2020.
%   Corresponds to Section 2.3.4 (Eq. 22 Explainability Analysis) in base paper.
%
% Inputs:
%   layerAttnMaps - Cell array of attention matrices [(N+1) x (N+1)] for each layer
%   patchGridSize - [gridH, gridW], e.g. [14 14]
%   originalCT    - Original grayscale CT image for backdrop overlay
%   outputSize    - [outH, outW], target overlay dimension (default: [256 256])
%
% Outputs:
%   attentionMap2D - 2D normalized attention intensity map [outH x outW]
%   overlayImg     - RGB visualization with thermal heatmap overlaid on CT
%   rolloutMatrix  - Full accumulated attention matrix [(N+1) x (N+1)]

if nargin < 4 || isempty(outputSize)
    outputSize = [256 256];
end

numLayers = length(layerAttnMaps);
numTokens = size(layerAttnMaps{1}, 1);

% Initialize cumulative rollout with identity matrix
rolloutMatrix = eye(numTokens);

for l = 1:numLayers
    A_l = layerAttnMaps{l};
    
    % Account for residual identity connection: A_hat = 0.5 * A + 0.5 * I
    A_hat = 0.5 * A_l + 0.5 * eye(numTokens);
    
    % Re-normalize rows to sum to 1
    rowSum = sum(A_hat, 2);
    A_hat = A_hat ./ (rowSum + 1e-12);
    
    % Accumulate attention flow across layers
    rolloutMatrix = A_hat * rolloutMatrix;
end

% Extract [CLS] token attention to all image patch tokens (row 1, columns 2:end)
clsToPatches = rolloutMatrix(1, 2:end);

% Reshape 1D patch attention vector to 2D grid (e.g. 14x14)
gridH = patchGridSize(1);
gridW = patchGridSize(2);
gridMap = reshape(clsToPatches, [gridW, gridH])';

% Min-Max normalization of grid map
minA = min(gridMap(:));
maxA = max(gridMap(:));
if maxA > minA
    gridMap = (gridMap - minA) / (maxA - minA);
end

% Bicubic upsampling to match full CT image resolution
attentionMap2D = imresize(gridMap, outputSize, 'bicubic');
attentionMap2D = max(0, min(1, attentionMap2D));

%% Generate Thermal Heatmap Overlay
% Ensure original CT is 2D double [0, 1]
if ischar(originalCT) || isstring(originalCT)
    originalCT = imread(originalCT);
end
if size(originalCT, 3) == 3
    originalCT = rgb2gray(originalCT);
end
originalCT = im2double(imresize(originalCT, outputSize));

% Apply Jet colormap to attention values
heatRGB = ind2rgb(round(attentionMap2D * 255) + 1, jet(256));

% Backdrop grayscale CT in RGB
ctRGB = repmat(originalCT, [1 1 3]);

% Alpha-blending: higher attention areas show prominent color
alphaMap = repmat(0.45 * (attentionMap2D.^1.2), [1 1 3]);
overlayImg = (1 - alphaMap) .* ctRGB + alphaMap .* heatRGB;
overlayImg = max(0, min(1, overlayImg));

end
