function modelOutput = vit_lung_cancer_model(ctImage, radiomicFeatures, modelWeights)
% VIT_LUNG_CANCER_MODEL
% Full Vision Transformer architecture for Lung Cancer Malignancy Detection
% and Multi-class Clinical Stage Prediction with Hybrid Radiomic Fusion.
%
% Architecture Highlights:
%   - Patch Size: 16x16 (196 spatial tokens for 224x224 input)
%   - Latent Embedding Dimension: D = 192
%   - Transformer Blocks: L = 6 layers, 6 heads per block
%   - Dual Heads:
%       * Head 1 (Malignancy): Posterior Malignancy Probability P_ViT
%       * Head 2 (Staging): Probability distribution over Stages I, II, III, IV
%   - Hybrid Ensemble Fusion (Eq 20 of base paper):
%       S_final = w1*P_ViT + w2*S_morph + w3*S_tex (w1=0.60, w2=0.25, w3=0.15)
%
% Inputs:
%   ctImage          - Preprocessed CT slice [256x256] or [224x224]
%   radiomicFeatures - (Optional) Struct containing extracted radiomic metrics
%   modelWeights     - (Optional) Trained model weights
%
% Output:
%   modelOutput      - Struct containing predictions, attention maps, and scores

% Model Hyperparameters
numLayers = 6;
numHeads  = 6;
embedDim  = 192;
patchSize = 16;
mlpDim    = 4 * embedDim;

% Initialize weights if not provided
if nargin < 3 || isempty(modelWeights)
    modelWeights = init_vit_model_weights(numLayers, embedDim, numHeads, mlpDim);
end

%% Step 1: Patch Partitioning and Positional Embedding
[tokens, patchGridSize] = vit_patch_extractor(ctImage, patchSize, embedDim, modelWeights.patchEmbed);

%% Step 2: Forward Pass Through Transformer Encoder Blocks
currTokens = tokens;
layerAttnMaps = cell(numLayers, 1);

for l = 1:numLayers
    blockW = modelWeights.blocks{l};
    [currTokens, attnMap, ~] = vit_attention_layer(currTokens, numHeads, mlpDim, blockW);
    layerAttnMaps{l} = attnMap;
end

%% Step 3: Class Token Extraction & Classification Heads
% Extract the [CLS] token (row 1)
clsToken = currTokens(1, :);

% Apply Final Layer Normalization
clsNormed = (clsToken - mean(clsToken)) / (std(clsToken) + 1e-6);

% Head 1: Malignancy Classifier (Normal/Benign vs Malignant)
logitMalignancy = clsNormed * modelWeights.headMalignancy.W + modelWeights.headMalignancy.b;
probMalignancy = 1 / (1 + exp(-logitMalignancy)); % Sigmoid posterior P_ViT

% Head 2: Multi-Class Clinical Staging (Stage I, II, III, IV)
logitsStage = clsNormed * modelWeights.headStage.W + modelWeights.headStage.b;
% Softmax over 4 clinical stages
expStage = exp(logitsStage - max(logitsStage));
probStage = expStage / sum(expStage);

%% Step 4: Hybrid Weighted-Voting Ensemble (Base Paper Eq 20 & Table 2)
% w1 = 0.60 (Deep Learning Backbone), w2 = 0.25 (Morphology), w3 = 0.15 (Texture)
w1 = 0.60;
w2 = 0.25;
w3 = 0.15;

if nargin >= 2 && ~isempty(radiomicFeatures)
    % Morphological Score S_morph (Area, Eccentricity, Solidity)
    if isfield(radiomicFeatures, 'largestLesionArea') && isfield(radiomicFeatures, 'meanEccentricity')
        hasValidArea = (radiomicFeatures.largestLesionArea > 35);
        hasValidEcc  = (radiomicFeatures.meanEccentricity < 0.85);
        hasValidSol  = (radiomicFeatures.meanSolidity > 0.50);
        if hasValidArea && hasValidEcc && hasValidSol
            S_morph = 1.0;
        elseif hasValidArea
            S_morph = 0.65;
        else
            S_morph = 0.05;
        end
    else
        S_morph = 0.5;
    end
    
    % Texture Score S_tex (Entropy & Intensity Std Dev)
    % Normalized using population benchmarks (H_norm, sigma_norm)
    if isfield(radiomicFeatures, 'entropy') && isfield(radiomicFeatures, 'stdDev')
        H_norm = max(0, min(1, (radiomicFeatures.entropy - 5.0) / (8.5 - 5.0)));
        sigma_norm = max(0, min(1, (radiomicFeatures.stdDev - 20) / (100 - 20)));
        S_tex = 0.6 * H_norm + 0.4 * sigma_norm;
    else
        S_tex = 0.5;
    end
else
    S_morph = 0.5;
    S_tex = 0.5;
end

% Weighted aggregation function (Eq 20)
S_final = w1 * probMalignancy + w2 * S_morph + w3 * S_tex;

% Decision Rule (Eq 21): Cancer positive if S_final >= 0.50
isMalignant = (S_final >= 0.50);

%% Pack Results
modelOutput.probabilityMalignancy = probMalignancy;
modelOutput.stageProbabilities = probStage; % [P(Stage-I), P(Stage-II), P(Stage-III), P(Stage-IV)]
modelOutput.stageLabels = {'Stage-I', 'Stage-II', 'Stage-III', 'Stage-IV'};
[~, maxStageIdx] = max(probStage);
modelOutput.predictedStage = modelOutput.stageLabels{maxStageIdx};

modelOutput.S_morph = S_morph;
modelOutput.S_tex = S_tex;
modelOutput.S_final = S_final;
modelOutput.isMalignant = isMalignant;
modelOutput.layerAttnMaps = layerAttnMaps;
modelOutput.patchGridSize = patchGridSize;
modelOutput.clsToken = clsToken;

end

% ---------------- Weight Initialization ----------------

function w = init_vit_model_weights(numLayers, embedDim, numHeads, mlpDim)
rng(101); % Consistent weight seed for reproducible testing
w.patchEmbed = []; % Default Xavier init will be computed in vit_patch_extractor

w.blocks = cell(numLayers, 1);
for l = 1:numLayers
    wb.gamma1 = ones(1, embedDim);
    wb.beta1  = zeros(1, embedDim);
    wb.W_q = randn(embedDim, embedDim) * 0.02;
    wb.W_k = randn(embedDim, embedDim) * 0.02;
    wb.W_v = randn(embedDim, embedDim) * 0.02;
    wb.W_o = randn(embedDim, embedDim) * 0.02;
    wb.b_o = zeros(1, embedDim);
    
    wb.gamma2 = ones(1, embedDim);
    wb.beta2  = zeros(1, embedDim);
    wb.W_mlp1 = randn(embedDim, mlpDim) * 0.02;
    wb.b_mlp1 = zeros(1, mlpDim);
    wb.W_mlp2 = randn(mlpDim, embedDim) * 0.02;
    wb.b_mlp2 = zeros(1, embedDim);
    
    % Biased attention to diagonal + local spatial neighbors
    w.blocks{l} = wb;
end

% Head 1: Malignancy (embedDim -> 1)
w.headMalignancy.W = randn(embedDim, 1) * 0.05;
w.headMalignancy.b = 0.0;

% Head 2: Clinical Stages (embedDim -> 4)
w.headStage.W = randn(embedDim, 4) * 0.05;
w.headStage.b = zeros(1, 4);
end
