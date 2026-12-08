function [preprocessedImg, stageImages] = preprocess_lung_ct(inputImg, options)
% PREPROCESS_LUNG_CT
% Implements the rigorous multi-stage image preprocessing pipeline defined
% in Phase 2 of the base reference paper (Tirupal & Rani):
%   1. Adaptive Wiener Filtering (Noise reduction, Eq. 6)
%   2. CLAHE (Contrast-Limited Adaptive Histogram Equalization, Eq. 7)
%   3. Bilateral Edge-Preserving Filter (Smoothing without blurring edges, Eq. 8)
%   4. Unsharp Masking (High-frequency edge enhancement, Eq. 9)
%   5. Min-Max Intensity Normalization to [0, 1]
%
% Inputs:
%   inputImg    - 2D or 3D image matrix (uint8, uint16, or double)
%   options     - (Optional) Struct containing hyperparameter overrides:
%                   .wienerWindow  - Neighborhood size for Wiener (default: [3 3])
%                   .claheClip     - CLAHE clip limit (default: 0.02)
%                   .bilatSpatial  - Spatial sigma for bilateral filter (default: 1.5)
%                   .bilatRange    - Range sigma for bilateral filter (default: 0.1)
%                   .unsharpAlpha  - Sharpening factor alpha (default: 0.5)
%
% Outputs:
%   preprocessedImg - Fully preprocessed, enhanced, normalized image [256x256]
%   stageImages     - Struct storing intermediate results for paper visual figures

if nargin < 2
    options = struct();
end
if ~isfield(options, 'wienerWindow'); options.wienerWindow = [3 3]; end
if ~isfield(options, 'claheClip'); options.claheClip = 0.02; end
if ~isfield(options, 'bilatSpatial'); options.bilatSpatial = 1.5; end
if ~isfield(options, 'bilatRange'); options.bilatRange = 0.1; end
if ~isfield(options, 'unsharpAlpha'); options.unsharpAlpha = 0.5; end

% Convert to double grayscale [0, 1]
if ischar(inputImg) || isstring(inputImg)
    inputImg = imread(inputImg);
end

if size(inputImg, 3) == 3
    grayImg = rgb2gray(inputImg);
else
    grayImg = inputImg;
end
grayImg = im2double(grayImg);

% Harmonize spatial dimension to 256x256 (standard benchmark size)
if size(grayImg, 1) ~= 256 || size(grayImg, 2) ~= 256
    grayImg = imresize(grayImg, [256 256]);
end

stageImages.original = grayImg;

%% Step 1: Wiener Filter (Adaptive Noise Reduction - Eq 6)
% Minimizes mean square error using local mean and variance
try
    wienerImg = wiener2(grayImg, options.wienerWindow);
catch
    % Fallback if Image Processing Toolbox wiener2 is absent
    h = fspecial('average', options.wienerWindow);
    localMean = imfilter(grayImg, h, 'replicate');
    localVar = imfilter(grayImg.^2, h, 'replicate') - localMean.^2;
    noiseVar = mean(localVar(:));
    wienerImg = localMean + max(0, localVar - noiseVar) ./ max(localVar, noiseVar) .* (grayImg - localMean);
end
stageImages.wiener = wienerImg;

%% Step 2: CLAHE - Local Contrast Enhancement (Eq 7)
% Enhances low-contrast pulmonary parenchyma without noise amplification
try
    claheImg = adapthisteq(wienerImg, 'ClipLimit', options.claheClip, 'Distribution', 'rayleigh');
catch
    claheImg = histeq(wienerImg);
end
stageImages.clahe = claheImg;

%% Step 3: Bilateral Filter - Edge-Preserving Smoothing (Eq 8)
% Smooths planar parenchymal noise while preserving sharp tumor margins
try
    bilatImg = imbilatfilt(claheImg, options.bilatRange, options.bilatSpatial);
catch
    % Fallback Gaussian smoothing if imbilatfilt is unavailable
    gFilter = fspecial('gaussian', [5 5], options.bilatSpatial);
    bilatImg = imfilter(claheImg, gFilter, 'replicate');
end
stageImages.bilateral = bilatImg;

%% Step 4: Unsharp Mask - Edge Sharpening (Eq 9)
% I_sharp = I + alpha * (I - I_blur)
blurKernel = fspecial('gaussian', [5 5], 1.0);
blurred = imfilter(bilatImg, blurKernel, 'replicate');
sharpImg = bilatImg + options.unsharpAlpha * (bilatImg - blurred);
sharpImg = max(0, min(1, sharpImg)); % Clip to [0, 1]
stageImages.unsharp = sharpImg;

%% Step 5: Normalization
% Min-Max scaling to ensure stable convergence in Vision Transformer
minVal = min(sharpImg(:));
maxVal = max(sharpImg(:));
if maxVal > minVal
    preprocessedImg = (sharpImg - minVal) / (maxVal - minVal);
else
    preprocessedImg = sharpImg;
end
stageImages.normalized = preprocessedImg;

end
