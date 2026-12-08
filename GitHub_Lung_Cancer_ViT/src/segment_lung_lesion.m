function [lesionMask, lungFieldMask, radiomicFeatures, visualMasks] = segment_lung_lesion(enhancedImg, originalImg)
% SEGMENT_LUNG_LESION
% Performs pulmonary parenchyma segmentation and malignant lesion extraction
% using Otsu thresholding, anatomical morphology, and vessel exclusion rules
% as detailed in Phase 3 & 6 of the base reference paper (Tirupal & Rani).
%
% Inputs:
%   enhancedImg     - Preprocessed normalized CT slice [256x256]
%   originalImg     - Original CT slice for texture and intensity feature extraction
%
% Outputs:
%   lesionMask       - Binary mask of segmented cancer nodules [256x256]
%   lungFieldMask    - Binary mask of segmented bilateral lung fields [256x256]
%   radiomicFeatures - Struct containing quantitative clinical staging metrics:
%                      .lesionCount, .largestLesionArea, .cancerCellCount,
%                      .entropy, .stdDev, .organArea, .meanEccentricity, .meanSolidity
%   visualMasks      - Struct containing intermediate masks for publication figures

if nargin < 2
    originalImg = enhancedImg;
end

enhancedImg = im2double(enhancedImg);
originalImg = im2double(originalImg);
sz = size(enhancedImg);

%% Step 1: Otsu Thresholding for Lung Field Extraction (Eq 10)
% Lung parenchyma exhibits low attenuation compared to surrounding thoracic wall.
% Otsu selects threshold maximizing inter-class variance sigma_b^2(t).
level = graythresh(enhancedImg);
% Invert: dark lung parenchyma becomes 1
initialLung = (enhancedImg < level);

% Clear border touching outer background air
cleanedLung = imclearborder(initialLung);

% Retain the two largest connected components (left and right lungs)
cc = bwconncomp(cleanedLung);
if cc.NumObjects >= 2
    stats = regionprops(cc, 'Area');
    [~, sortIdx] = sort([stats.Area], 'descend');
    lungFieldMask = false(sz);
    lungFieldMask(cc.PixelIdxList{sortIdx(1)}) = true;
    lungFieldMask(cc.PixelIdxList{sortIdx(2)}) = true;
elseif cc.NumObjects == 1
    lungFieldMask = cleanedLung;
else
    % Fallback ellipse if thresholding was too strict
    [X, Y] = meshgrid(linspace(-1, 1, sz(2)), linspace(-1, 1, sz(1)));
    lungFieldMask = ((X/0.7).^2 + (Y/0.6).^2 <= 1.0) & (enhancedImg < 0.35);
end

% Morphological closing and hole filling to encompass internal nodules
lungFieldMask = imclose(lungFieldMask, strel('disk', 7));
lungFieldMask = imfill(lungFieldMask, 'holes');

visualMasks.lungField = lungFieldMask;

%% Step 2: Intra-Pulmonary Candidate Nodule Detection
% Within the lung fields, nodules appear as higher-density opacities (soft-tissue)
lungIntensities = enhancedImg(lungFieldMask);
if isempty(lungIntensities)
    noduleThresh = 0.40;
else
    noduleThresh = mean(lungIntensities) + 1.25 * std(lungIntensities);
end

rawNodules = (enhancedImg > noduleThresh) & lungFieldMask;
rawNodules = bwareaopen(rawNodules, 6); % Remove 1-2 pixel isolated noise
visualMasks.rawNodules = rawNodules;

%% Step 3: Vessel Exclusion Filter & Morphological Cleanup (Phase 6)
% Lung vasculature (arteries/veins) can mimic cancer nodules.
% In accordance with Section 2.3.2 (Phase 6):
% Exclude structures with high eccentricity (> 0.85) AND low solidity (< 0.50).
ccNodules = bwconncomp(rawNodules);
noduleProps = regionprops(ccNodules, 'Area', 'Eccentricity', 'Solidity', 'BoundingBox', 'PixelIdxList');

lesionMask = false(sz);
validLesions = 0;
eccentricities = [];
solidities = [];
areas = [];

for k = 1:length(noduleProps)
    p = noduleProps(k);
    % Vessel exclusion condition:
    isVessel = (p.Eccentricity > 0.85 && p.Solidity < 0.50);
    
    if ~isVessel && p.Area >= 8
        lesionMask(p.PixelIdxList) = true;
        validLesions = validLesions + 1;
        eccentricities(end+1) = p.Eccentricity; %#ok<AGROW>
        solidities(end+1) = p.Solidity; %#ok<AGROW>
        areas(end+1) = p.Area; %#ok<AGROW>
    end
end

% Morphological smoothing on validated nodules
lesionMask = imclose(lesionMask, strel('disk', 2));
visualMasks.lesionMask = lesionMask;

%% Step 4: Radiomic & Morphological Feature Extraction (Phase 7 & Eqs 16-18)
% 1. Lesion Count
radiomicFeatures.lesionCount = validLesions;

% 2. Largest Lesion Area (Eq 18)
if ~isempty(areas)
    radiomicFeatures.largestLesionArea = max(areas);
else
    radiomicFeatures.largestLesionArea = 0;
end

% 3. Total Cancer Cells (pixel count representing tumor burden)
radiomicFeatures.cancerCellCount = sum(lesionMask(:));

% 4. Organ Area (total lung parenchyma area in pixels)
radiomicFeatures.organArea = sum(lungFieldMask(:));

% 5. Shannon Entropy (Texture Complexity - Eq 16)
% H = - sum( p_i * log2(p_i) )
if any(lesionMask(:))
    lesionPixels = originalImg(lesionMask);
else
    lesionPixels = originalImg(lungFieldMask);
end

if isempty(lesionPixels)
    radiomicFeatures.entropy = 0;
    radiomicFeatures.stdDev = 0;
else
    % Compute 256-bin normalized histogram probability
    counts = histcounts(lesionPixels, 256, 'BinLimits', [0 1]);
    p = counts / sum(counts);
    p = p(p > 0);
    radiomicFeatures.entropy = -sum(p .* log2(p));
    
    % Standard deviation of pixel intensities (Eq 17)
    radiomicFeatures.stdDev = std(lesionPixels * 255); % Scaled to 0-255 HU representation
end

% 6. Shape properties
if ~isempty(eccentricities)
    radiomicFeatures.meanEccentricity = mean(eccentricities);
    radiomicFeatures.meanSolidity = mean(solidities);
else
    radiomicFeatures.meanEccentricity = 0;
    radiomicFeatures.meanSolidity = 0;
end

end
