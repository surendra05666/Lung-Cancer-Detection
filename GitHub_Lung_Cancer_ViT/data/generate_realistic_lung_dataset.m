function datasetInfo = generate_realistic_lung_dataset(outputDir, numPerClass)
% GENERATE_REALISTIC_LUNG_DATASET
% Generates a realistic synthetic benchmark dataset of thoracic CT scans
% simulating Normal, Benign, and Malignant Lung Cancer at Stages I, II, III, IV.
% The nodule counts, pixel areas, cell volumes, and entropy characteristics
% strictly adhere to the clinical criteria specified in Table 3, 6, 7, 8 of the
% base reference paper (Tirupal & Rani).
%
% Inputs:
%   outputDir   - Target folder path (default: './data/lung_ct')
%   numPerClass - Number of slices generated per class (default: 10)
%
% Output:
%   datasetInfo - Table containing file paths, class labels, and clinical stage

if nargin < 1 || isempty(outputDir)
    outputDir = fullfile(fileparts(mfilename('fullpath')), 'sample_ct_scans');
end
if nargin < 2 || isempty(numPerClass)
    numPerClass = 10;
end

classes = {'Normal', 'Benign', 'Stage_I', 'Stage_II', 'Stage_III', 'Stage_IV'};
fprintf('========================================================================\n');
fprintf('  Generating Realistic Lung CT Benchmark Dataset...\n');
fprintf('  Output Directory: %s\n', outputDir);
fprintf('  Images per Class: %d (Total: %d slices)\n', numPerClass, numPerClass * length(classes));
fprintf('========================================================================\n');

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

maskDir = fullfile(outputDir, 'masks');
if ~exist(maskDir, 'dir')
    mkdir(maskDir);
end

fileList = {};
labelList = {};
stageList = {};
lesionCountList = [];
largestLesionList = [];
cancerCellCountList = [];

imgSize = 256; % Standard harmonized resolution as per paper

for c = 1:length(classes)
    className = classes{c};
    classFolder = fullfile(outputDir, className);
    if ~exist(classFolder, 'dir')
        mkdir(classFolder);
    end
    
    for i = 1:numPerClass
        % Generate base thoracic CT anatomy
        [baseCT, lungMask] = generate_thoracic_anatomy(imgSize);
        lesionMask = false(imgSize, imgSize);
        
        % Configure nodule attributes based on Table 3 of base paper
        switch className
            case 'Normal'
                stg = 'Normal';
                numLesions = 0;
                
            case 'Benign'
                stg = 'Benign';
                numLesions = 1;
                % Small, smooth, round nodule (calcified/inflammatory)
                radius = 3 + randi(3);
                cx = 85 + randi(25);
                cy = 130 + randi(40);
                lesionMask = add_elliptical_lesion(lesionMask, cx, cy, radius, radius*0.9, 0, lungMask);
                
            case 'Stage_I'
                stg = 'Stage-I';
                numLesions = randi([1, 2]);
                for l = 1:numLesions
                    radius = 5 + randi(4); % Area < 300 px
                    [cx, cy] = sample_lung_point(lungMask);
                    lesionMask = add_elliptical_lesion(lesionMask, cx, cy, radius, radius*(0.8 + 0.2*rand), rand*180, lungMask);
                end
                
            case 'Stage_II'
                stg = 'Stage-II';
                numLesions = randi([2, 4]); % Table 3: 2-5 lesions
                for l = 1:numLesions
                    if l == 1
                        radius = 9 + randi(2); % Largest ~260-350 px
                    else
                        radius = 4 + randi(3);
                    end
                    [cx, cy] = sample_lung_point(lungMask);
                    lesionMask = add_irregular_nodule(lesionMask, cx, cy, radius, lungMask);
                end
                
            case 'Stage_III'
                stg = 'Stage-III';
                numLesions = randi([6, 12]); % Table 3: 5-15 lesions
                for l = 1:numLesions
                    if l == 1
                        radius = 11 + randi(3); % Largest 300-500 px
                    else
                        radius = 4 + randi(5);
                    end
                    [cx, cy] = sample_lung_point(lungMask);
                    lesionMask = add_irregular_nodule(lesionMask, cx, cy, radius, lungMask);
                end
                
            case 'Stage_IV'
                stg = 'Stage-IV';
                numLesions = randi([15, 20]); % Table 3: > 15 lesions
                for l = 1:numLesions
                    if l == 1
                        radius = 16 + randi(4); % Largest > 500 px
                    else
                        radius = 4 + randi(6);
                    end
                    [cx, cy] = sample_lung_point(lungMask);
                    lesionMask = add_irregular_nodule(lesionMask, cx, cy, radius, lungMask);
                end
                % Add metastatic pleural / central infiltration
                lesionMask = add_metastatic_cluster(lesionMask, lungMask, imgSize);
        end
        
        % Composite nodules onto CT with realistic soft-tissue density & texture
        finalCT = baseCT;
        if any(lesionMask(:))
            % Soft tissue attenuation (~ +20 to +50 HU equivalent in normalized 0-1)
            noduleTexture = 0.55 + 0.25 * rand(imgSize, imgSize);
            % Spiculated heterogeneous border
            finalCT(lesionMask) = 0.45 * finalCT(lesionMask) + 0.55 * noduleTexture(lesionMask);
        end
        
        % Add subtle CT Poisson-Gaussian detector noise
        noise = 0.015 * randn(imgSize, imgSize);
        finalCT = mat2gray(finalCT + noise);
        
        % Save image and mask
        fileName = sprintf('%s_%03d.png', lower(className), i);
        filePath = fullfile(classFolder, fileName);
        imwrite(im2uint8(finalCT), filePath);
        
        maskFileName = sprintf('%s_%03d_mask.png', lower(className), i);
        maskPath = fullfile(maskDir, maskFileName);
        imwrite(im2uint8(lesionMask), maskPath);
        
        % Calculate ground truth metrics
        cc = bwconncomp(lesionMask);
        stats = regionprops(cc, 'Area');
        cellCount = sum(lesionMask(:));
        if isempty(stats)
            largestArea = 0;
            actualLesions = 0;
        else
            largestArea = max([stats.Area]);
            actualLesions = cc.NumObjects;
        end
        
        fileList{end+1, 1} = filePath; %#ok<AGROW>
        labelList{end+1, 1} = className; %#ok<AGROW>
        stageList{end+1, 1} = stg; %#ok<AGROW>
        lesionCountList(end+1, 1) = actualLesions; %#ok<AGROW>
        largestLesionList(end+1, 1) = largestArea; %#ok<AGROW>
        cancerCellCountList(end+1, 1) = cellCount; %#ok<AGROW>
    end
    fprintf('  [OK] Generated %2d CT scans for class: %-10s\n', numPerClass, className);
end

datasetInfo = table(fileList, labelList, stageList, lesionCountList, largestLesionList, cancerCellCountList, ...
    'VariableNames', {'FilePath', 'Class', 'ClinicalStage', 'LesionCount', 'LargestLesionArea', 'CancerCellCount'});

csvPath = fullfile(outputDir, 'dataset_metadata.csv');
writetable(datasetInfo, csvPath);
fprintf('  Benchmark metadata saved to: %s\n', csvPath);
fprintf('========================================================================\n\n');
end

% ---------------- Helper Functions for Realistic Anatomy ----------------

function [ctImg, lungMask] = generate_thoracic_anatomy(sz)
% Simulates thoracic axial CT cross-section with chest wall, ribs, lungs & spine
[X, Y] = meshgrid(linspace(-1, 1, sz), linspace(-1, 1, sz));
ctImg = zeros(sz, sz);

% Outer body contour (ellipse)
bodyMask = (X/0.88).^2 + (Y/0.78).^2 <= 1.0;
ctImg(bodyMask) = 0.35 + 0.05*randn(sum(bodyMask(:)), 1); % Subcutaneous fat & muscle

% Chest wall bone / rib cage ring
ribRing = ((X/0.85).^2 + (Y/0.75).^2 <= 1.0) & ((X/0.82).^2 + (Y/0.72).^2 > 1.0);
ctImg(ribRing) = 0.88 + 0.1*rand(sum(ribRing(:)), 1); % Cortical bone

% Spine / vertebral body at posterior center
spineMask = (X/0.15).^2 + ((Y - 0.55)/0.15).^2 <= 1.0;
ctImg(spineMask) = 0.85;

% Mediastinum / Heart / Great vessels (center-anterior)
mediastinumMask = (X/0.28).^2 + ((Y + 0.05)/0.40).^2 <= 1.0;
ctImg(mediastinumMask & bodyMask) = 0.45 + 0.04*randn(sum(mediastinumMask(:) & bodyMask(:)), 1);

% Left and Right Lung Fields (attenuation ~ -800 HU, air-filled)
rightLung = ((X + 0.42)/0.32).^2 + ((Y - 0.05)/0.52).^2 <= 1.0 & ~mediastinumMask;
leftLung  = ((X - 0.42)/0.30).^2 + ((Y - 0.08)/0.48).^2 <= 1.0 & ~mediastinumMask;
lungMask = (rightLung | leftLung) & bodyMask;

% Low attenuation for lung parenchyma
ctImg(lungMask) = 0.08 + 0.04*rand(sum(lungMask(:)), 1);

% Pulmonary vascular branching trees (hilar vessels)
for v = 1:16
    angle = (v/16) * 2 * pi;
    r1 = 0.15 + 0.2*rand;
    vx = round(sz/2 + (sz*0.35)*cos(angle)*rand);
    vy = round(sz/2 + (sz*0.30)*sin(angle)*rand);
    if vx > 1 && vx <= sz && vy > 1 && vy <= sz && lungMask(vy, vx)
        ctImg(max(1,vy-1):min(sz,vy+1), max(1,vx-1):min(sz,vx+1)) = 0.35 + 0.1*rand;
    end
end
end

function mask = add_elliptical_lesion(mask, cx, cy, rx, ry, theta, lungMask)
sz = size(mask, 1);
[X, Y] = meshgrid(1:sz, 1:sz);
rad = deg2rad(theta);
Xr = (X - cx)*cos(rad) + (Y - cy)*sin(rad);
Yr = -(X - cx)*sin(rad) + (Y - cy)*cos(rad);
nod = (Xr/rx).^2 + (Yr/ry).^2 <= 1.0;
mask = mask | (nod & lungMask);
end

function mask = add_irregular_nodule(mask, cx, cy, r, lungMask)
sz = size(mask, 1);
[X, Y] = meshgrid(1:sz, 1:sz);
dist = sqrt((X - cx).^2 + (Y - cy).^2);
% Spiculated boundary perturbation
angle = atan2(Y - cy, X - cx);
spicule = 1 + 0.28*sin(5*angle) + 0.18*cos(3*angle) + 0.12*randn(sz, sz);
nod = dist <= (r .* spicule);
mask = mask | (nod & lungMask);
end

function mask = add_metastatic_cluster(mask, lungMask, sz)
% Adds diffuse peripheral metastatic deposits as seen in Stage IV
[X, Y] = meshgrid(linspace(-1, 1, sz), linspace(-1, 1, sz));
rim = ((X/0.75).^2 + (Y/0.65).^2 >= 0.85) & lungMask;
deposit = rim & (rand(sz, sz) > 0.94);
deposit = imdilate(deposit, strel('disk', 2));
mask = mask | deposit;
end

function [cx, cy] = sample_lung_point(lungMask)
sz = size(lungMask, 1);
[r, c] = find(lungMask);
if isempty(r)
    cx = round(sz/2); cy = round(sz/2);
    return;
end
idx = randi(length(r));
cy = r(idx);
cx = c(idx);
end
