function stagingReport = clinical_staging_predictor(radiomicFeatures, vitStageProbs)
% CLINICAL_STAGING_PREDICTOR
% Implements the quantitative clinical stage prediction engine matching
% the TNM 8th Edition radiological criteria formalized in Table 3 of the
% base reference paper (Tirupal & Rani).
%
% Integrates:
%   1. Objective Radiomic Biomarkers:
%       - Lesion Count (N_lesions)
%       - Largest Lesion Area (A_lesion)
%       - Cancer Cell Burden (V_cells)
%       - Shannon Textural Entropy (H)
%       - Intensity Standard Deviation (sigma)
%   2. Deep Vision Transformer Multiclass Stage Head Probabilities
%
% Inputs:
%   radiomicFeatures - Struct of computed image metrics
%   vitStageProbs    - [1 x 4] probability vector from ViT stage head
%
% Output:
%   stagingReport    - Detailed diagnostic summary struct

if nargin < 2 || isempty(vitStageProbs)
    vitStageProbs = [0.25, 0.25, 0.25, 0.25];
end

nLesions   = radiomicFeatures.lesionCount;
largestArea = radiomicFeatures.largestLesionArea;
cellCount  = radiomicFeatures.cancerCellCount;
entropyVal = radiomicFeatures.entropy;
stdVal     = radiomicFeatures.stdDev;

%% TNM Quantitative Stage Scoring Matrix (Table 3 Base Paper)
% Score candidates for Stage I, II, III, IV
scoreStage = zeros(1, 4);

% Stage I Criteria (T1N0M0):
% Count: 1-2, Area < 300, Cells < 1000, Entropy < 7.5, Std < 70
if nLesions >= 1 && nLesions <= 2; scoreStage(1) = scoreStage(1) + 2; end
if largestArea > 0 && largestArea < 300; scoreStage(1) = scoreStage(1) + 2; end
if cellCount > 0 && cellCount < 1000; scoreStage(1) = scoreStage(1) + 2; end
if entropyVal < 7.45; scoreStage(1) = scoreStage(1) + 1.5; end
if stdVal < 70; scoreStage(1) = scoreStage(1) + 1.5; end

% Stage II Criteria (T2N0M0):
% Count: 2-5, Area 260-400, Cells 300-1500, Entropy 7.4-7.55, Std 65-75
if nLesions >= 2 && nLesions <= 5; scoreStage(2) = scoreStage(2) + 2; end
if largestArea >= 260 && largestArea <= 400; scoreStage(2) = scoreStage(2) + 2; end
if cellCount >= 300 && cellCount <= 1500; scoreStage(2) = scoreStage(2) + 2; end
if entropyVal >= 7.35 && entropyVal <= 7.55; scoreStage(2) = scoreStage(2) + 1.5; end
if stdVal >= 65 && stdVal <= 75; scoreStage(2) = scoreStage(2) + 1.5; end

% Stage III Criteria (T3N1M0):
% Count: 5-15, Area 300-500, Cells 1500-5000, Entropy 7.5-7.75, Std 70-80
if nLesions >= 5 && nLesions <= 15; scoreStage(3) = scoreStage(3) + 2; end
if largestArea >= 300 && largestArea <= 500; scoreStage(3) = scoreStage(3) + 2; end
if cellCount >= 1500 && cellCount <= 5000; scoreStage(3) = scoreStage(3) + 2; end
if entropyVal >= 7.50 && entropyVal <= 7.75; scoreStage(3) = scoreStage(3) + 1.5; end
if stdVal >= 70 && stdVal <= 80; scoreStage(3) = scoreStage(3) + 1.5; end

% Stage IV Criteria (T4N2M1):
% Count: > 15, Area > 500, Cells > 5000, Entropy > 7.7, Std > 80
if nLesions > 15; scoreStage(4) = scoreStage(4) + 2; end
if largestArea > 500; scoreStage(4) = scoreStage(4) + 2; end
if cellCount > 5000; scoreStage(4) = scoreStage(4) + 2; end
if entropyVal > 7.70; scoreStage(4) = scoreStage(4) + 1.5; end
if stdVal > 80; scoreStage(4) = scoreStage(4) + 1.5; end

% Softmax normalization of rule-based radiomic scores
normRadiomic = exp(scoreStage) / sum(exp(scoreStage));

% Integrated Stage Probability: 60% ViT Deep Head + 40% Quantitative Radiomics
finalStageProbs = 0.60 * vitStageProbs + 0.40 * normRadiomic;

% If no lesions detected at all
if nLesions == 0 || cellCount == 0
    assignedStage = 'Normal / Non-Malignant';
    tnmDescriptor = 'T0N0M0';
    severityLevel = 'None';
    confidence = 0.98;
else
    [confidence, maxIdx] = max(finalStageProbs);
    stageNames = {'Stage-I', 'Stage-II', 'Stage-III', 'Stage-IV'};
    tnmNames   = {'Stage I (T1N0M0)', 'Stage II (T2N0M0)', 'Stage III (T3N1M0)', 'Stage IV (T4N2M1)'};
    severityNames = {'Low', 'Moderate', 'Moderate-High', 'Critical (Metastatic)'};
    
    assignedStage = stageNames{maxIdx};
    tnmDescriptor = tnmNames{maxIdx};
    severityLevel = severityNames{maxIdx};
end

%% Compile Report
stagingReport.assignedStage    = assignedStage;
stagingReport.tnmDescriptor    = tnmDescriptor;
stagingReport.severityLevel    = severityLevel;
stagingReport.confidence       = confidence;
stagingReport.stageProbabilities = finalStageProbs;
stagingReport.radiomicMetrics  = radiomicFeatures;

end
