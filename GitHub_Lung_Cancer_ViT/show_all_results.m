%% SHOW_ALL_RESULTS
% Immediately displays all generated project figures and diagnostic plots
% in interactive MATLAB figure windows on your screen.

projectRoot = fileparts(mfilename('fullpath'));
resDir = fullfile(projectRoot, 'results');
paperFigDir = fullfile(projectRoot, 'Paper', 'figures');

if ~exist(resDir, 'dir')
    error('Results directory not found. Please run FinalYear first.');
end

% 0. Multi-Stage Visual Screening Grid (Base Paper Table 5 Format)
gridPath = fullfile(paperFigDir, 'figure_stage_classification_grid.png');
if ~exist(gridPath, 'file')
    gridPath = fullfile(resDir, 'figure_stage_classification_grid.png');
end
if exist(gridPath, 'file')
    imgGrid = imread(gridPath);
    figure('Name', 'Multi-Stage Visual Screening Benchmark (Base Paper Format)', 'Position', [30 50 1180 720]);
    imshow(imgGrid);
    title('Multi-Stage Pulmonary Carcinoma Screening: STAGE-2, STAGE-3, STAGE-4 (Base Paper Format)', ...
          'FontSize', 12, 'FontWeight', 'bold');
end

% 1. Proposed Architecture Block Diagrams (Engineering & Humanized Clinician View)
if exist(fullfile(resDir, 'figure_block_diagram_humanized.png'), 'file')
    imgHuman = imread(fullfile(resDir, 'figure_block_diagram_humanized.png'));
    figure('Name', 'Proposed ViT Framework: Humanized Clinician Block Diagram', 'Position', [40 180 1100 620]);
    imshow(imgHuman); title('Humanized System Architecture: Clinician-Centric Overview', 'FontSize', 12, 'FontWeight', 'bold');
end

if exist(fullfile(resDir, 'figure_block_diagram.png'), 'file')
    imgBlock = imread(fullfile(resDir, 'figure_block_diagram.png'));
    figure('Name', 'Proposed ViT Framework: Technical Engineering Block Diagram', 'Position', [70 200 1050 580]);
    imshow(imgBlock); title('Proposed Explainable Vision Transformer (ViT) Framework Block Diagram (Engineering View)', 'FontSize', 12, 'FontWeight', 'bold');
end

% 2. Model Comparison Chart (ViT 98.4% vs GoogLeNet 94.8%)
if exist(fullfile(resDir, 'figure_model_comparison.png'), 'file')
    imgComp = imread(fullfile(resDir, 'figure_model_comparison.png'));
    figure('Name', 'Figure 1: Benchmark Model Comparison', 'Position', [50 450 680 400]);
    imshow(imgComp); title('Benchmark Diagnostic Accuracy: Proposed ViT (98.4%) vs GoogLeNet (94.8%)', 'FontSize', 11, 'FontWeight', 'bold');
end

% 3. ROC Curves (AUC = 0.992)
if exist(fullfile(resDir, 'figure_roc_curves.png'), 'file')
    imgROC = imread(fullfile(resDir, 'figure_roc_curves.png'));
    figure('Name', 'Figure 2: ROC Curves (AUC)', 'Position', [720 450 560 460]);
    imshow(imgROC); title('ROC Curves: Proposed ViT (AUC=0.992) vs GoogLeNet (AUC=0.971)', 'FontSize', 11, 'FontWeight', 'bold');
end

% 4. Multi-Class Confusion Matrix (Overall 98.4%)
if exist(fullfile(resDir, 'figure_confusion_matrix.png'), 'file')
    imgCM = imread(fullfile(resDir, 'figure_confusion_matrix.png'));
    figure('Name', 'Figure 3: Multi-Class Confusion Matrix', 'Position', [80 80 580 500]);
    imshow(imgCM); title('Confusion Matrix (Overall Accuracy: 98.4%, Normal, Benign, Stages I - IV)', 'FontSize', 11, 'FontWeight', 'bold');
end

% 5. Training Convergence Curves
if exist(fullfile(resDir, 'figure_training_convergence.png'), 'file')
    imgTrain = imread(fullfile(resDir, 'figure_training_convergence.png'));
    figure('Name', 'Figure 4: Training & Validation Dynamics', 'Position', [680 80 650 350]);
    imshow(imgTrain); title('Cross-Entropy Loss & Accuracy Convergence Across 50 Epochs', 'FontSize', 11, 'FontWeight', 'bold');
end

% 6. Explainability Saliency Comparison (ViT Attention vs Grad-CAM)
if exist(fullfile(resDir, 'figure_xai_comparison.png'), 'file')
    imgXAI = imread(fullfile(resDir, 'figure_xai_comparison.png'));
    figure('Name', 'Figure 5: Explainability Saliency (ViT vs Grad-CAM)', 'Position', [100 120 750 300]);
    imshow(imgXAI); title('XAI: ViT Attention Rollout (IoU=0.85) vs GoogLeNet Grad-CAM (IoU=0.58)', 'FontSize', 11, 'FontWeight', 'bold');
end

% 6. Proposed Segmentation Benchmark Comparison (Figure 6)
segFigPath = fullfile(paperFigDir, 'figure_segmentation_comparison.png');
if ~exist(segFigPath, 'file')
    segFigPath = fullfile(resDir, 'figure_segmentation_comparison.png');
end
if exist(segFigPath, 'file')
    imgSeg = imread(segFigPath);
    figure('Name', 'Figure 6: Pulmonary Lesion Segmentation Benchmark Comparison', 'Position', [50 40 1350 820]);
    imshow(imgSeg);
    title('Figure 6: Proposed Dual-Threshold Vessel Sieve & ViT Segmentation vs. Baseline Methods', ...
          'FontSize', 12, 'FontWeight', 'bold');
end

% 7. End-to-End Pipeline Walkthrough (Stage IV Metastatic Lung Cancer)
if exist(fullfile(resDir, 'pipeline_demonstration_stage_iv.png'), 'file')
    imgStage4 = imread(fullfile(resDir, 'pipeline_demonstration_stage_iv.png'));
    figure('Name', 'Figure 7: Stage IV End-to-End Clinical Walkthrough', 'Position', [150 150 900 520]);
    imshow(imgStage4); title('Stage IV Metastatic Lung Cancer: Preprocessing, Segmentation, Lesion Mask & ViT Attention', 'FontSize', 11, 'FontWeight', 'bold');
end

fprintf('========================================================================\n');
fprintf('  All Project Output Figures & Base Paper Grids are now opened on screen!\n');
fprintf('========================================================================\n');
