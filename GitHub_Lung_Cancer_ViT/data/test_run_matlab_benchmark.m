cd('c:\Users\suren\OneDrive\Desktop\Final Year Project');
addpath('src');
addpath('data');

fprintf('Starting MATLAB Execution of Benchmarks...\n');
metadataPath = fullfile('data', 'sample_ct_scans', 'dataset_metadata.csv');
if ~exist(metadataPath, 'file')
    generate_realistic_lung_dataset(fullfile('data', 'sample_ct_scans'), 10);
end
testDataset = readtable(metadataPath);
results = evaluate_and_benchmark(testDataset, [], fullfile(pwd, 'results'));
fprintf('\n>>> MATLAB BENCHMARK COMPILATION & EXECUTION COMPLETED SUCCESSFULLY! <<<\n');
