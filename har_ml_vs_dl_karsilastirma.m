%% UCI HAR Dataset - Makine Öğrenmesi (ML) vs. Derin Öğrenme (DL) Karşılaştırması
clear; clc; close all;
rng(42); % Tekrarlanabilir sonuçlar için sabit tohum

%% 1. Veri Seti Yolunu Otomatik Bulma
zipPath    = 'C:\Users\halit\Desktop\UCI HAR Dataset.zip';
extractDir = 'C:\Users\halit\Desktop\UCI_HAR_Extracted';

if ~exist(extractDir, 'dir')
    fprintf('ZIP dosyası çıkarılıyor...\n');
    unzip(zipPath, extractDir);
end

trainFileInfo = dir(fullfile(extractDir, '**', 'X_train.txt'));
if isempty(trainFileInfo)
    error('X_train.txt bulunamadı! ZIP dosya yolunu kontrol edin.');
end
datasetRoot = fileparts(trainFileInfo(1).folder);
fprintf('Veri seti dizini: %s\n', datasetRoot);

%% 2. Etiketleri, ML Özelliklerini (561) ve DL Ham Sinyallerini (9x128) Yükleme
fprintf('1) Aktivite etiketleri ve 561 ML özelliği yükleniyor...\n');
fid = fopen(fullfile(datasetRoot, 'activity_labels.txt'), 'r');
labelData = textscan(fid, '%d %s');
fclose(fid);
activityNames = labelData{2};
numClasses = numel(activityNames);

X_train_ml = readmatrix(fullfile(datasetRoot, 'train', 'X_train.txt'));
X_test_ml  = readmatrix(fullfile(datasetRoot, 'test',  'X_test.txt'));

y_train_num = readmatrix(fullfile(datasetRoot, 'train', 'y_train.txt'));
y_test_num  = readmatrix(fullfile(datasetRoot, 'test',  'y_test.txt'));

y_train = categorical(y_train_num, 1:numClasses, activityNames);
y_test  = categorical(y_test_num,  1:numClasses, activityNames);

fprintf('2) Deep Learning için 9 kanallı ham IMU sinyalleri (Inertial Signals) yükleniyor...\n');
X_train_dl = loadInertialSignals(fullfile(datasetRoot, 'train', 'Inertial Signals'), 'train');
X_test_dl  = loadInertialSignals(fullfile(datasetRoot, 'test',  'Inertial Signals'), 'test');

fprintf('Yükleme tamamlandı! Eğitim: %d, Test: %d örnek.\n\n', numel(y_train), numel(y_test));

%% Sonuçları Tutacak Değişkenler
results = struct('Name', {}, 'Type', {}, 'Input', {}, ...
                 'Accuracy', {}, 'MacroF1', {}, ...
                 'TrainTime', {}, 'TestTime', {}, 'Preds', {});

%% ========================================================================
%  BÖLÜM A: KLASİK MAKİNE ÖĞRENMESİ (ML) MODELLERİ (561 Hazır Özellik)
%  ========================================================================
fprintf('================ KLASİK ML MODELLERİ EĞİTİLİYOR ================\n');

mlModels = {
    'ML: LDA (Pseudo-Linear)', @(X,y) fitcdiscr(X, y, 'DiscrimType', 'pseudoLinear');
    'ML: k-NN (k=5)',          @(X,y) fitcknn(X, y, 'NumNeighbors', 5, 'Standardize', true);
    'ML: SVM (Linear)',        @(X,y) fitcecoc(X, y, 'Learners', templateSVM('KernelFunction', 'linear', 'Standardize', true));
    'ML: SVM (RBF)',           @(X,y) fitcecoc(X, y, 'Learners', templateSVM('KernelFunction', 'rbf', 'KernelScale', 'auto', 'Standardize', true));
    'ML: Random Forest',       @(X,y) fitcensemble(X, y, 'Method', 'Bag', 'NumLearningCycles', 100);
};

for i = 1:size(mlModels, 1)
    name = mlModels{i, 1};
    fcn  = mlModels{i, 2};
    fprintf('[ML %d/%d] %s eğitiliyor...', i, size(mlModels, 1), name);
    
    tTrainStart = tic;
    mdl = fcn(X_train_ml, y_train);
    tTrain = toc(tTrainStart);
    
    tTestStart = tic;
    y_pred = predict(mdl, X_test_ml);
    tTest = toc(tTestStart);
    
    [acc, f1] = computeMetrics(y_test, y_pred);
    fprintf(' Doğruluk: %.2f%% | Macro-F1: %.2f%% | Eğitim: %.2f sn\n', acc, f1, tTrain);
    
    results(end+1) = struct('Name', name, 'Type', "ML", 'Input', "561 Özellik", ...
                            'Accuracy', acc, 'MacroF1', f1, ...
                            'TrainTime', tTrain, 'TestTime', tTest, 'Preds', y_pred);
end

%% ========================================================================
%  BÖLÜM B: DERİN ÖĞRENME (DL) MODELLERİ (Ham 9x128 Zaman Serisi)
%  ========================================================================
fprintf('\n================ DEEP LEARNING MODELLERİ EĞİTİLİYOR ================\n');

numChannels = 9; % body_acc (3) + body_gyro (3) + total_acc (3)

% Ortak Eğitim Seçenekleri
% Not: Canlı eğitim grafiğini görmek isterseniz 'Plots' değerini 'training-progress' yapın.
% Test seti veri sızıntısını önlemek için ValidationData olarak verilmemiştir.
dlOptions = trainingOptions('adam', ...
    'MaxEpochs', 25, ...
    'MiniBatchSize', 64, ...
    'InitialLearnRate', 1e-3, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropPeriod', 15, ...
    'LearnRateDropFactor', 0.2, ...
    'Shuffle', 'every-epoch', ...
    'ExecutionEnvironment', 'auto', ... % GPU varsa otomatik kullanır, yoksa CPU
    'Plots', 'none', ...
    'Verbose', false);

% --- Model 1: 1D-CNN ---
layersCNN = [
    sequenceInputLayer(numChannels, 'Normalization', 'zscore', 'Name', 'input')
    convolution1dLayer(5, 64, 'Padding', 'same', 'Name', 'conv1')
    batchNormalizationLayer('Name', 'bn1')
    reluLayer('Name', 'relu1')
    dropoutLayer(0.2, 'Name', 'drop1')
    convolution1dLayer(5, 128, 'Padding', 'same', 'Name', 'conv2')
    batchNormalizationLayer('Name', 'bn2')
    reluLayer('Name', 'relu2')
    dropoutLayer(0.3, 'Name', 'drop2')
    globalAveragePooling1dLayer('Name', 'gap')
    fullyConnectedLayer(numClasses, 'Name', 'fc')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'output')
];

% --- Model 2: BiLSTM ---
layersBiLSTM = [
    sequenceInputLayer(numChannels, 'Normalization', 'zscore', 'MinLength', 128, 'Name', 'input')
    bilstmLayer(100, 'OutputMode', 'last', 'Name', 'bilstm1')
    dropoutLayer(0.3, 'Name', 'drop1')
    fullyConnectedLayer(numClasses, 'Name', 'fc')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'output')
];

% --- Model 3: CNN + BiLSTM (Hibrit) ---
layersHybrid = [
    sequenceInputLayer(numChannels, 'Normalization', 'zscore', 'MinLength', 128, 'Name', 'input')
    convolution1dLayer(3, 64, 'Padding', 'same', 'Name', 'conv1')
    batchNormalizationLayer('Name', 'bn1')
    reluLayer('Name', 'relu1')
    maxPooling1dLayer(2, 'Stride', 2, 'Name', 'pool1') % 128 -> 64 zaman adımı
    bilstmLayer(64, 'OutputMode', 'last', 'Name', 'bilstm1')
    dropoutLayer(0.3, 'Name', 'drop1')
    fullyConnectedLayer(numClasses, 'Name', 'fc')
    softmaxLayer('Name', 'softmax')
    classificationLayer('Name', 'output')
];

dlModels = {
    'DL: 1D-CNN',       layersCNN;
    'DL: BiLSTM',       layersBiLSTM;
    'DL: CNN-BiLSTM',   layersHybrid;
};

for i = 1:size(dlModels, 1)
    name   = dlModels{i, 1};
    layers = dlModels{i, 2};
    fprintf('[DL %d/%d] %s eğitiliyor (25 epoch)...', i, size(dlModels, 1), name);
    
    tTrainStart = tic;
    net = trainNetwork(X_train_dl, y_train, layers, dlOptions);
    tTrain = toc(tTrainStart);
    
    tTestStart = tic;
    y_pred = classify(net, X_test_dl, 'MiniBatchSize', 64);
    tTest = toc(tTestStart);
    
    [acc, f1] = computeMetrics(y_test, y_pred);
    fprintf(' Doğruluk: %.2f%% | Macro-F1: %.2f%% | Eğitim: %.2f sn\n', acc, f1, tTrain);
    
    results(end+1) = struct('Name', name, 'Type', "DL", 'Input', "Ham Sinyal (9x128)", ...
                            'Accuracy', acc, 'MacroF1', f1, ...
                            'TrainTime', tTrain, 'TestTime', tTest, 'Preds', y_pred);
end

%% ========================================================================
%  BÖLÜM C: KARŞILAŞTIRMA TABLOSU VE GRAFİKLER
%  ========================================================================
resTable = table( ...
    string({results.Name})', ...
    string({results.Type})', ...
    string({results.Input})', ...
    [results.Accuracy]', ...
    [results.MacroF1]', ...
    [results.TrainTime]', ...
    [results.TestTime]', ...
    'VariableNames', {'Model', 'Kategori', 'Girdi', 'Test_Accuracy_Pct', 'Macro_F1_Pct', 'Egitim_Suresi_sn', 'Test_Suresi_sn'});

resTable = sortrows(resTable, 'Test_Accuracy_Pct', 'descend');

fprintf('\n==================== ML vs DL KARŞILAŞTIRMA TABLOSU ====================\n');
disp(resTable);

% 1. Grafik: Tüm Modellerin Doğruluk Karşılaştırması (ML: Mavi, DL: Turuncu)
figure('Name', 'ML vs DL Doğruluk Karşılaştırması', 'Position', [80, 100, 950, 480]);
cats = categorical(resTable.Model, resTable.Model);
b = bar(cats, resTable.Test_Accuracy_Pct);
b.FaceColor = 'flat';

for k = 1:height(resTable)
    if resTable.Kategori(k) == "DL"
        b.CData(k, :) = [0.85, 0.33, 0.10]; % DL için turuncu
    else
        b.CData(k, :) = [0.00, 0.45, 0.74]; % ML için mavi
    end
end

ylabel('Test Doğruluğu (%)');
title('UCI HAR: Klasik ML (Mavi) vs. Deep Learning (Turuncu) Test Doğruluğu');
ylim([min(resTable.Test_Accuracy_Pct) - 5, 101]);
grid on;

% Bar üzerine değer yazdırma
xtips = b.XEndPoints;
ytips = b.YEndPoints;
labels = string(round(resTable.Test_Accuracy_Pct, 2)) + "%";
text(xtips, ytips, labels, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontWeight', 'bold');

% 2. Grafik: En İyi ML Modeli vs En İyi DL Modeli Confusion Matrix
mlIdxList = find(string({results.Type}) == "ML");
dlIdxList = find(string({results.Type}) == "DL");

[~, bestMlRel] = max([results(mlIdxList).Accuracy]);
[~, bestDlRel] = max([results(dlIdxList).Accuracy]);

bestMlIdx = mlIdxList(bestMlRel);
bestDlIdx = dlIdxList(bestDlRel);

figure('Name', 'En İyi ML vs En İyi DL Confusion Matrix', 'Position', [100, 120, 1300, 550]);
tiledlayout(1, 2, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile;
cm1 = confusionchart(y_test, results(bestMlIdx).Preds);
cm1.Title = sprintf('En İyi ML: %s (%.2f%%)', results(bestMlIdx).Name, results(bestMlIdx).Accuracy);
cm1.RowSummary = 'row-normalized';

nexttile;
cm2 = confusionchart(y_test, results(bestDlIdx).Preds);
cm2.Title = sprintf('En İyi DL: %s (%.2f%%)', results(bestDlIdx).Name, results(bestDlIdx).Accuracy);
cm2.RowSummary = 'row-normalized';

%% ======================== YARDIMCI FONKSİYONLAR =========================
function seqCell = loadInertialSignals(folderPath, splitName)
    % 9 ham sinyal dosyasını okuyup [N x 1] hücre dizisine (her hücre 9 x 128) çevirir
    signalPrefixes = {
        'body_acc_x_',  'body_acc_y_',  'body_acc_z_', ...
        'body_gyro_x_', 'body_gyro_y_', 'body_gyro_z_', ...
        'total_acc_x_', 'total_acc_y_', 'total_acc_z_'
    };
    
    firstMat = readmatrix(fullfile(folderPath, [signalPrefixes{1} splitName '.txt']));
    [numSamples, seqLen] = size(firstMat);
    data3D = zeros(9, seqLen, numSamples, 'single');
    data3D(1, :, :) = single(firstMat');
    
    for ch = 2:9
        mat = readmatrix(fullfile(folderPath, [signalPrefixes{ch} splitName '.txt']));
        data3D(ch, :, :) = single(mat');
    end
    
    seqCell = cell(numSamples, 1);
    for n = 1:numSamples
        seqCell{n} = data3D(:, :, n);
    end
end

function [acc, macroF1] = computeMetrics(y_true, y_pred)
    acc = mean(y_pred == y_true) * 100;
    C = confusionmat(y_true, y_pred);
    tp = diag(C);
    fp = sum(C, 1)' - tp;
    fn = sum(C, 2) - tp;
    precision = tp ./ max(tp + fp, 1);
    recall    = tp ./ max(tp + fn, 1);
    f1_class  = 2 .* (precision .* recall) ./ max(precision + recall, eps);
    macroF1   = mean(f1_class) * 100;
end