%% UCI HAR: Yönelimden Bağımsız LDA vs. 1D-CNN ile imu_log2.mat Testi
clear; clc; close all;
rng(42);

%% 1. Dosya Yolları ve Ayarlar
extractDir = "C:\Users\halit\Desktop\myz_human_motion\UCI_HAR_Extracted";
sensorFile = 'walking_downstairs.mat';                 % Test edilecek telefon kaydı
modelCache = 'trained_lda_1dcnn_invariant.mat'; % Eğitilmiş modellerin kaydedileceği dosya
trimSec    = 2.0;                            % Baştan/sondan kırpılacak yerleştirme süresi (sn)
fs         = 50;                             % UCI HAR örnekleme frekansı (50 Hz)

if ~exist(sensorFile, 'file')
    error('"%s" bulunamadı! Dosyayı Current Folder içine koyun veya tam yolunu yazın.', sensorFile);
end

%% 2. Modelleri Yükle veya İlk Çalıştırmada Eğit (LDA + 1D-CNN)
if exist(modelCache, 'file')
    fprintf('1) Önceden eğitilmiş LDA ve 1D-CNN modelleri "%s" dosyasından yükleniyor...\n', modelCache);
    load(modelCache, 'mdlLDA', 'netCNN', 'mu', 'sigma', 'accLDA', 'accCNN', 'activityNames', 'refStats');
    fprintf('>> Yükleme tamamlandı | UCI HAR Test Doğruluğu -> LDA: %.2f%% | 1D-CNN: %.2f%%\n\n', accLDA, accCNN);
else
    trainFileInfo = dir(fullfile(extractDir, '**', 'X_train.txt'));
    if isempty(trainFileInfo)
        error('UCI HAR veri seti bulunamadı! extractDir yolunu kontrol edin.');
    end
    datasetRoot = fileparts(trainFileInfo(1).folder);

    fprintf('1) UCI HAR ham sinyalleri yükleniyor...\n');
    fid = fopen(fullfile(datasetRoot, 'activity_labels.txt'), 'r');
    labelData = textscan(fid, '%d %s');
    fclose(fid);
    activityNames = labelData{2};
    numClasses = numel(activityNames);

    y_train = categorical(readmatrix(fullfile(datasetRoot, 'train', 'y_train.txt')), 1:numClasses, activityNames);
    y_test  = categorical(readmatrix(fullfile(datasetRoot, 'test',  'y_test.txt')),  1:numClasses, activityNames);

    X_train_raw = loadInertialSignals3D(fullfile(datasetRoot, 'train', 'Inertial Signals'), 'train');
    X_test_raw  = loadInertialSignals3D(fullfile(datasetRoot, 'test',  'Inertial Signals'), 'test');

    % Referans genlik istatistiklerini sakla (bel konumu teşhisi için)
    uciBAccMag = squeeze(mean(sqrt(sum(X_train_raw(1:3,:,:).^2, 1)), 2));
    uciGyroMag = squeeze(mean(sqrt(sum(X_train_raw(4:6,:,:).^2, 1)), 2));
    refStats.walkAcc = mean(uciBAccMag(y_train == 'WALKING'));
    refStats.walkGyr = mean(uciGyroMag(y_train == 'WALKING'));
    refStats.downAcc = mean(uciBAccMag(y_train == 'WALKING_DOWNSTAIRS'));
    refStats.downGyr = mean(uciGyroMag(y_train == 'WALKING_DOWNSTAIRS'));

    % 5 kanallı yönelimden bağımsız zaman serilerine dönüştür [5 x 128 x N]
    fprintf('2) 5 kanallı yönelimden bağımsız zaman serileri oluşturuluyor...\n');
    [X_train_inv3D, X_train_dl] = toInvariantSignals(X_train_raw);
    [X_test_inv3D,  X_test_dl]  = toInvariantSignals(X_test_raw);

    % --- MODEL A: DÜZENLİLEŞTİRİLMİŞ LDA (37 Özellik) ---
    fprintf('3) LDA için 37 özellik çıkarılıyor ve model eğitiliyor...\n');
    X_train_feat = extractRobustFeatureMatrix(X_train_inv3D, fs);
    X_test_feat  = extractRobustFeatureMatrix(X_test_inv3D,  fs);

    mu    = mean(X_train_feat, 1);
    sigma = std(X_train_feat, 0, 1);
    sigma(sigma < 1e-8) = 1;

    X_train_norm = (X_train_feat - mu) ./ sigma;
    X_test_norm  = (X_test_feat  - mu) ./ sigma;

    mdlLDA = fitcdiscr(X_train_norm, y_train, 'DiscrimType', 'linear', 'Gamma', 0.15);
    accLDA = mean(predict(mdlLDA, X_test_norm) == y_test) * 100;
    fprintf('   -> LDA eğitildi | UCI HAR Test Doğruluğu: %.2f%%\n', accLDA);

    % --- MODEL B: 1D-CNN (5 x 128 Yönelimden Bağımsız Zaman Serisi) ---
    fprintf('4) 1D-CNN eğitiliyor (20 epoch, CPU''da ~2-3 dk sürebilir)...\n');
    layersCNN = [
        sequenceInputLayer(5, 'Normalization', 'zscore', 'MinLength', 128, 'Name', 'input')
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

    dlOptions = trainingOptions('adam', ...
        'MaxEpochs', 20, ...
        'MiniBatchSize', 64, ...
        'InitialLearnRate', 1e-3, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropPeriod', 12, ...
        'LearnRateDropFactor', 0.2, ...
        'Shuffle', 'every-epoch', ...
        'ExecutionEnvironment', 'auto', ...
        'Plots', 'none', ...
        'Verbose', false);

    t0 = tic;
    netCNN = trainNetwork(X_train_dl, y_train, layersCNN, dlOptions);
    tTrainCNN = toc(t0);

    y_test_cnn = classify(netCNN, X_test_dl, 'MiniBatchSize', 64);
    accCNN = mean(y_test_cnn == y_test) * 100;
    fprintf('   -> 1D-CNN eğitildi (%.1f sn) | UCI HAR Test Doğruluğu: %.2f%%\n', tTrainCNN, accCNN);

    save(modelCache, 'mdlLDA', 'netCNN', 'mu', 'sigma', 'accLDA', 'accCNN', 'activityNames', 'refStats');
    fprintf('   -> Modeller sonraki hızlı testler için "%s" dosyasına kaydedildi.\n\n', modelCache);
end

%% 3. imu_log2.mat Okuma, 50 Hz Eşitleme ve UCI HAR Uyumlu Filtreleme
fprintf('5) "%s" okunuyor ve ön işleniyor...\n', sensorFile);
S = load(sensorFile);

if ~isfield(S, 'Acceleration') || ~isfield(S, 'AngularVelocity')
    error('"%s" içinde hem Acceleration hem de AngularVelocity bulunmalıdır!', sensorFile);
end

accTT  = S.Acceleration(:, {'X','Y','Z'});
gyroTT = S.AngularVelocity(:, {'X','Y','Z'});

[~, ia] = unique(accTT.Timestamp, 'stable');  accTT  = accTT(ia, :);
[~, ig] = unique(gyroTT.Timestamp, 'stable'); gyroTT = gyroTT(ig, :);

accTT.Properties.VariableNames  = {'ax','ay','az'};
gyroTT.Properties.VariableNames = {'gx','gy','gz'};

tStart   = max(accTT.Timestamp(1), gyroTT.Timestamp(1));
tEnd     = min(accTT.Timestamp(end), gyroTT.Timestamp(end));
totalDur = seconds(tEnd - tStart);

if totalDur < 3.0
    error('Kayıt süresi çok kısa (%.2f sn). En az 3 saniyelik kayıt gereklidir.', totalDur);
end

tGrid  = (tStart : seconds(1/fs) : tEnd)';
syncTT = rmmissing(synchronize(accTT, gyroTT, tGrid, 'linear'));

total_acc = [syncTT.ax, syncTT.ay, syncTT.az] / 9.80665; % m/s^2 -> g
body_gyro = [syncTT.gx, syncTT.gy, syncTT.gz];           % rad/s

% UCI HAR standardı: 3. derece medyan filtre + 20 Hz LPF + 0.3 Hz yerçekimi ayrıştırma
total_acc = movmedian(total_acc, 3, 1);
body_gyro = movmedian(body_gyro, 3, 1);

if exist('butter', 'file')
    [b20, a20] = butter(3, 20 / (fs/2), 'low');
    total_acc = filtfilt(b20, a20, total_acc);
    body_gyro = filtfilt(b20, a20, body_gyro);

    [b03, a03] = butter(3, 0.3 / (fs/2), 'low');
    gravity = filtfilt(b03, a03, total_acc);
else
    gravity = movmean(total_acc, round(fs * 2.5));
end
body_acc = total_acc - gravity;

% Baş/son yerleştirme ve filtre kenar geçişlerini kırpma
winLen = 128;
step   = 64;
trimSamples = round(trimSec * fs);

if size(body_acc, 1) > (2 * trimSamples + 2 * winLen)
    keepIdx   = (trimSamples + 1) : (size(body_acc, 1) - trimSamples);
    body_acc  = body_acc(keepIdx, :);
    body_gyro = body_gyro(keepIdx, :);
    total_acc = total_acc(keepIdx, :);
    usedTrim  = trimSec;
    fprintf('   Kayıt süresi: %.1f sn | Baştan ve sondan %.1f sn kırpıldı.\n', totalDur, trimSec);
else
    usedTrim = 0;
    fprintf('   Kayıt süresi: %.1f sn | Kırpma uygulanmadı.\n', totalDur);
end

% Bel Konumu ve Sinyal Genliği Teşhisi
meanGrav = mean(total_acc, 1);
fprintf('\n--- Sinyal Genliği Karşılaştırması ---\n');
fprintf('Ortalama Yerçekimi (%s): [X=%.2f, Y=%.2f, Z=%.2f] g (Norm: %.2f g)\n', ...
    sensorFile, meanGrav(1), meanGrav(2), meanGrav(3), norm(meanGrav));
fprintf('UCI HAR WALKING            -> Ort. |body_acc|: %.3f g | Ort. |gyro|: %.3f rad/s\n', ...
    refStats.walkAcc, refStats.walkGyr);
fprintf('UCI HAR WALKING_DOWNSTAIRS -> Ort. |body_acc|: %.3f g | Ort. |gyro|: %.3f rad/s\n', ...
    refStats.downAcc, refStats.downGyr);
fprintf('Sizin Kaydınız (%s)  -> Ort. |body_acc|: %.3f g | Ort. |gyro|: %.3f rad/s\n', ...
    sensorFile, mean(sqrt(sum(body_acc.^2, 2))), mean(sqrt(sum(body_gyro.^2, 2))));

%% 4. 128 Örneklik (%50 Örtüşmeli) Pencerelere Bölme ve İki Model ile Tahmin
data9ch  = [body_acc, body_gyro, total_acc]'; % [9 x N]
N        = size(data9ch, 2);
startIdx = 1 : step : (N - winLen + 1);
numWin   = numel(startIdx);

X_mobile_raw = zeros(9, winLen, numWin);
winTimes     = zeros(numWin, 1);

for w = 1:numWin
    idx = startIdx(w) : (startIdx(w) + winLen - 1);
    X_mobile_raw(:, :, w) = data9ch(:, idx);
    winTimes(w) = (startIdx(w) + winLen/2 - 1) / fs + usedTrim;
end

% 5 kanallı yönelimden bağımsız yapıya dönüştür
[X_mobile_inv3D, X_mobile_dl] = toInvariantSignals(X_mobile_raw);

% LDA Tahmini
X_mobile_feat = extractRobustFeatureMatrix(X_mobile_inv3D, fs);
X_mobile_norm = (X_mobile_feat - mu) ./ sigma;
X_mobile_clip = max(min(X_mobile_norm, 3.5), -3.5);
[y_pred_lda, scores_lda] = predict(mdlLDA, X_mobile_clip);
conf_lda = max(scores_lda, [], 2) * 100;

% 1D-CNN Tahmini
[y_pred_cnn, scores_cnn] = classify(netCNN, X_mobile_dl);
conf_cnn = max(scores_cnn, [], 2) * 100;

%% 5. Karşılaştırmalı Sonuç Tablosu ve Grafikler
fprintf('\n================ %s: LDA vs 1D-CNN TAHMİNLERİ (%d Pencere) ================\n', sensorFile, numWin);
fprintf('%-12s | %-20s (%6s) | %-20s (%6s)\n', 'Zaman (sn)', 'ML: Regularized LDA', 'Güven', 'DL: 1D-CNN', 'Güven');
fprintf('%s\n', repmat('-', 1, 78));
for w = 1:numWin
    fprintf('t = %5.2f sn | %-20s (%5.1f%%) | %-20s (%5.1f%%)\n', ...
        winTimes(w), string(y_pred_lda(w)), conf_lda(w), string(y_pred_cnn(w)), conf_cnn(w));
end

[catsL, ~, icL] = unique(y_pred_lda); cntL = accumarray(icL, 1); [maxL, dL] = max(cntL);
[catsC, ~, icC] = unique(y_pred_cnn); cntC = accumarray(icC, 1); [maxC, dC] = max(cntC);
agreeRate = mean(y_pred_lda == y_pred_cnn) * 100;

fprintf('\n>> Baskın Aktivite | LDA: %s (%d/%d) | 1D-CNN: %s (%d/%d)\n', ...
    string(catsL(dL)), maxL, numWin, string(catsC(dC)), maxC, numWin);
fprintf('>> İki Model Arasındaki Uyum Oranı: %.1f%%\n', agreeRate);

tSec = (0:N-1) / fs + usedTrim;
figure('Name', sprintf('%s - LDA vs 1D-CNN Aktivite Tahmini', sensorFile), 'Position', [80, 60, 1050, 760]);

subplot(4,1,1);
plot(tSec, sqrt(sum(body_acc.^2, 2)), 'LineWidth', 1.1);
title(sprintf('%s - Filtrelenmiş Vücut İvmesi 3B Büyüklüğü (g)', sensorFile), 'Interpreter', 'none');
ylabel('g'); grid on;

subplot(4,1,2);
plot(tSec, sqrt(sum(body_gyro.^2, 2)), 'LineWidth', 1.1, 'Color', [0.85 0.33 0.10]);
title('Filtrelenmiş Jiroskop 3B Büyüklüğü (rad/s)'); ylabel('rad/s'); grid on;

subplot(4,1,3);
plot(winTimes, y_pred_lda, '-o', 'LineWidth', 1.8, 'Color', [0.00 0.45 0.74], 'MarkerFaceColor', [0.00 0.45 0.74]);
title(sprintf('ML: Düzenlileştirilmiş LDA Tahminleri (Baskın: %s)', string(catsL(dL))), 'Interpreter', 'none');
ylabel('Aktivite'); set(gca, 'TickLabelInterpreter', 'none'); grid on;

subplot(4,1,4);
plot(winTimes, y_pred_cnn, '-s', 'LineWidth', 1.8, 'Color', [0.85 0.33 0.10], 'MarkerFaceColor', [0.85 0.33 0.10]);
title(sprintf('DL: 1D-CNN Tahminleri (Baskın: %s)', string(catsC(dC))), 'Interpreter', 'none');
xlabel('Zaman (saniye)'); ylabel('Aktivite'); set(gca, 'TickLabelInterpreter', 'none'); grid on;

%% ======================== YARDIMCI FONKSİYONLAR =========================
function data3D = loadInertialSignals3D(folderPath, splitName)
    signalPrefixes = {
        'body_acc_x_',  'body_acc_y_',  'body_acc_z_', ...
        'body_gyro_x_', 'body_gyro_y_', 'body_gyro_z_', ...
        'total_acc_x_', 'total_acc_y_', 'total_acc_z_'
    };
    firstMat = readmatrix(fullfile(folderPath, [signalPrefixes{1} splitName '.txt']));
    [numSamples, seqLen] = size(firstMat);
    data3D = zeros(9, seqLen, numSamples);
    data3D(1, :, :) = firstMat';
    for ch = 2:9
        mat = readmatrix(fullfile(folderPath, [signalPrefixes{ch} splitName '.txt']));
        data3D(ch, :, :) = mat';
    end
end

function [inv3D, seqCell] = toInvariantSignals(data3D)
    % [9 x 128 x N] ham veriyi [5 x 128 x N] yönelimden bağımsız sinyallere çevirir
    [~, seqLen, numSamples] = size(data3D);
    inv3D   = zeros(5, seqLen, numSamples);
    seqCell = cell(numSamples, 1);

    for n = 1:numSamples
        W    = data3D(:, :, n);
        bAcc = W(1:3, :);
        gyro = W(4:6, :);
        tAcc = W(7:9, :);

        mag_bAcc = sqrt(sum(bAcc.^2, 1));
        mag_gyro = sqrt(sum(gyro.^2, 1));

        gVec  = mean(tAcc, 2);
        gNorm = norm(gVec);
        if gNorm < 1e-6, gUnit = [1; 0; 0]; else, gUnit = gVec / gNorm; end

        a_vert  = gUnit' * bAcc;
        a_horiz = sqrt(sum((bAcc - gUnit * a_vert).^2, 1));
        g_vert  = gUnit' * gyro;

        channels = [mag_bAcc; mag_gyro; a_vert; a_horiz; g_vert];
        inv3D(:, :, n) = channels;
        seqCell{n}     = single(channels);
    end
end

function F = extractRobustFeatureMatrix(inv3D, fs)
    numSamples = size(inv3D, 3);
    firstFeat  = extractSingleRobustWindow(inv3D(:, :, 1), fs);
    F = zeros(numSamples, numel(firstFeat));
    F(1, :) = firstFeat;
    for n = 2:numSamples
        F(n, :) = extractSingleRobustWindow(inv3D(:, :, n), fs);
    end
end

function feat = extractSingleRobustWindow(channels, fs)
    % channels: [5 x 128] -> [mag_bAcc; mag_gyro; a_vert; a_horiz; g_vert]
    N = size(channels, 2);
    freqs    = (0 : floor(N/2)) * (fs / N);
    lowBand  = (freqs >= 0.5) & (freqs <= 3.0);
    highBand = (freqs > 3.0)  & (freqs <= 15.0);

    feat = zeros(1, 37);
    idx  = 1;

    for ch = 1:5
        x  = channels(ch, :);
        dx = diff(x);
        xs = sort(x);

        f_std  = log1p(std(x));
        f_abs  = log1p(mean(abs(x)));
        f_iqr  = log1p(xs(round(0.75*N)) - xs(round(0.25*N)));
        f_jerk = log1p(mean(abs(dx)));

        Y = abs(fft(x - mean(x)));
        P = Y(1 : floor(N/2)+1);
        P_noDC = P(2:end);
        f_noDC = freqs(2:end);
        totalPow = sum(P_noDC.^2) + 1e-12;

        [~, maxPos] = max(P_noDC);
        f_domF     = f_noDC(maxPos);
        f_lowRatio = sum(P(lowBand).^2)  / totalPow;
        f_hiRatio  = sum(P(highBand).^2) / totalPow;

        feat(idx:idx+6) = [f_std, f_abs, f_iqr, f_jerk, f_domF, f_lowRatio, f_hiRatio];
        idx = idx + 7;
    end

    feat(36) = log1p(std(channels(3,:)) / (std(channels(4,:)) + 1e-4));
    feat(37) = log1p(mean(channels(1,:)) / (mean(channels(2,:)) + 0.05));
end