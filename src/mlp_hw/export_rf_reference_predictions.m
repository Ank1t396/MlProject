% EXPORT_RF_REFERENCE_PREDICTIONS  Retrain the existing two forests on the
% 184 features and save per-beat DS2 predictions. Same training calls as
% run_integration.m (rng(seed), then TreeBagger). Does not call it.
% Writes ONLY to results/mlp_hw/reference/. A finished model is skipped.
% No local functions, so it can also be run with eval(fileread(...)).

clear; clc;
addpath(genpath('src'));

outDir = fullfile('results', 'mlp_hw', 'reference');
if ~isfolder(outDir), mkdir(outDir); end

tmp = load(fullfile('results', 'mlp_hw', 'features', 'features_set1.mat'), 'F');
F = tmp.F;

[ds1, ds2] = load_split();
tr = build_dataset_variant(ds1, @denoise_none, 'groundtruth', struct());
te = build_dataset_variant(ds2, @denoise_none, 'groundtruth', struct());
assert(isequal(single(tr.X), F.Xtrain) && isequal(single(te.X), F.Xtest), ...
    'Data differs from features_set1.mat');

classes = 'NSVFQ';
Ytr = cellstr(tr.y(:));              % Q rows stay in, as in run_integration
[~, ti] = ismember(te.y(:), classes);
assert(isequal(uint8(ti), F.ytest), 'Test labels differ from features_set1.mat');

name  = {'rf_baseline', 'rf_tuned'};
prior = {'Empirical', 'Uniform'};
leaf  = [1 5];
refAcc = [92.49 88.78];  refF1 = [0.457 0.467];
refS   = [2.4 8.3];      refV  = [0.794 0.791];
seeds = 1:3;

for m = 1:2
    file = fullfile(outDir, [name{m} '.mat']);
    if isfile(file)
        fprintf('%s already saved, skipping\n', name{m});
        continue
    end
    R = struct();
    R.pred  = zeros(numel(ti), numel(seeds), 'uint8');
    R.ytest = F.ytest;
    R.ptest = F.ptest;
    for sd = seeds
        fprintf('%s seed %d: training ...\n', name{m}, sd);
        rng(sd);
        mdl = TreeBagger(100, tr.X, Ytr, 'Prior', prior{m}, 'MinLeafSize', leaf(m));
        pred = char(predict(mdl, te.X));
        clear mdl
        [~, pj] = ismember(pred, classes);
        R.pred(:, sd) = uint8(pj);
    end
    save(file, 'R');
end

fprintf('\nPASTE FROM HERE\n');
fprintf('Forest reference, seeds 1 to 3, means (Q rows included, as before)\n');
for m = 1:2
    tmp = load(fullfile(outDir, [name{m} '.mat']), 'R');
    R = tmp.R;
    acc = zeros(1, 3);  f1 = zeros(1, 3);  sens = zeros(1, 3);
    v = zeros(1, 3);    noq = zeros(1, 3);
    for sd = seeds
        for pass = 1:2
            keep = true(size(R.ytest));
            if pass == 2, keep = R.ytest ~= 5; end
            cm = accumarray([double(R.ytest(keep)) double(R.pred(keep, sd))], 1, [5 5]);
            f = 2 * diag(cm) ./ (sum(cm, 2) + sum(cm, 1)');
            f(isnan(f)) = 0;
            if pass == 1
                acc(sd) = 100 * trace(cm) / sum(cm(:));
                f1(sd) = mean(f(1:4));
                sens(sd) = 100 * cm(2, 2) / sum(cm(2, :));
                v(sd) = f(3);
            else
                noq(sd) = mean(f(1:4));
            end
        end
    end
    fprintf('%s: rows %d x %d\n', name{m}, size(R.pred, 1), size(R.pred, 2));
    fprintf('  accuracy  %.2f (earlier %.2f)\n', mean(acc), refAcc(m));
    fprintf('  macro-F1  %.3f (earlier %.3f)\n', mean(f1), refF1(m));
    fprintf('  S sens    %.1f (earlier %.1f)\n', mean(sens), refS(m));
    fprintf('  V-F1      %.3f (earlier %.3f)\n', mean(v), refV(m));
    fprintf('  macro-F1 with Q rows left out: %.3f\n', mean(noq));
end
fprintf('PASTE TO HERE\n');
