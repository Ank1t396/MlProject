% BUILD_JITTER_FEATURES  Set 2 test features with the R position shifted.
% Only the waveform window and baseline move. RR values, labels and rows are
% those of features_set2.mat. Writes only features_set2_jitter.mat.
% Edge rule: an index before sample 1 or after the last sample is replaced by
% the first or last sample (edge value held), so no row is dropped.
% No local functions, so eval(fileread(...)) also works. No random numbers.

clear; clc;
addpath(genpath('src'));
featDir = fullfile('results', 'mlp_hw', 'features');
tmp = load(fullfile(featDir, 'features_set2.mat'), 'F');
F = tmp.F;

shifts = [-5 -3 -2 -1 1 2 3 5];
all_s  = [0 shifts];                 % shift 0 is only for the self-test
n = numel(F.rtest);
X = repmat({F.Xtest}, 1, numel(all_s));   % RR columns 1:2 stay as they are
nHeld = zeros(1, numel(all_s));

recs = unique(F.ptest, 'stable');
for k = 1:numel(recs)
    rows = find(F.ptest == recs(k));
    rec = load_record(sprintf('%d', recs(k)), fullfile('data', 'raw'));
    x = rec.signal(:, strcmpi(strtrim(rec.lead_names), 'MLII'));
    len = numel(x);
    for m = 1:numel(all_s)
        r = F.rtest(rows) + all_s(m);
        wIdx = r + (-30:30);
        bIdx = r + (-90:-75);
        nHeld(m) = nHeld(m) + sum(any([wIdx bIdx] < 1 | [wIdx bIdx] > len, 2));
        wIdx = min(max(wIdx, 1), len);
        bIdx = min(max(bIdx, 1), len);
        W = reshape(x(wIdx), size(wIdx));
        B = reshape(x(bIdx), size(bIdx));
        X{m}(rows, 3:63) = single(W - mean(B, 2));
    end
    fprintf('record %d done (%d of %d)\n', recs(k), k, numel(recs));
end

same0 = isequal(X{1}, F.Xtest);
maxd0 = max(abs(X{1}(:) - F.Xtest(:)));

J = struct();
J.shifts = shifts;
J.X = X(2:end);
J.ytest = F.ytest;
J.ptest = F.ptest;
save(fullfile(featDir, 'features_set2_jitter.mat'), 'J');

words = {'FAIL', 'PASS'};
okRows = numel(J.X) == numel(shifts) && ...
    all(cellfun(@(A) isequal(size(A), [49668 63]), J.X));
okNaN  = all(cellfun(@(A) all(isfinite(A(:))), J.X));
okRR   = all(cellfun(@(A) isequal(A(:, 1:2), F.Xtest(:, 1:2)), J.X));

fprintf('\nPASTE FROM HERE\n');
fprintf('build_jitter_features: DS2, %d rows\n', n);
fprintf('%s  shift 0 equals features_set2 exactly (max diff %g)\n', words{same0+1}, maxd0);
fprintf('%s  %d matrices, each 49668 x 63\n', words{okRows+1}, numel(J.X));
fprintf('%s  no NaN or Inf\n', words{okNaN+1});
fprintf('%s  RR columns unchanged\n', words{okRR+1});
for m = 2:numel(all_s)
    fprintf('shift %+d: rows using a held edge sample %d, rows changed %d\n', ...
        all_s(m), nHeld(m), sum(any(X{m} ~= F.Xtest, 2)));
end
fprintf('PASTE TO HERE\n');
