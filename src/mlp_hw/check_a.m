% CHECK_FEATURE_SETS  Self-test for the three feature files. Writes nothing.
% Run from the project root:  check_feature_sets

clear; clc;
addpath(genpath('src'));
rng(1);

S = cell(1, 3);
for n = 1:3
    tmp = load(fullfile('results', 'mlp_hw', 'features', ...
        sprintf('features_set%d.mat', n)), 'F');
    S{n} = tmp.F;
end
[ds1, ds2] = load_split();

% existing pipelines, recomputed in memory
[oldTr, oldTe] = build_datasets();
opts = struct();
refTr = build_dataset_variant(ds1, @denoise_none, 'groundtruth', opts);
refTe = build_dataset_variant(ds2, @denoise_none, 'groundtruth', opts);

res = {};   % {name, pass, detail}

real1 = all(cellfun(@(F) strcmp(F.info.builtBy, 'build_feature_sets.m'), S));
res(end+1, :) = {'files are real (not mock)', real1, ''};

% (a) row and label counts
ok = true;
for n = 1:3
    F = S{n};
    ok = ok && size(F.Xtrain,1) == 50977 && size(F.Xtest,1) == 49668 ...
        && isequal(F.ytrain, toNum(oldTr.y)) && isequal(F.ytest, toNum(oldTe.y));
end
res(end+1, :) = {'(a) row counts and labels match existing', ok, ''};

% (b) no NaN / Inf
ok = all(cellfun(@(F) all(isfinite(F.Xtrain(:))) && all(isfinite(F.Xtest(:))), S));
res(end+1, :) = {'(b) no NaN or Inf', ok, ''};

% (c) split
pTr = unique(S{1}.ptrain);  pTe = unique(S{1}.ptest);
ok = isempty(intersect(pTr, pTe)) && isequal(pTr, sort(str2double(ds1))) ...
    && isequal(pTe, sort(str2double(ds2))) ...
    && isequal(S{1}.ptrain, str2double(oldTr.record_ids(oldTr.row_record(:)))) ...
    && isequal(S{1}.ptest,  str2double(oldTe.record_ids(oldTe.row_record(:))));
res(end+1, :) = {'(c) records disjoint and match split', ok, ''};

% (d) identical rows across sets
ok = true;
for f = {'ytrain','ytest','ptrain','ptest','rtrain','rtest'}
    ok = ok && isequal(S{1}.(f{1}), S{2}.(f{1})) && isequal(S{1}.(f{1}), S{3}.(f{1}));
end
res(end+1, :) = {'(d) y, p, r identical in all sets', ok, ''};

% (e) set 1 equals existing 184 features (compared as single)
d1 = max([maxdiff(S{1}.Xtrain, single(oldTr.X)), maxdiff(S{1}.Xtest, single(oldTe.X))]);
d2 = max([maxdiff(S{1}.Xtrain, single(refTr.X)), maxdiff(S{1}.Xtest, single(refTe.X))]);
res(end+1, :) = {'(e) set1 = build_datasets', d1 == 0, sprintf('max diff %g', d1)};
res(end+1, :) = {'(e) set1 = build_dataset_variant', d2 == 0, sprintf('max diff %g', d2)};

% (f) independent recomputation from the raw signal
beatSym = {'N','L','R','e','j','A','a','J','S','V','E','F','/','f','Q'};
for n = 1:3
    F = S{n};
    worst = 0;  worstName = '-';
    for part = {'train', 'test'}
        X = F.(['X' part{1}]);  p = F.(['p' part{1}]);  r = F.(['r' part{1}]);
        rows = randperm(numel(r), 5);
        for row = rows
            rec = load_record(sprintf('%d', p(row)), fullfile('data', 'raw'));
            x = rec.signal(:, strcmpi(strtrim(rec.lead_names), 'MLII'));
            a = rec.ann_samples(ismember(rec.ann_symbols, beatSym));
            i = find(a == r(row), 1);
            v = recompute(n, x, a, i);
            [d, j] = max(abs(double(X(row, :)) - v));
            if d > worst, worst = d; worstName = F.featNames{j}; end
        end
    end
    res(end+1, :) = {sprintf('(f) set%d recomputed, 10 random beats', n), ...
        worst < 1e-4, sprintf('max diff %g (%s)', worst, worstName)}; %#ok<SAGROW>
end

% (g) columns
want = [184 63 69];
ok = true;
for n = 1:3
    F = S{n};
    ok = ok && size(F.Xtrain,2) == want(n) && size(F.Xtest,2) == want(n) ...
        && numel(F.featNames) == want(n);
end
res(end+1, :) = {'(g) columns 184, 63, 69', ok, ''};

fprintf('\nPASTE FROM HERE\n');
words = {'FAIL', 'PASS'};
for k = 1:size(res, 1)
    fprintf('%s  %s  %s\n', words{res{k,2} + 1}, res{k,1}, res{k,3});
end
fprintf('TOTAL: %d of %d passed (seed 1)\n', sum([res{:,2}]), size(res,1));
fprintf('(h) training set: min / max / mean\n');
for n = 1:3
    F = S{n};
    show(sprintf('set%d timing', n), F.Xtrain(:, F.rrCols));
    show(sprintf('set%d waveform', n), F.Xtrain(:, F.morphCols));
    for j = F.extraCols
        show(sprintf('set%d %s', n, F.featNames{j}), F.Xtrain(:, j));
    end
end
fprintf('PASTE TO HERE\n');

%% ---------------------------------------------------------------
function y = toNum(c)
    [~, y] = ismember(c, 'NSVFQ');
    y = uint8(y);
end

function d = maxdiff(A, B)
    if ~isequal(size(A), size(B)), d = Inf; return; end
    d = double(max(abs(A(:) - B(:))));
end

function show(name, V)
    fprintf('  %-24s %10.4f %10.4f %10.4f\n', name, min(V(:)), max(V(:)), mean(V(:)));
end

function v = recompute(n, x, a, i)
% Written separately from the build script, sample by sample.
    r = a(i);
    prev = (a(i) - a(i-1)) / 360;
    if n == 1
        k = min(10, i-1);
        v = [prev, (a(i+1) - a(i)) / 360, (a(i) - a(i-k)) / (360*k)];
        for o = -90:90, v(end+1) = x(r+o); end %#ok<AGROW>
        return
    end
    k = min(8, i-1);
    base = 0;
    for o = -90:-75, base = base + x(r+o); end
    base = base / 16;
    w = zeros(1, 61);
    for o = -30:30, w(o+31) = x(r+o) - base; end
    v = [prev, (a(i) - a(i-k)) / (360*k), w];
    if n == 2, return; end

    amp = w(31);
    lo = w(31);  fall = Inf;  rise = -Inf;  area = 0;
    for j = 31:61, lo = min(lo, w(j)); end
    for j = 2:31,  rise = max(rise, w(j) - w(j-1)); end
    for j = 32:61, fall = min(fall, w(j) - w(j-1)); end
    for j = 1:61,  area = area + abs(w(j)); end
    width = 0;
    if amp > 0
        L = 31;  while L > 1  && w(L-1) >= amp/2, L = L - 1; end
        R = 31;  while R < 61 && w(R+1) >= amp/2, R = R + 1; end
        width = R - L + 1;
    end
    v = [v, amp, lo, rise, fall, area, width];
end
