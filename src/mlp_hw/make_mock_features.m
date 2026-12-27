% MAKE_MOCK_FEATURES  Creates small FAKE feature files in the CONTRACT format,
% only to test the MLP code. The numbers mean nothing about real ECG.
% Writes only to results/mlp_hw/mock_features/.

seed = 1;
rng(seed);

root = fileparts(fileparts(fileparts(mfilename('fullpath'))));   % src/mlp_hw -> repo root
out_dir = fullfile(root, 'results', 'mlp_hw', 'mock_features');
if ~isfolder(out_dir), mkdir(out_dir); end

counts     = [200 10 20 6 2];      % beats per mock patient: N S V F Q
train_recs = 901:904;              % mock record numbers, not MIT-BIH records
test_recs  = 905:908;

[Wtr, RRtr, ytr, ptr, rtr] = make_split(train_recs, counts);
[Wte, RRte, yte, pte, rte] = make_split(test_recs, counts);

for s = 1:3
    [Xtr, names, rrCols, morphCols, extraCols] = make_set(s, Wtr, RRtr);
    Xte = make_set(s, Wte, RRte);

    F = struct();
    F.Xtrain = single(Xtr); F.ytrain = uint8(ytr); F.ptrain = ptr; F.rtrain = rtr;
    F.Xtest  = single(Xte); F.ytest  = uint8(yte); F.ptest  = pte; F.rtest  = rte;
    F.featNames = names; F.rrCols = rrCols; F.morphCols = morphCols; F.extraCols = extraCols;

    info = struct();
    info.setName = sprintf('set%d', s);
    info.fs = 360;
    info.peakSource = 'groundtruth';
    info.denoise = 'none';
    if s == 1
        info.windowOffsets = [-90 90];
        info.baselineOffsets = [];
    else
        info.windowOffsets = [-30 30];
        info.baselineOffsets = [-90 -75];
    end
    info.rrDefinition = 'MOCK random RR values';
    info.builtBy = 'make_mock_features.m';
    info.builtOn = datestr(now, 'yyyy-mm-dd HH:MM'); %#ok<TNOW1,DATST>
    F.info = info;

    save(fullfile(out_dir, sprintf('features_set%d.mat', s)), 'F');
    fprintf('set%d saved: train %d x %d, test %d x %d\n', s, size(Xtr), size(Xte));
end

fprintf('\nPASTE FROM HERE\n');
fprintf('make_mock_features done, seed %d\n', seed);
fprintf('folder: %s\n', out_dir);
for s = 1:3
    L = load(fullfile(out_dir, sprintf('features_set%d.mat', s)));
    fprintf('set%d: Xtrain %d x %d | Xtest %d x %d | train labels 1..5: %s\n', s, ...
        size(L.F.Xtrain), size(L.F.Xtest), ...
        mat2str(accumarray(double(L.F.ytrain), 1, [5 1])'));
end
fprintf('PASTE TO HERE\n');

%% ---------------- local functions ----------------
function [W, RR, y, p, r] = make_split(recs, counts)
% W = fake 181-sample windows (offsets -90..90), RR = [prev next avg10 avg8]
    t = -90:90;
    amp   = [1.0 0.8 0.7 1.4 0.9];     % fake R height per class
    width = [6   6   14  10  8];       % fake QRS width per class
    rrf   = [1.0 0.7 0.6 0.9 1.0];     % fake early-beat factor per class
    W = []; RR = []; y = []; p = []; r = [];
    for rec = recs
        lab = repelem(1:5, counts)';
        lab = lab(randperm(numel(lab)));
        n = numel(lab);
        offset = 0.2 * randn;          % patient baseline shift
        Wi = zeros(n, 181);
        for k = 1:n
            c = lab(k);
            Wi(k, :) = offset + amp(c) * (1 + 0.1 * randn) * exp(-0.5 * (t / width(c)).^2) ...
                       + 0.05 * randn(1, 181);
        end
        base = 280 + 20 * randn;
        prev = base * rrf(lab)' .* (1 + 0.05 * randn(n, 1));
        next = base * (1 + 0.05 * randn(n, 1));
        a10  = base * (1 + 0.02 * randn(n, 1));
        a8   = base * (1 + 0.02 * randn(n, 1));
        W  = [W; Wi];                       %#ok<AGROW>
        RR = [RR; prev next a10 a8];        %#ok<AGROW>
        y  = [y; lab];                      %#ok<AGROW>
        p  = [p; repmat(rec, n, 1)];        %#ok<AGROW>
        r  = [r; (1:n)' * 300];             %#ok<AGROW>
    end
end

function [X, names, rrCols, morphCols, extraCols] = make_set(s, W, RR)
    c0 = 91;                                     % column of the R sample in W
    if s == 1
        X = [RR(:, 1:3), W];
        names = [{'RR_prev', 'RR_next', 'RR_local_avg'}, offset_names(-90:90)];
        rrCols = 1:3; morphCols = 4:184; extraCols = [];
        return;
    end
    base = mean(W(:, c0 + (-90:-75)), 2);        % 16 baseline samples
    x = W(:, c0 + (-30:30)) - base;              % 61 samples, R is column 31
    X = [RR(:, [1 4]), x];
    names = [{'RR_prev', 'RR_local_avg8'}, offset_names(-30:30)];
    rrCols = 1:2; morphCols = 3:63; extraCols = [];
    if s == 3
        n = size(x, 1);
        E = zeros(n, 6);
        for k = 1:n
            v = x(k, :);
            xr = v(31);
            w = 0;
            if xr > 0
                lo = 31; hi = 31;
                while lo > 1  && v(lo - 1) >= 0.5 * xr, lo = lo - 1; end
                while hi < 61 && v(hi + 1) >= 0.5 * xr, hi = hi + 1; end
                w = hi - lo + 1;
            end
            E(k, :) = [xr, min(v(31:61)), max(diff(v(1:31))), min(diff(v(31:61))), sum(abs(v)), w];
        end
        X = [X, E];
        names = [names, {'R_amp', 'min_after_R', 'max_rise', 'max_fall', 'area_abs', 'width_half'}];
        extraCols = 64:69;
    end
end

function names = offset_names(offs)
    names = arrayfun(@(o) sprintf('m%+d', o), offs, 'UniformOutput', false);
end
