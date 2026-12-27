% BUILD_FEATURE_SETS  Build the three feature files for the small classifier.
% Run from the project root:  run('src/mlp_hw/build_feature_sets.m')
% Uses the existing loader and extract_features unchanged. Denoising: none.
% R-peaks: database annotations. Writes ONLY to results/mlp_hw/features/.
% Restartable: finished records are kept in features/parts/ and reused.
% To rebuild from zero, delete that "parts" folder.
% No random numbers are used.

clear; clc;
addpath(genpath('src'));

outDir  = fullfile('results', 'mlp_hw', 'features');
partDir = fullfile(outDir, 'parts');
if ~isfolder(partDir), mkdir(partDir); end

HALF = 90;                              % existing window: R-90 .. R+90
col = @(off) off + HALF + 4;            % column of sample offset in the 184 features
winCols  = col(-30):col(30);            % 61 samples
baseCols = col(-90):col(-75);           % 16 baseline samples

[ds1, ds2] = load_split();
sets = {ds1, ds2};

data = cell(1, 2);
for s = 1:2
    ids = sets{s};
    parts = cell(numel(ids), 1);
    for k = 1:numel(ids)
        id = ids{k};
        partFile = fullfile(partDir, ['rec_' id '.mat']);
        if isfile(partFile)
            tmp = load(partFile, 'P');
            P = tmp.P;
            fprintf('DS%d %2d/%d record %s: reused\n', s, k, numel(ids), id);
        else
            rec = load_record(id, fullfile('data', 'raw'));
            lead = find(strcmpi(strtrim(rec.lead_names), 'MLII'), 1);
            assert(~isempty(lead), 'Record %s has no MLII lead.', id);
            x = denoise_none(rec.signal(:, lead), rec.fs);

            [gt_s, ~, gt_sym] = get_beat_annotations(rec);
            in = gt_s >= 1 & gt_s <= numel(x);
            rec2 = struct('signal', x, 'fs', rec.fs, ...
                'ann_samples', gt_s(in), 'ann_symbols', {gt_sym(in)});

            [X10, lab, r] = extract_features(rec2, 1, HALF, 10);
            [X8,  ~,  r8] = extract_features(rec2, 1, HALF, 8);
            assert(isequal(r, r8), 'Row mismatch in record %s.', id);
            [~, y] = ismember(lab, 'NSVFQ');
            assert(all(y > 0), 'Unknown label in record %s.', id);

            w = X10(:, winCols) - mean(X10(:, baseCols), 2);

            P = struct();
            P.X1 = X10;
            P.X2 = [X8(:, 1), X8(:, 3), w];
            P.X3 = [P.X2, shape_numbers(w)];
            P.y  = uint8(y);
            P.p  = repmat(str2double(id), numel(r), 1);
            P.r  = double(r);
            save(partFile, 'P');
            fprintf('DS%d %2d/%d record %s: %d beats\n', s, k, numel(ids), id, numel(r));
        end
        parts{k} = P;
    end
    parts = [parts{:}];
    D = struct();
    for f = {'X1', 'X2', 'X3', 'y', 'p', 'r'}
        D.(f{1}) = vertcat(parts.(f{1}));
    end
    data{s} = D;
end

% ---- column names ----
wave = @(a, b) arrayfun(@(o) sprintf('x[R%+d]', o), a:b, 'UniformOutput', false);
names1 = [{'RR_prev', 'RR_next', 'RR_local_avg10'}, wave(-90, 90)];
names2 = [{'RR_prev', 'RR_local_avg8'}, wave(-30, 30)];
extra  = {'R_amp', 'min_after_R', 'max_rise_slope', 'min_fall_slope', ...
          'sum_abs', 'half_height_width'};
names3 = [names2, extra];

names   = {names1, names2, names3};
rrCols  = {1:3, 1:2, 1:2};
morph   = {4:184, 3:63, 3:63};
extraC  = {[], [], 64:69};
winOff  = {[-90 90], [-30 30], [-30 30]};
baseOff = {[], [-90 -75], [-90 -75]};
rrDef = { ...
  'seconds; RR_prev, RR_next, mean of up to 10 RR ending at RR_prev', ...
  'seconds; RR_prev, mean of up to 8 RR ending at RR_prev', ...
  'seconds; RR_prev, mean of up to 8 RR ending at RR_prev'};

for n = 1:3
    Xn = sprintf('X%d', n);
    F = struct();
    F.Xtrain = single(data{1}.(Xn));
    F.ytrain = data{1}.y;  F.ptrain = data{1}.p;  F.rtrain = data{1}.r;
    F.Xtest  = single(data{2}.(Xn));
    F.ytest  = data{2}.y;  F.ptest  = data{2}.p;  F.rtest  = data{2}.r;
    F.featNames = names{n};
    F.rrCols    = rrCols{n};
    F.morphCols = morph{n};
    F.extraCols = extraC{n};
    F.info = struct('setName', sprintf('set%d', n), 'fs', 360, ...
        'peakSource', 'groundtruth', 'denoise', 'none', ...
        'windowOffsets', winOff{n}, 'baselineOffsets', baseOff{n}, ...
        'rrDefinition', rrDef{n}, 'builtBy', 'build_feature_sets.m', ...
        'builtOn', char(datetime('now')));
    save(fullfile(outDir, sprintf('features_set%d.mat', n)), 'F');
end

fprintf('\nPASTE FROM HERE\n');
fprintf('build_feature_sets finished (no random numbers used)\n');
for n = 1:3
    Xn = sprintf('X%d', n);
    fprintf('set%d: train %d x %d, test %d x %d\n', n, ...
        size(data{1}.(Xn)), size(data{2}.(Xn)));
end
for s = 1:2
    c = accumarray(double(data{s}.y), 1, [5 1]);
    fprintf('DS%d labels N S V F Q: %d %d %d %d %d\n', s, c);
end
fprintf('PASTE TO HERE\n');

%% ---------------------------------------------------------------
function E = shape_numbers(w)
% w: beats x 61, baseline already removed, R-peak at column 31.
    R = 31;
    amp = w(:, R);
    width = zeros(size(amp));
    for i = 1:numel(amp)
        if amp(i) <= 0, continue; end
        high = w(i, :) >= 0.5 * amp(i);
        left  = find(~high(1:R), 1, 'last');     % last low sample before R
        right = find(~high(R:end), 1, 'first');  % first low sample after R
        if isempty(left),  left = 0;            end
        if isempty(right), right = 61 - R + 2;  end
        width(i) = (R + right - 1) - left - 1;   % unbroken run around R
    end
    E = [amp, ...
         min(w(:, R:end), [], 2), ...
         max(diff(w(:, 1:R), 1, 2), [], 2), ...
         min(diff(w(:, R:end), 1, 2), [], 2), ...
         sum(abs(w), 2), ...
         width];
end
