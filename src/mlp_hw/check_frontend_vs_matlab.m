% CHECK_FRONTEND_VS_MATLAB  frontend_int (raw ADC) against the int8 inputs of
% the existing MATLAB model, for DS2 and DS1, plus the 200 test vectors.
% Writes nothing. No local functions.
% From the project root:  eval(fileread('src/mlp_hw/check_frontend_vs_matlab.m'))

clear; clc;
root = pwd;
if ~isfolder(fullfile(root, 'data', 'raw')), root = fileparts(fileparts(root)); end
assert(isfolder(fullfile(root, 'data', 'raw')), 'Run from the project root.');
addpath(genpath(fullfile(root, 'src')));
cd(fullfile(root, 'src', 'mlp_hw'));        % so the functions here are found

base = fullfile(root, 'results', 'mlp_hw');
ff = fullfile(base, 'features', 'features_set2.mat');
mf = fullfile(base, 'mlp', 'real', 'model_set2_empirical.mat');
ex = fullfile(base, 'export', 'real');

% ---- MATLAB side: Account B's own quantisation, unchanged ----
q = quantize_mlp(mf, ff, 1, []);
tmp = load(ff, 'F');  F = tmp.F;

h = strtrim(readlines(fullfile(ex, 'input_shift.hex')));  h(h == "") = [];
ein = hex2dec(h);  ein(ein > 127) = ein(ein > 127) - 256;
shiftOK = isequal(ein(:).', q.ein) && q.rr_limit == 2;

h = strtrim(readlines(fullfile(ex, 'tv_inputs_int8.hex')));  h(h == "") = [];
tv = hex2dec(h);  tv(tv > 127) = tv(tv > 127) - 256;
tv = reshape(tv, 63, []).';

parts = {'test', 'train'};  ds = {'DS2', 'DS1'};
HW = cell(1, 2);  report = {};  gains = [];

for d = 1:2
    p = F.(['p' parts{d}]);  r = F.(['r' parts{d}]);
    [~, ~, XqM] = mlp_int_infer(q, double(F.(['X' parts{d}])));
    H = zeros(size(XqM));  beatNo = zeros(size(p));  nInvalid = 0;

    recs = unique(p, 'stable');
    for c = 1:numel(recs)
        id = sprintf('%d', recs(c));
        stem = fullfile(root, 'data', 'raw', id);

        % raw ADC samples straight from the .dat file (format 212)
        info = parse_mitbih_header([stem '.hea']);
        lead = find(strcmpi(strtrim({info.signals.description}), 'MLII'), 1);
        fid = fopen([stem '.dat'], 'rb');  b = fread(fid, Inf, 'uint8=>double');  fclose(fid);
        b = b(1:3*floor(numel(b)/3));
        if lead == 1
            v = b(1:3:end) + 256 * mod(b(2:3:end), 16);
        else
            v = b(3:3:end) + 256 * floor(b(2:3:end) / 16);
        end
        v(v > 2047) = v(v > 2047) - 4096;
        if ~isnan(info.nSamples), v = v(1:min(end, info.nSamples)); end
        gains(end+1, :) = [recs(c) info.signals(lead).gain info.signals(lead).baseline]; %#ok<SAGROW>

        % every beat of the record, as the hardware would see them
        rec = struct('id', id);
        [rec.ann_samples, rec.ann_symbols] = read_mitbih_annotations([stem '.atr']);
        Rall = get_beat_annotations(rec);
        Rall = Rall(Rall >= 1 & Rall <= numel(v));
        [Q, valid] = frontend_int(v, Rall);

        rows = find(p == recs(c));
        [tf, loc] = ismember(r(rows), Rall);
        assert(all(tf), 'Record %s: a feature row has no matching beat.', id);
        H(rows, :) = Q(loc, :);
        beatNo(rows) = loc;
        nInvalid = nInvalid + sum(~valid(loc));
        fprintf('%s record %s done\n', ds{d}, id);
    end
    HW{d} = H;

    bad = H ~= XqM;
    report{end+1} = sprintf('%s: rows compared %d, mismatching values %d, rows with a mismatch %d', ...
        ds{d}, size(H, 1), sum(bad(:)), sum(any(bad, 2))); %#ok<SAGROW>
    report{end+1} = sprintf('  largest absolute difference %d, rows the front end could not build %d', ...
        max(abs(H(:) - XqM(:))), nInvalid); %#ok<SAGROW>
    cols = find(any(bad, 1));
    s = '';
    for j = cols, s = [s sprintf(' col%d:%d', j, sum(bad(:, j)))]; end %#ok<AGROW>
    if isempty(s), s = ' none'; end
    report{end+1} = ['  mismatches per input column:' s]; %#ok<SAGROW>
    s = '';
    for c = 1:numel(recs)
        nb = sum(sum(bad(p == recs(c), :)));
        if nb > 0, s = [s sprintf(' %d:%d', recs(c), nb)]; end %#ok<AGROW>
    end
    if isempty(s), s = ' none (all records 0)'; end
    report{end+1} = ['  mismatches per record:' s]; %#ok<SAGROW>
    [col, row] = find(bad.', 10);
    for m = 1:numel(row)
        report{end+1} = sprintf('  rec %d beat %d col %d: hardware %d, MATLAB %d', ...
            p(row(m)), beatNo(row(m)), col(m), H(row(m), col(m)), XqM(row(m), col(m))); %#ok<SAGROW>
    end
end

% ---- the 200 test vectors: same row choice as export_mlp (seed 7) ----
rows = find(F.ytest ~= 5);
st = RandStream('mt19937ar', 'Seed', 7);
rows = sort(rows(randperm(st, numel(rows), 200)));
badTv = HW{1}(rows, :) ~= tv;

cd(root);
words = {'NO', 'YES'};
fprintf('\nPASTE FROM HERE\n');
fprintf('check_frontend_vs_matlab (set2 empirical seed 1)\n');
fprintf('input_shift.hex and 2 s limit match the MATLAB model: %s\n', words{shiftOK + 1});
fprintf('%s\n', report{:});
fprintf('200 test vectors vs tv_inputs_int8.hex: mismatching values %d, vectors %d\n', ...
    sum(badTv(:)), sum(any(badTv, 2)));
odd = gains(gains(:, 2) ~= 200 | gains(:, 3) ~= 1024, :);
fprintf('MLII header not gain 200 / zero 1024: %d of %d records\n', size(odd, 1), size(gains, 1));
if ~isempty(odd), fprintf('  rec %d gain %g zero %g\n', odd.'); end
fprintf('PASTE TO HERE\n');
