% check_header_gains.m
% Reads every .hea file under data/raw and checks the MLII signal line:
% ADC gain (units per mV), ADC resolution (bits) and ADC zero.
% The hardware spec assumes gain 200, resolution 11, zero 1024.
% READ-ONLY: this script does not write any file.
%
% HOW TO RUN: put this file in  D:\Git\Repo\MlProject\src\mlp_hw\
% Then in MATLAB:  cd D:\Git\Repo\MlProject   and type:  check_header_gains
% (if MATLAB says it cannot find the function, type:  rehash  and try again)

rawDir = fullfile('data', 'raw');
files = dir(fullfile(rawDir, '**', '*.hea'));
if isempty(files)
    error('No .hea files found under %s. Run this from the repo root folder.', rawDir);
end

recs = {};  sigIdx = []; gains = []; ress = []; zeros_ = []; fmts = [];
nSigs = [];
for f = 1:numel(files)
    txt = fileread(fullfile(files(f).folder, files(f).name));
    lines = regexp(txt, '\r?\n', 'split');
    lines = strtrim(lines);
    lines = lines(~cellfun(@isempty, lines));
    lines = lines(~startsWith(lines, '#'));
    if numel(lines) < 2, continue; end
    head = strsplit(lines{1});
    ns = str2double(head{2});
    for s = 1:ns
        if 1 + s > numel(lines), break; end
        tok = strsplit(lines{1 + s});
        desc = tok{end};
        if ~strcmpi(desc, 'MLII'), continue; end
        g = NaN; r = NaN; z = NaN; fm = NaN;
        if numel(tok) >= 2, fm = str2double(tok{2}); end
        if numel(tok) >= 3
            g = str2double(regexp(tok{3}, '^\d+(\.\d+)?', 'match', 'once'));
        end
        if numel(tok) >= 4, r = str2double(tok{4}); end
        if numel(tok) >= 5, z = str2double(tok{5}); end
        [~, name] = fileparts(files(f).name);
        recs{end+1, 1} = name;      %#ok<SAGROW>
        sigIdx(end+1, 1) = s;       %#ok<SAGROW>
        fmts(end+1, 1) = fm;        %#ok<SAGROW>
        gains(end+1, 1) = g;        %#ok<SAGROW>
        ress(end+1, 1) = r;         %#ok<SAGROW>
        zeros_(end+1, 1) = z;       %#ok<SAGROW>
        nSigs(end+1, 1) = ns;       %#ok<SAGROW>
    end
end

odd = ~(gains == 200 & ress == 11 & zeros_ == 1024);
notFirst = sigIdx ~= 1;

fprintf('\n===== PASTE FROM HERE =====\n');
fprintf('check_header_gains (read-only)\n');
fprintf('.hea files found: %d\n', numel(files));
fprintf('records with an MLII line: %d\n', numel(recs));
fprintf('MLII records NOT matching gain 200 / resolution 11 / zero 1024: %d\n', sum(odd));
for i = find(odd)'
    fprintf('  record %s: signal %d, format %g, gain %g, resolution %g, zero %g\n', ...
        recs{i}, sigIdx(i), fmts(i), gains(i), ress(i), zeros_(i));
end
fprintf('records where MLII is not the first signal: %d\n', sum(notFirst));
for i = find(notFirst)'
    fprintf('  record %s: MLII is signal %d of %d\n', recs{i}, sigIdx(i), nSigs(i));
end
combos = unique([gains ress zeros_ fmts], 'rows');
fprintf('distinct (gain, resolution, zero, format) combinations among MLII lines: %d\n', size(combos, 1));
for i = 1:size(combos, 1)
    fprintf('  gain %g, resolution %g, zero %g, format %g\n', combos(i, 1), combos(i, 2), combos(i, 3), combos(i, 4));
end
fprintf('===== PASTE TO HERE =====\n');
