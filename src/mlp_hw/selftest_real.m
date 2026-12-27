% SELFTEST_REAL  Recompute the exported test vectors using ONLY the files in
% results/mlp_hw/export/real (hex files and model_info.txt). Writes nothing.
here = fileparts(mfilename('fullpath'));
addpath(here);
d = fullfile(fileparts(fileparts(here)), 'results', 'mlp_hw', 'export', 'real');
info = fileread(fullfile(d, 'model_info.txt'));

n_in = str2double(get_field(info, 'inputs\s+(\d+)'));
sizes = str2num(get_field(info, 'layer_outputs\s+([^\r\n]+)'));                 %#ok<ST2NM>
sh = str2num(get_field(info, 'right_shift_per_hidden_layer\s+([^\r\n]+)'));     %#ok<ST2NM>
L = numel(sizes);
assert(numel(sh) == L - 1, 'Shift count does not match the layer count.');

% The test vectors are already int8, so the input step here must do nothing.
q = struct('rrCols', [], 'rr_limit', inf, 'ein', zeros(1, n_in), 'sh', sh);
q.W = cell(1, L);  q.b = cell(1, L);
prev = n_in;
for l = 1:L
    w = read_hex(fullfile(d, sprintf('w_layer%d.hex', l)), 8);
    b = read_hex(fullfile(d, sprintf('b_layer%d.hex', l)), 32);
    assert(numel(w) == prev * sizes(l) && numel(b) == sizes(l), 'Wrong file size in layer %d.', l);
    q.W{l} = reshape(w, prev, sizes(l))';
    q.b{l} = b;
    prev = sizes(l);
end

x = read_hex(fullfile(d, 'tv_inputs_int8.hex'), 8);
o = read_hex(fullfile(d, 'tv_outputs_int32.hex'), 32);
c = read_hex(fullfile(d, 'tv_class.hex'), 8);
n = numel(c);
assert(numel(x) == n * n_in && numel(o) == n * sizes(end), 'Test vector sizes do not match.');
X = reshape(x, n_in, n)';
O = reshape(o, sizes(end), n)';

[pred, acc] = mlp_int_infer(q, X);
bad_out = sum(any(acc ~= O, 2));
bad_cls = sum((pred - 1) ~= c);

fprintf('\nPASTE FROM HERE\nselftest_real\n');
fprintf('layers %d inputs, outputs %s, shift %s, vectors %d\n', n_in, mat2str(sizes), mat2str(sh), n);
res = {'FAIL', 'PASS'};
fprintf('%s  200 vectors present (found %d)\n', res{(n == 200) + 1}, n);
fprintf('%s  output mismatches: %d\n', res{(bad_out == 0) + 1}, bad_out);
fprintf('%s  class mismatches: %d\n', res{(bad_cls == 0) + 1}, bad_cls);
fprintf('PASTE TO HERE\n');

function s = get_field(txt, pattern)
    t = regexp(txt, pattern, 'tokens', 'once');
    assert(~isempty(t), 'model_info.txt: line not found for %s', pattern);
    s = strtrim(t{1});
end

function v = read_hex(file, bits)
    v = hex2dec(char(strsplit(strtrim(fileread(file)))));
    v = v(:);
    neg = v >= 2^(bits - 1);
    v(neg) = v(neg) - 2^bits;
end
