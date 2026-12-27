% SELFTEST_MLP  PASS/FAIL checks on mock files. Run run_mlp and run_int8 first (mock).
here = fileparts(mfilename('fullpath'));
addpath(here);
base = fullfile(fileparts(fileparts(here)), 'results', 'mlp_hw');
ff = fullfile(base, 'mock_features', 'features_set2.mat');
mf = fullfile(base, 'mlp', 'mock', 'model_set2_empirical.mat');
tmp = tempname;  mkdir(tmp);
ok = @pass_text;

fprintf('\nPASTE FROM HERE\nselftest_mlp\n');

opt = struct('weighting', 'empirical', 'grid', {{8}}, 'nfolds', 2, 'seeds', 1, ...
             'cv_seed', 100, 'iter_limit', 20, 'lambda', 1e-4);
evalc('a = train_eval_mlp(ff, opt); b = train_eval_mlp(ff, opt);');
fprintf('%s  same seed gives identical results\n', ok(isequal(a.pred, b.pred) && isequal(a.nets, b.nets)));

q = quantize_mlp(mf, ff, 1, []);
S = load(ff, 'F');  X = double(S.F.Xtest);
[p1, o1] = mlp_int_infer(q, X);  [p2, o2] = mlp_int_infer(q, X);
fprintf('%s  integer model is repeatable\n', ok(isequal(p1, p2) && isequal(o1, o2)));

export_mlp(q, ff, tmp, 20, 7);
good = true;
for l = 1:numel(q.W)
    w = read_hex(fullfile(tmp, sprintf('w_layer%d.hex', l)), 8);
    bb = read_hex(fullfile(tmp, sprintf('b_layer%d.hex', l)), 32);
    good = good && isequal(w, reshape(q.W{l}', [], 1)) && isequal(bb, q.b{l});
end
fprintf('%s  hex files read back to the same weights and biases\n', ok(good));

t = struct('rrCols', 1, 'rr_limit', 100, 'ein', [1 0], 'sh', 2);
t.W = {[10 1; -5 2], [1 2; 3 -1]};  t.b = {[4; -3], [5; -60]};
[tp, to] = mlp_int_infer(t, [3.5 -2]);
fprintf('%s  tiny model matches the hand calculation (outputs 23, -6, class 1)\n', ok(isequal(to, [23 -6]) && tp == 1));
[~, ~, tx] = mlp_int_infer(t, [500 2.5]);
fprintf('%s  RR limit, rounding and saturation (expect 127, 3)\n', ok(isequal(tx, [127 3])));

M = load(mf, 'res');
B = paired_bootstrap(M.res.percm, M.res.patients, M.res.percm, M.res.patients, 200, 12345);
fprintf('%s  bootstrap of a model against itself is zero\n', ok(all(B.actual_diff == 0 & B.boot_mean_diff == 0 & B.ci_lo == 0 & B.ci_hi == 0)));

rf = fullfile(base, 'features', 'features_set2.mat');
if isfile(rf)
    R = load(rf, 'F');  Xs = double(R.F.Xtest(1:500, :));
    [r1, a1] = mlp_int_infer(q, Xs);  [r2, a2] = mlp_int_infer(q, Xs);
    fprintf('%s  500 real beats run and repeat (mock-trained weights, scores mean nothing)\n', ...
        ok(isequal(r1, r2) && isequal(a1, a2) && size(Xs, 2) == size(q.W{1}, 2)));
else
    fprintf('SKIP  real feature file not found\n');
end
fprintf('PASTE TO HERE\n');
rmdir(tmp, 's');

function v = read_hex(file, bits)
    lines = strsplit(strtrim(fileread(file)));
    v = hex2dec(char(lines));
    v = v(:);
    v(v >= 2^(bits - 1)) = v(v >= 2^(bits - 1)) - 2^bits;
end

function s = pass_text(c)
    if c, s = 'PASS'; else, s = 'FAIL'; end
end
