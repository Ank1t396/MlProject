% EVAL_JITTER  Exported int8 model and its float version on shifted windows.
% Runs the mock file first, then the real file if it exists.
here = fileparts(mfilename('fullpath'));  addpath(here);
base = fullfile(fileparts(fileparts(here)), 'results', 'mlp_hw');
q = read_export(fullfile(base, 'export', 'real'));
S = load(fullfile(base, 'mlp', 'real', 'model_set2_empirical.mat'), 'res');
net = S.res.nets{1};  rr_cap = S.res.rr_cap;       % seed 1 = the exported model
assert(rr_cap == q.rr_limit, 'Float cap and exported limit differ.');

files = {fullfile(base, 'mock_features', 'features_set2_jitter.mat'), ...
         fullfile(base, 'features', 'features_set2_jitter.mat')};
tags = {'mock', 'real'};
for f = 1:2
    if ~isfile(files{f})
        fprintf('\n%s jitter file not found: %s\n', tags{f}, files{f});
        continue;
    end
    L = load(files{f}, 'J');  J = L.J;
    assert(numel(J.X) == numel(J.shifts), 'J.X and J.shifts differ in length.');
    keep = J.ytest(:) ~= 5;  y = double(J.ytest(keep));
    T = table();
    for k = 1:numel(J.shifts)
        assert(size(J.X{k}, 1) == numel(J.ytest) && size(J.X{k}, 2) == numel(q.ein), ...
            'J.X{%d} has the wrong size.', k);
        X = double(J.X{k}(keep, :));
        pi_ = mlp_int_infer(q, X);
        A = X;  A(:, q.rrCols) = min(A(:, q.rrCols), rr_cap);
        for l = 1:numel(net.W)
            A = A * net.W{l}' + net.b{l}(:)';
            if l < numel(net.W), A = max(A, 0); end
        end
        [~, pf] = max(A, [], 2);
        preds = {pf, pi_};  kind = ["float"; "int8"];
        for m = 1:2
            cm = accumarray([y preds{m}(:)], 1, [4 4]);
            tp = diag(cm);
            f1 = 2 * tp ./ max(sum(cm, 2) + sum(cm, 1)', 1);
            rec = 100 * tp ./ max(sum(cm, 2), 1);
            T = [T; table(J.shifts(k), kind(m), 100 * sum(tp) / sum(cm(:)), mean(f1), ...
                rec(1), rec(2), rec(3), rec(4), 'VariableNames', ...
                {'shift', 'model', 'acc_pct', 'macroF1', 'rec_N', 'rec_S', 'rec_V', 'rec_F'})]; %#ok<AGROW>
        end
    end
    writetable(T, fullfile(base, 'mlp', sprintf('jitter_%s.csv', tags{f})));
    fprintf('\nPASTE FROM HERE\neval_jitter | %s | beats %d (Q excluded)\n', tags{f}, numel(y));
    disp(T);
    z = find(J.shifts == 0, 1);
    real2 = fullfile(base, 'features', 'features_set2.mat');
    if f == 2 && ~isempty(z) && isfile(real2)
        R = load(real2, 'F');
        if isequal(size(R.F.Xtest), size(J.X{z}))
            fprintf('shift 0 vs features_set2 Xtest, max difference: %g\n', ...
                max(abs(double(J.X{z}(:)) - double(R.F.Xtest(:)))));
        else
            fprintf('shift 0 size differs from features_set2 Xtest.\n');
        end
    end
    fprintf('PASTE TO HERE\n');
end
