% CHECK_B3  Recheck the set2 vs forest comparison. Reads saved files only.
here = fileparts(mfilename('fullpath'));  addpath(here);
base = fullfile(fileparts(fileparts(here)), 'results', 'mlp_hw');
cls = 'NSVF';
names = {'mlp_set2_empirical', 'mlp_set2_balanced', 'rf_baseline', 'rf_tuned'};
files = {fullfile(base, 'mlp', 'real', 'model_set2_empirical.mat'), ...
         fullfile(base, 'mlp', 'real', 'model_set2_balanced.mat'), ...
         fullfile(base, 'reference', 'rf_baseline.mat'), ...
         fullfile(base, 'reference', 'rf_tuned.mat')};
M = struct();
fprintf('\nPASTE FROM HERE\ncheck_b3\n');
for m = 1:4
    if m <= 2
        L = load(files{m}, 'res');  y = L.res.ytest;  pt = L.res.ptest;  P = L.res.pred;
    else
        L = load(files{m}, 'R');  keep = L.R.ytest(:) ~= 5;
        y = double(L.R.ytest(keep));  pt = L.R.ptest(keep);  P = double(L.R.pred(keep, :));
    end
    if m == 1, y0 = y;  pt0 = pt; end
    assert(isequal(y, y0) && isequal(pt, pt0), 'Rows differ: %s', names{m});
    nQ = sum(P(:) == 5);
    for k = 1:size(P, 2)                       % same Q handling as run_mlp
        bad = P(:, k) == 5;  P(bad, k) = mod(y(bad), 4) + 1;
    end
    pats = unique(pt);  [~, pidx] = ismember(pt, pats);
    percm = zeros(4, 4, numel(pats));
    nS = size(P, 2);  mac = zeros(1, nS);  pr = zeros(nS, 4);  rc = zeros(nS, 4);  f1 = zeros(nS, 4);
    for k = 1:nS
        C = accumarray([y P(:, k) pidx(:)], 1, [4 4 numel(pats)]);
        percm = percm + C / nS;
        cm = sum(C, 3);  tp = diag(cm)';
        rc(k, :) = tp ./ max(sum(cm, 2)', 1);
        pr(k, :) = tp ./ max(sum(cm, 1), 1);
        f1(k, :) = 2 * tp ./ max(sum(cm, 2)' + sum(cm, 1), 1);
        mac(k) = mean(f1(k, :));
    end
    cm = sum(percm, 3);
    pooled = mean(2 * diag(cm) ./ (sum(cm, 2) + sum(cm, 1)'));
    M.(names{m}) = struct('percm', percm, 'pats', pats, 'pooled', pooled);
    fprintf('\n%s | macro-F1 per seed %s | mean %.6f | from averaged counts %.6f | Q predictions %d\n', ...
        names{m}, mat2str(mac, 4), mean(mac), pooled, nQ);
    if m <= 2
        for c = 1:4
            fprintf('  %s: precision %.3f recall %.3f F1 %.3f\n', cls(c), mean(pr(:, c)), mean(rc(:, c)), mean(f1(:, c)));
        end
    end
end
fprintf('\nempirical and balanced counts identical: %d\n', ...
    isequal(M.mlp_set2_empirical.percm, M.mlp_set2_balanced.percm));
for r = 3:4
    for m = 1:2
        A = M.(names{m});  B = M.(names{r});
        T = paired_bootstrap(A.percm, A.pats, B.percm, B.pats, 2000, 12345);
        fprintf('%s - %s: point difference %.6f | bootstrap mean %.6f [%.4f, %.4f]\n', ...
            names{m}, names{r}, A.pooled - B.pooled, T.boot_mean_diff(1), T.ci_lo(1), T.ci_hi(1));
    end
end
fprintf('PASTE TO HERE\n');
