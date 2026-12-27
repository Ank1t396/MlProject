function T = paired_bootstrap(percmA, patA, percmB, patB, n_boot, seed)
%PAIRED_BOOTSTRAP  Difference A minus B, resampling DS2 patients.
%  percm: 4 x 4 (or 4 x 5 with a Q column) x nPatients counts. The same seed gives
%  the same resamples for every comparison.

    assert(isequal(patA(:), patB(:)), 'The two models do not have the same test patients.');
    nP = numel(patA);
    st = RandStream('mt19937ar', 'Seed', seed);
    idx = randi(st, nP, nP, n_boot);

    names = {'macroF1'; 'S_F1'; 'V_F1'};
    D = zeros(n_boot, 3);
    for k = 1:n_boot
        a = scores(sum(percmA(:, :, idx(:, k)), 3));
        b = scores(sum(percmB(:, :, idx(:, k)), 3));
        D(k, :) = a - b;
    end
    ci = prctile(D, [2.5 97.5], 1);
    actual = scores(sum(percmA, 3)) - scores(sum(percmB, 3));    % on the real DS2 patients
    T = table(names, actual(:), mean(D, 1)', ci(1, :)', ci(2, :)', ...
        'VariableNames', {'metric', 'actual_diff', 'boot_mean_diff', 'ci_lo', 'ci_hi'});
    T.clear = T.ci_lo > 0 | T.ci_hi < 0;
end

function v = scores(cm)
    % rows = true N,S,V,F. A 5th column, if present, holds Q predictions: they
    % are misses for the true class and false positives for no scored class.
    tp = diag(cm(1:4, 1:4));
    f1 = 2 * tp ./ (sum(cm(1:4, :), 2) + sum(cm(:, 1:4), 1)');
    f1(isnan(f1)) = 0;
    v = [mean(f1), f1(2), f1(3)];
end
