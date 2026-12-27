% PRINT_REFERENCE  Scores of the forest reference files used in the paired
% comparisons (3-seed means, Q rows excluded). Writes nothing.
here = fileparts(mfilename('fullpath'));
d = fullfile(fileparts(fileparts(here)), 'results', 'mlp_hw', 'reference');
fprintf('\nPASTE FROM HERE\nprint_reference\n');
for name = {'rf_baseline.mat', 'rf_tuned.mat'}
    S = load(fullfile(d, name{1}), 'R');
    keep = S.R.ytest(:) ~= 5;
    y = double(S.R.ytest(keep));  P = double(S.R.pred(keep, :));
    acc = zeros(size(P, 2), 1);  f1 = zeros(size(P, 2), 4);
    for k = 1:size(P, 2)
        acc(k) = 100 * mean(P(:, k) == y);
        for c = 1:4
            tp = sum(y == c & P(:, k) == c);
            f1(k, c) = 2 * tp / max(sum(y == c) + sum(P(:, k) == c), 1);
        end
    end
    fprintf('%s: beats %d | accuracy %.2f | macro-F1 %.3f | F1 N S V F %.3f %.3f %.3f %.3f\n', ...
        name{1}, numel(y), mean(acc), mean(mean(f1, 2)), mean(f1, 1));
end
fprintf('PASTE TO HERE\n');
