% FIX_COMPARE  Rewrite compare.csv (real run) from the saved models. No training.
here = fileparts(mfilename('fullpath'));  addpath(here);
base = fullfile(fileparts(fileparts(here)), 'results', 'mlp_hw');
out_dir = fullfile(base, 'mlp', 'real');
weightings = {'empirical', 'balanced'};
R = cell(3, 2);
for s = 1:3
    for w = 1:2
        L = load(fullfile(out_dir, sprintf('model_set%d_%s.mat', s, weightings{w})), 'res');
        R{s, w} = L.res;
    end
end
csv = fullfile(out_dir, 'compare.csv');
old_copy = fullfile(out_dir, 'compare_old.csv');
if ~isfile(old_copy), copyfile(csv, old_copy); end
old = readtable(old_copy);
B = make_compare(R, base, true, 2000, 12345);
writetable(B, csv);

fprintf('\nPASTE FROM HERE\nfix_compare\n');
fprintf('rows old %d | new %d\n', height(old), height(B));
if height(old) == height(B)
    fprintf('largest change in boot mean vs old mean_diff: %g\n', max(abs(B.boot_mean_diff - old.mean_diff)));
    fprintf('largest change in ci_lo, ci_hi: %g, %g\n', max(abs(B.ci_lo - old.ci_lo)), max(abs(B.ci_hi - old.ci_hi)));
end
disp(B(B.metric == "macroF1" & startsWith(B.comparison, "MLP set2"), ...
    {'comparison', 'actual_diff', 'boot_mean_diff', 'ci_lo', 'ci_hi'}));
fprintf('PASTE TO HERE\n');
