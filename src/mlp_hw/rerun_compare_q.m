% RERUN_COMPARE_Q  Redo compare.csv with the new Q rule. No training.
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
keep_old = fullfile(out_dir, 'compare_before_qfix.csv');
if ~isfile(keep_old), copyfile(csv, keep_old); end
old = readtable(keep_old, 'TextType', 'string');
B = make_compare(R, base, true, 2000, 12345);
assert(height(old) == height(B) && all(old.comparison == B.comparison) && ...
       all(old.metric == string(B.metric)), 'Old and new rows do not line up.');
writetable(B, csv);

t = contains(B.comparison, 'rf_tuned');
T = table(B.comparison(t), string(B.metric(t)), old.actual_diff(t), B.actual_diff(t), ...
    old.ci_lo(t), B.ci_lo(t), old.ci_hi(t), B.ci_hi(t), old.clear(t) == 1, B.clear(t), ...
    'VariableNames', {'comparison', 'metric', 'actual_old', 'actual_new', ...
    'lo_old', 'lo_new', 'hi_old', 'hi_new', 'clear_old', 'clear_new'});
other = max(abs([B.actual_diff(~t) - old.actual_diff(~t); B.ci_lo(~t) - old.ci_lo(~t); ...
                 B.ci_hi(~t) - old.ci_hi(~t)]));
fprintf('\nPASTE FROM HERE\nrerun_compare_q | 2000 resamples, seed 12345\n');
disp(T);
fprintf('largest change in all other rows: %g\n', other);
fprintf('PASTE TO HERE\n');
