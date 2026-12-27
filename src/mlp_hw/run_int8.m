% RUN_INT8  Quantise every trained model, report, and export the best one.
% Run run_mlp first with the same MODE.
MODE = 'real';          % 'mock' or 'real'
RR_LIMIT = [];          % [] = training cap, or a fixed saturation limit

here = fileparts(mfilename('fullpath'));
addpath(here);
base = fullfile(fileparts(fileparts(here)), 'results', 'mlp_hw');
if strcmp(MODE, 'mock'), feat_dir = fullfile(base, 'mock_features');
else, feat_dir = fullfile(base, 'features'); end
mdl_dir = fullfile(base, 'mlp', MODE);

T = table();  best_cv = -inf;
wts = {'empirical', 'balanced'};
for s = 1:3
    for w = 1:2
        ff = fullfile(feat_dir, sprintf('features_set%d.mat', s));
        mf = fullfile(mdl_dir, sprintf('model_set%d_%s.mat', s, wts{w}));
        M = load(mf, 'res', 'opt');
        for k = 1:numel(M.opt.seeds)
            [q, rep] = quantize_mlp(mf, ff, k, RR_LIMIT);
            T = [T; table(s, string(wts{w}), M.opt.seeds(k), rep.agree_pct, rep.macroF1_float, rep.macroF1_int, ...
                rep.recall_float, rep.recall_int, max(rep.max_acc), max(rep.acc_bound), rep.input_saturated_pct, ...
                string(mat2str(rep.max_acc)), string(mat2str([q.e_input q.e_weight])), string(mat2str(q.sh)), ...
                'VariableNames', {'set', 'weighting', 'seed', 'agree_pct', 'F1_float', 'F1_int8', ...
                'recall_float_NSVF', 'recall_int8_NSVF', 'max_acc', 'acc_bound', 'input_sat_pct', ...
                'max_acc_per_layer', 'e_in_and_w', 'shifts'})]; %#ok<AGROW>
            if k == 1 && max(M.res.cv_f1) > best_cv      % chosen on DS1 cross-validation only
                best_cv = max(M.res.cv_f1);  best_q = q;  best_ff = ff;
                best_name = sprintf('set%d %s seed %d', s, wts{w}, M.opt.seeds(1));
            end
        end
    end
end
writetable(T, fullfile(mdl_dir, 'int8_summary.csv'));
exp_dir = fullfile(base, 'export', MODE);
export_mlp(best_q, best_ff, exp_dir, 200, 7);

fprintf('\nPASTE FROM HERE\n');
fprintf('run_int8 | MODE=%s | RR limit %s | vector seed 7\n', MODE, mat2str(RR_LIMIT));
disp(T(:, {'set', 'weighting', 'seed', 'agree_pct', 'F1_float', 'F1_int8', 'max_acc', 'acc_bound'}));
disp(T(T.seed == 1, {'set', 'weighting', 'recall_float_NSVF', 'recall_int8_NSVF', 'shifts'}));
fprintf('exported: %s (best DS1 CV %.3f) to %s\n', best_name, best_cv, exp_dir);
fprintf('PASTE TO HERE\n');
