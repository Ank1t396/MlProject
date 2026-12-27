% RUN_MLP  Runner for train_eval_mlp. Writes only to results/mlp_hw/mlp/<MODE>/.
MODE = 'mock';          % 'mock' = test on fake data | 'real' = Account A's files

here = fileparts(mfilename('fullpath'));
addpath(here);
root = fileparts(fileparts(here));
base = fullfile(root, 'results', 'mlp_hw');
if strcmp(MODE, 'mock')
    feat_dir = fullfile(base, 'mock_features');
else
    feat_dir = fullfile(base, 'features');
end
out_dir = fullfile(base, 'mlp', MODE);
if ~isfolder(out_dir), mkdir(out_dir); end

opt.grid = {8, 16, 32, [16 8]};
opt.nfolds = 5;
opt.seeds = [1 2 3];
opt.cv_seed = 100;
opt.iter_limit = 300;
opt.lambda = 1e-4;
n_boot = 2000;  boot_seed = 12345;
if strcmp(MODE, 'mock'), opt.iter_limit = 50; end

weightings = {'empirical', 'balanced'};
R = cell(3, 2);
t0 = tic;
for s = 1:3
    for w = 1:2
        fprintf('\n=== set%d | %s ===\n', s, weightings{w});
        opt.weighting = weightings{w};
        feat_file = fullfile(feat_dir, sprintf('features_set%d.mat', s));
        model_file = fullfile(out_dir, sprintf('model_set%d_%s.mat', s, weightings{w}));
        if isfile(model_file)      % resume: reuse a finished model only if nothing changed
            old = load(model_file);
            now_info = load(feat_file, 'F');
            if isequal(old.opt, opt) && isfield(old.res, 'features_builtOn') && ...
                    isequal(old.res.features_builtOn, now_info.F.info.builtOn)
                R{s, w} = old.res;
                fprintf('  finished result reused from %s\n', model_file);
                continue;
            end
        end
        res = train_eval_mlp(feat_file, opt);
        R{s, w} = res;
        save(model_file, 'res', 'opt');
    end
end

%% ---- tidy tables ----
cls = {'N', 'S', 'V', 'F'};
S = table();  P = table();  C = table();  G = table();
for s = 1:3
    for w = 1:2
        r = R{s, w};  set_name = string(r.setName);  wt = string(r.weighting);
        layers = string(mat2str(r.layers));
        S = [S; table(set_name, wt, layers, r.n_train, r.n_test, 100*mean(r.acc), mean(r.macro), std(r.macro), ...
            r.n_params, r.n_macs, r.weight_bytes_int8, r.bias_bytes_int32, 100*min(r.fold_agree), ...
            'VariableNames', {'set', 'weighting', 'layers', 'n_train', 'n_test', 'acc_pct', 'macroF1', 'macroF1_sd', ...
            'params', 'macs_per_beat', 'weight_bytes_int8', 'bias_bytes_int32', 'folding_agree_pct'})]; %#ok<AGROW>
        for c = 1:4
            P = [P; table(set_name, wt, string(cls{c}), 100*mean(r.sens(:, c)), 100*mean(r.ppv(:, c)), mean(r.f1(:, c)), ...
                'VariableNames', {'set', 'weighting', 'class', 'sens_pct', 'precision_pct', 'F1'})]; %#ok<AGROW>
            C = [C; table(set_name, wt, string(cls{c}), r.cm_rownorm(c,1), r.cm_rownorm(c,2), r.cm_rownorm(c,3), r.cm_rownorm(c,4), ...
                'VariableNames', {'set', 'weighting', 'true_class', 'pred_N', 'pred_S', 'pred_V', 'pred_F'})]; %#ok<AGROW>
        end
        for g = 1:numel(r.grid)
            G = [G; table(set_name, wt, string(mat2str(r.grid{g})), r.cv_f1(g), ...
                'VariableNames', {'set', 'weighting', 'layers', 'cv_macroF1'})]; %#ok<AGROW>
        end
    end
end

%% ---- paired comparisons ----
[B, ref_note] = make_compare(R, base, strcmp(MODE, 'real'), n_boot, boot_seed);

writetable(S, fullfile(out_dir, 'summary.csv'));
writetable(P, fullfile(out_dir, 'per_class.csv'));
writetable(C, fullfile(out_dir, 'confusion_rownorm.csv'));
writetable(G, fullfile(out_dir, 'cv_grid.csv'));
writetable(B, fullfile(out_dir, 'compare.csv'));

txt = fullfile(out_dir, 'results.txt');
if isfile(txt), delete(txt); end
diary(txt);
fprintf('\nPASTE FROM HERE\n');
fprintf('run_mlp | MODE=%s | seeds %s | cv_seed %d | boot_seed %d | iter_limit %d | %.1f min\n', ...
    MODE, mat2str(opt.seeds), opt.cv_seed, boot_seed, opt.iter_limit, toc(t0)/60);
fprintf('Q rows excluded from training and scores. Late RR fusion: SKIPPED (no Deep Learning Toolbox).\n');
for s = 1:3
    r = R{s, 1};
    fprintf('set%d: rows train %d test %d | RR cap %g (p99.9 %.3f) | RR values capped train %d test %d\n', ...
        s, r.n_train, r.n_test, r.rr_cap, r.rr_p999, r.n_clipped);
end
disp(S(:, {'set', 'weighting', 'layers', 'acc_pct', 'macroF1', 'params', 'folding_agree_pct'}));
disp(P);
disp(B(:, {'comparison', 'metric', 'actual_diff', 'boot_mean_diff', 'ci_lo', 'ci_hi', 'clear'}));
fprintf('%s\n', ref_note);
fprintf('PASTE TO HERE\n');
diary off;
