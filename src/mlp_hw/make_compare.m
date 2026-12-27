function [B, ref_note] = make_compare(R, base, use_ref, n_boot, boot_seed)
%MAKE_COMPARE  Paired comparison table (compare.csv) from finished results.
%  actual_diff    = difference on the real DS2 patients (report this one)
%  boot_mean_diff = mean over the resamples; ci_lo/ci_hi = 95 % interval
%  R: 3 x 2 cell (set x weighting). base: results/mlp_hw folder.
weightings = {'empirical', 'balanced'};
B = table();
for w = 1:2
    pairs = [2 1; 3 2];
    for k = 1:2
        a = R{pairs(k,1), w};  b = R{pairs(k,2), w};
        T = paired_bootstrap(a.percm, a.patients, b.percm, b.patients, n_boot, boot_seed);
        T.comparison = repmat(string(sprintf('set%d - set%d (%s)', pairs(k,1), pairs(k,2), weightings{w})), height(T), 1);
        B = [B; T]; %#ok<AGROW>
    end
end

% Random Forest reference predictions, if Account A provides them (real mode only)
ref_note = 'No RF reference predictions used: MLP vs Random Forest is NOT a paired comparison.';
refs = dir(fullfile(base, 'reference', '*.mat'));
if use_ref
    for f = 1:numel(refs)
        Q = load(fullfile(refs(f).folder, refs(f).name));
        if ~isfield(Q, 'R') || ~isfield(Q.R, 'pred')
            fprintf('Skipped %s (not in the agreed format).\n', refs(f).name);
            continue;
        end
        Q = Q.R;
        keep = Q.ytest(:) ~= 5;
        y = double(Q.ytest(keep));  pred = double(Q.pred(keep, :));  pt = Q.ptest(keep);
        pats = unique(pt);  [~, pidx] = ismember(pt, pats);
        percm = zeros(4, 5, numel(pats));    % 5th column = predicted Q
        for k = 1:size(pred, 2)
            percm = percm + accumarray([y pred(:, k) pidx(:)], 1, [4 5 numel(pats)]) / size(pred, 2);
        end
        for s = 1:3
            for w = 1:2
                a = R{s, w};
                assert(isequal(a.ytest, y) && isequal(a.ptest, pt), 'RF reference rows do not match.');
                T = paired_bootstrap(a.percm, a.patients, percm, pats, n_boot, boot_seed);
                T.comparison = repmat(string(sprintf('MLP set%d %s - %s', s, weightings{w}, refs(f).name)), height(T), 1);
                B = [B; T]; %#ok<AGROW>
                ref_note = 'Paired MLP vs Random Forest rows are in compare.csv.';
            end
        end
    end
end
end
