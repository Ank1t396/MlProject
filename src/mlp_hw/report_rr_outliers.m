% REPORT_RR_OUTLIERS  Report large RR values. Reads only, changes nothing.
% Run from the project root:  report_rr_outliers

clear; clc;
addpath(genpath('src'));

fprintf('PASTE FROM HERE\n');
S = cell(1, 3);
for n = 1:3
    tmp = load(fullfile('results', 'mlp_hw', 'features', ...
        sprintf('features_set%d.mat', n)), 'F');
    S{n} = tmp.F;
end
parts = {'train', 'test'};  ds = {'DS1', 'DS2'};

fprintf('--- timing columns: max / p99 / p99.9 / p99.99 (seconds) ---\n');
for n = 1:3
    F = S{n};
    for d = 1:2
        X = double(F.(['X' parts{d}]));
        for j = F.rrCols
            q = prctile(X(:, j), [99 99.9 99.99]);
            fprintf('set%d %s %-15s %8.3f %7.3f %7.3f %7.3f\n', ...
                n, ds{d}, F.featNames{j}, max(X(:, j)), q);
        end
    end
end

F = S{2};                       % columns: 1 RR_prev, 2 RR_local_avg8
for d = 1:2
    X = double(F.(['X' parts{d}]));
    p = F.(['p' parts{d}]);  r = F.(['r' parts{d}]);
    prev = X(:, 1);  avg = X(:, 2);

    fprintf('\n--- %s: beats with RR_prev above 2 / 3 / 5 / 10 s: %d %d %d %d\n', ...
        ds{d}, sum(prev > 2), sum(prev > 3), sum(prev > 5), sum(prev > 10));

    fprintf('%s 20 largest RR_prev: record, row, R sample, seconds\n', ds{d});
    [~, order] = sort(prev, 'descend');
    for k = 1:20
        i = order(k);
        fprintf('  %d  %6d  %7d  %8.3f', p(i), i, r(i), prev(i));
        if k <= 5               % which markers lie inside the gap?
            rec = load_record(sprintf('%d', p(i)), fullfile('data', 'raw'));
            a = rec.ann_samples;
            in = a > r(i) - round(prev(i) * 360) & a < r(i);
            sym = rec.ann_symbols(in);
            fprintf('   markers in gap: %d', numel(sym));
            u = unique(sym);
            for m = 1:numel(u)
                fprintf('  "%s" x%d', u{m}, sum(strcmp(sym, u{m})));
            end
        end
        fprintf('\n');
    end

    rows = find(avg > 3);
    fprintf('%s beats with RR_local_avg8 above 3 s: %d\n', ds{d}, numel(rows));
    for i = rows(:)'
        w = max(1, i-7):i;
        w = w(p(w) == p(i));    % same record only
        [big, m] = max(prev(w));
        fprintf('  rec %d row %d: avg8 %.3f s, largest RR in window %.3f s (row %d)\n', ...
            p(i), i, avg(i), big, w(m));
    end
end
fprintf('PASTE TO HERE\n');
