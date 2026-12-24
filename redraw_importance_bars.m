% REDRAW_IMPORTANCE_BARS  Redraw the top-20 importance charts from the saved CSVs.
% No training is done and no CSV is changed. Run from the project root.

half_window = 90;
titles = {'Baseline (empirical prior, leaf 1)', ''};

tuned_file = fullfile('data', 'processed', 'tuned_rf.mat');
if isfile(tuned_file)
    T = load(tuned_file, 'results');
    titles{2} = ['Tuned: ' T.results.config.name];
end

for m = 1:2
    csv_file = fullfile('results', sprintf('importance_top20_model%d.csv', m));
    if ~isfile(csv_file) || isempty(titles{m})
        fprintf('Skipped model %d (CSV or model name not found).\n', m);
        continue;
    end
    tbl = readtable(csv_file);
    n = height(tbl);

    labels = cell(n, 1);
    for j = 1:n
        f = tbl.Column(j);
        if f <= 3
            names3 = {'RR_prev', 'RR_next', 'RR_local_avg'};
            labels{j} = names3{f};
        else
            labels{j} = sprintf('m%+d', (f - 3) - (half_window + 1));
        end
    end

    fig = figure;
    theme(fig, 'light');
    bar(tbl.Importance);
    xticks(1:n); xticklabels(labels); xtickangle(60);
    set(gca, 'TickLabelInterpreter', 'none');
    ylabel('OOB permutation importance');
    title(sprintf('Top %d features: %s', n, titles{m}), 'Interpreter', 'none');
    xlabel('m+k = morphology sample k samples after the R-peak (m-k = before)');
    grid on;
    saveas(fig, fullfile('results', sprintf('importance_top20_model%d.png', m)));
    fprintf('Saved chart for model %d.\n', m);
end
