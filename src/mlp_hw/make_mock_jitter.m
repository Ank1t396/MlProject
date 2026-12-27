% MAKE_MOCK_JITTER  Fake jitter file, only to test eval_jitter.m.
here = fileparts(mfilename('fullpath'));
mdir = fullfile(fileparts(fileparts(here)), 'results', 'mlp_hw', 'mock_features');
S = load(fullfile(mdir, 'features_set2.mat'), 'F');  F = S.F;
J = struct();
J.shifts = [-4 0 4];
for k = 1:numel(J.shifts)
    X = F.Xtest;
    X(:, F.morphCols) = circshift(X(:, F.morphCols), J.shifts(k), 2);  % not a real re-cut
    J.X{k} = X;
end
J.ytest = F.ytest;  J.ptest = F.ptest;
save(fullfile(mdir, 'features_set2_jitter.mat'), 'J');
fprintf('mock jitter file written to %s\n', mdir);
