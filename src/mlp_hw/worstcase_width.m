% WORSTCASE_WIDTH  Largest possible accumulator values, from exported weights
% and biases only. Holds for any input in -127..127. Writes nothing.
here = fileparts(mfilename('fullpath'));  addpath(here);
d = fullfile(fileparts(fileparts(here)), 'results', 'mlp_hw', 'export', 'real');
q = read_export(d);
fprintf('\nPASTE FROM HERE\nworstcase_width | |bias| + 127 * sum|w|\n');
top = 0;
for l = 1:numel(q.W)
    M = abs(q.b{l}) + 127 * sum(abs(q.W{l}), 2);   % also limits every partial sum
    for u = 1:numel(M)
        fprintf('layer %d unit %d: bound %d | signed bits %d\n', l, u, M(u), ceil(log2(M(u) + 1)) + 1);
    end
    top = max(top, max(M));
end
fprintf('largest bound %d | signed bits needed %d\n', top, ceil(log2(top + 1)) + 1);
fprintf('PASTE TO HERE\n');
