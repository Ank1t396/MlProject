% SELFTEST_REAL_HIDDEN  Plain-loop recompute of the exported vectors, compared
% with mlp_int_infer. Reads only the exported files. Writes nothing.
here = fileparts(mfilename('fullpath'));  addpath(here);
d = fullfile(fileparts(fileparts(here)), 'results', 'mlp_hw', 'export', 'real');
[q, tv] = read_export(d);
assert(numel(q.W) == 2, 'This check expects one hidden layer.');
n = numel(tv.class);  nh = size(q.W{1}, 1);  no = size(q.W{2}, 1);

H = zeros(n, nh);  O = zeros(n, no);  A1 = zeros(n, nh);
half = 2 ^ (q.sh - 1);
for v = 1:n
    for j = 1:nh
        acc = q.b{1}(j);
        for i = 1:size(q.W{1}, 2), acc = acc + q.W{1}(j, i) * tv.x(v, i); end
        A1(v, j) = acc;
        H(v, j) = min(127, max(0, floor((acc + half) / 2 ^ q.sh)));
    end
    for c = 1:no
        acc = q.b{2}(c);
        for j = 1:nh, acc = acc + q.W{2}(c, j) * H(v, j); end
        O(v, c) = acc;
    end
end
[~, cls] = max(O, [], 2);

% the same through mlp_int_infer (input step set to "do nothing": inputs are int8)
p = q;  p.ein = zeros(size(q.ein));  p.rrCols = [];  p.rr_limit = inf;
[pred, out, Xq] = mlp_int_infer(p, tv.x);
p1 = p;  p1.W = q.W(1);  p1.b = q.b(1);  p1.sh = [];
[~, acc1] = mlp_int_infer(p1, tv.x);
H2 = min(127, max(0, floor((acc1 + half) / 2 ^ q.sh)));

m = [sum(Xq(:) ~= tv.x(:)), sum(H(:) ~= H2(:)) + sum(A1(:) ~= acc1(:)), ...
     sum(O(:) ~= tv.out(:)) + sum(out(:) ~= tv.out(:)), ...
     sum((cls - 1) ~= tv.class) + sum((pred - 1) ~= tv.class)];
res = {'FAIL', 'PASS'};  names = {'inputs', 'hidden', 'outputs', 'class'};
fprintf('\nPASTE FROM HERE\nselftest_real_hidden | vectors %d\n', n);
for k = 1:4
    fprintf('%s  %s mismatches: %d\n', res{(m(k) == 0) + 1}, names{k}, m(k));
end
fprintf('Note: the export stores no expected hidden values; hidden is loop vs mlp_int_infer.\n');
fprintf('PASTE TO HERE\n');
